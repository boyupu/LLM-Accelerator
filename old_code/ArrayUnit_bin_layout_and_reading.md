# ArrayUnit Weight/KV Bin 讀取方式與資料排列推導

本文整理 [ArrayUnit.h](ArrayUnit/ArrayUnit.h) 與 [mem_types.h](ArrayUnit/mem_types.h) 的實作行為，說明：

1. Array 在各個 op 下如何讀取資料
2. Weight bin 與 KV bin 的資料排列方式
3. offset 計算規則
4. odd token 時為何會從 staging buffer 讀最後一筆

## 1. 執行入口與讀取路徑

Array 主流程在 [ArrayUnit.h](ArrayUnit/ArrayUnit.h) 的 `run()`：

- `op == 0` 或 `op == 1`：IS/OS，走 Weight 讀取 + GEMM
- `op == 2`：QK，走 K cache 讀取
- `op == 3`：PV，走 V cache 讀取

對應呼叫：

- IS/OS: `exec_is_os_full_gemm(k, K, N)`
- QK: `exec_qk_kv(k, N)`
- PV: `exec_pv_kv(k, K)`

## 2. Weight bin 讀法

### 2.1 Metadata 來源：manifest

Weight 不直接靠固定公式定位檔案，而是先查 manifest：

- `bin_file`
- `bin_offset_bytes`
- `bin_size_bytes`
- `slice_shape = [rows, cols]`

這是在 `query_slice_info(layer, weight_name, slice_idx, out)` 解析出來，並快取在 `slice_cache_`。

### 2.2 開檔策略

`open_bin_if_needed(bin_file)` 行為：

1. `full = join_path(model_dir_, bin_file)`
2. 若當前已開啟同一檔案，直接重用 `bin_fin_`
3. 否則關閉舊檔、清 stream 狀態
4. 先 `pubsetbuf`，再用 binary 模式開檔

=> 這表示 weight 讀取是隨 manifest 指向不同檔案切換，但同檔案會重用 file handle。

### 2.3 Slice 內資料排列（可高度確定）

從以下三點可推導 slice 是 FP32 row-major：

1. `read_weight_row_fp32_lenN()` 用
   - `elem_index = r * si.cols`
   - `byte_off = si.bin_offset_bytes + elem_index * 4`
2. `read_weight_matrix_fp32_contig()` 從 `si.bin_offset_bytes` 連續讀 `K*N*4` bytes
3. GEMM 使用 `W[i*N + j]`

綜合可得：

- 資料型別：FP32
- 每元素 4 bytes
- slice 內連續排列為 row-major
- shape 為 `rows x cols`（通常在 IS/OS 對應 `K x N`）

### 2.4 Weight offset 公式

設：

- `base = bin_offset_bytes`
- `cols = slice_shape[1]`
- element 型別 FP32

則 element `(r, c)` 的位址：

```text
byte_off(r, c) = base + ((r * cols + c) * 4)
```

整塊矩陣讀取大小：

```text
need_bytes = rows * cols * 4
```

### 2.5 範圍保護

讀取前有兩層檢查：

- shape 檢查：`si.rows == K` 且 `si.cols == N`
- 邊界檢查：`byte_off + need_bytes <= si.bin_offset_bytes + si.bin_size_bytes`

因此實作假設：manifest 提供的 slice 區間是可獨立切分的連續區塊。

## 3. KV bin 讀法

### 3.1 KV 規格（固定）

KV 規格在 [mem_types.h](ArrayUnit/mem_types.h) 的 `kvfile` namespace：

- `NUM_LAYERS = 16`
- `NUM_HEADS = 8`
- `HEAD_DIM = 64`
- `MAX_SEQ = 128`
- scalar 型別 `float`

檔名規則：

- K: `K/Lxx.bin`
- V: `V/Lxx.bin`

### 3.2 單向量讀取函式

Array 透過 `read_kv_vec_fp32(is_k, layer, kv_head, token_pos_1b, out)` 讀取一筆 64 維向量。

流程：

1. 檢查 `token_pos_1b`, `layer`, `kv_head` 範圍
2. 用 `make_relpath(is_k, layer)` 組相對路徑
3. `open_kv_bin_if_needed()` 開啟/重用 KV 檔
4. `byte_off = kvfile::byte_offset_vec(token_pos_1b, kv_head)`
5. `seekg(byte_off)` + `read(HEAD_DIM * ELEM_BYTES)`

### 3.3 KV 資料排列（可高度確定）

`byte_offset_vec(token_pos_1b, head)`：

```text
token_slot = token_pos_1b - 1
entry = token_slot * NUM_HEADS + head
byte_off = entry * HEAD_DIM * ELEM_BYTES
```

所以 KV 檔案順序是：

1. 先 token（1..MAX_SEQ）
2. token 內再 head（0..NUM_HEADS-1）
3. 每個 head 一段連續 `HEAD_DIM` 個 FP32

也就是 token-major -> head-major -> dim-major。

### 3.4 KV stride 直觀解讀

以目前常數：

- `vec_bytes = 64 * 4 = 256`
- `head_stride = 256`
- `token_stride = 8 * 256 = 2048`
- `file_bytes = 128 * 2048 = 262144`

與 `FILE_BYTES` 定義一致。

## 4. QK/PV 各自怎麼用 KV

### 4.1 QK (`op=2`)

- `tp` 由 `N`（Array_col）帶入
- 對每個 `t = 1..tp`：讀取 `K[t][0..63]`
- 與 `Q[0..63]` 做 dot，並乘 `1/sqrt(64) = 1/8`
- 輸出到 `acc_[t-1]`

### 4.2 PV (`op=3`)

- `tp` 由 `K`（Array_row）帶入
- 對每個 `t = 1..tp`：讀取 `V[t][0..63]`
- 用 `P[t-1]` 加權累積到 `acc_[0..63]`

## 5. odd token 特例（staging buffer）

QK/PV 都有同樣規則：

- 當 `tp` 為奇數，且目前 `t == tp`（最後一個 token）
- 不從 KV bin 讀最後一筆
- 改從 on-chip staging buffer 讀：
  - QK 用 `Array_K_buffer`
  - PV 用 `Array_V_buffer`

推論：最後一筆 token 可能尚未寫回 KV 檔（或設計上故意 bypass），因此由 buffer 補齊最新資料。

## 6. 最終資料排列摘要

### 6.1 Weight（每個 manifest slice）

- 型別：FP32
- 排列：row-major
- 邏輯形狀：`rows x cols`
- 區塊位置：由 manifest 的 `bin_file + bin_offset_bytes + bin_size_bytes` 描述

### 6.2 KV（每個 layer 的 K/V bin）

- 型別：FP32
- 檔案：`K/Lxx.bin`、`V/Lxx.bin`
- 形狀（邏輯）：`[MAX_SEQ][NUM_HEADS][HEAD_DIM]`
- 線性順序：token -> head -> dim
- offset：`((token-1) * NUM_HEADS + head) * HEAD_DIM * 4`

## 7. 驗證建議

若要快速驗證推導是否與實際檔案一致，可做兩個檢查：

1. Weight：抽一個已知 slice，按 row-major 讀 `(r, c)`，對比 GEMM 中使用的 `W[i*N+j]` 結果
2. KV：固定 layer/head，取連續兩個 token 的向量，檢查它們在檔案位址差是否為 `token_stride = 2048 bytes`

---

若未來更改 `HEAD_DIM`, `NUM_HEADS`, `MAX_SEQ` 或資料型別，KV 的 stride 與 `FILE_BYTES` 需同步更新，否則 `read_kv_vec_fp32()` 的範圍檢查會失敗或讀錯資料。
