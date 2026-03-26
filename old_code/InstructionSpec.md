# Core_Controller 指令集規格

根據 `CoreCtrl.h` 的內容，`Core_Controller` 主要透過 `decode_line` 函式將 CSV 中的每一行文字解析成一個 `Decoded` 結構。這個結構包含了所有可能的指令格式。
 
以下是 `Core_Controller` 支援的所有指令種類及其詳細格式：

### 1. `ARRAY` - 陣列運算指令

用於驅動 `Array` 模組進行矩陣運算。

*   **CSV 範例**: `ARRAY,IS,2048,2048` 或 `ARRAY,QK,transformer.layers.0.attention.wq.weight,0,0`
*   **結構**: `ArrayInstr`
*   **欄位**:
    *   `op` (`ArrayOp`): 運算類型，可以是：
        *   `IS`: Input Stationary
        *   `OS`: Output Stationary
        *   `QK`: Query-Key multiplication
        *   `PV`: Probability-Value multiplication
    *   `weight_name` (`std::string`): 權重名稱 (例如 "transformer.layers.0.attention.wq.weight")，主要用於 QK, PV 運算。
    *   `layer` (`int`): 當前運算的層數。
    *   `slice_idx` (`int`): 權重切片的索引。
    *   `row` (`int`): 矩陣的列數 (主要用於 IS, OS)。
    *   `col` (`int`): 矩陣的行數 (主要用於 IS, OS)。
    *   `kv_head` (`int`): K/V 快取的 head 索引。

### 2. `VECTOR` - 向量運算指令

用於驅動 `Vector` 模組進行向量運算。

*   **CSV 範例**: `VECTOR,0,2048`
*   **結構**: `VectorInstr`
*   **欄位**:
    *   `op` (`int`): 向量運算的模式/操作碼。
    *   `dim` (`int`): 向量的維度/長度。

### 3. `DRAM` - 記憶體存取指令

用於從外部記憶體 (DRAM) 讀取資料到內部緩衝區，或將資料寫回。這些操作實際上是透過 DMA 執行的。

*   **CSV 範例**: `DRAM,READ,MODEL,transformer.layers.0.attention.wq.weight,BUF,0,2048,0`
*   **結構**: `DRAMInstr`
*   **欄位**:
    *   `is_read` (`bool`): `true` 為讀取 (DRAM -> Buffer)，`false` 為寫入。
    *   `is_rope`, `is_model`, `is_rms_att`, `is_rms_ffn`, `is_k`, `is_v`, `is_token_input`, `is_token_output`, `is_Compiler` (`bool`): 用於標示正在讀取哪一種類型的特殊資料，例如 RoPE table、模型權重、RMSNorm 權重、K/V Cache、輸入/輸出 Token 或 Compiler 配置。
    *   `weight_name` (`std::string`): 當 `is_model` 為 `true` 時，指定要讀取的權重名稱。
    *   `buf_index` (`int`): 內部目標/來源緩衝區的索引。
    *   `buf_offset` (`int`): 內部緩衝區的起始偏移量 (以元素為單位)。
    *   `len_elems` (`int`): 要傳輸的資料長度 (以元素為單位)。
    *   `layer_id` (`int`): 層的 ID。
    *   `kv_head` (`int`): K/V Cache 的 head 索引。
    *   `slice_idx` (`int`): 權重切片的索引。

### 4. `DMA` - 內部資料搬移指令

用於在 `Tcore` 內部的各個緩衝區之間搬移資料。

*   **CSV 範例**: `DMA,0,0,2,0,2048`
*   **結構**: `DMAInstr`
*   **欄位**:
    *   `src_buf` (`int`): 來源緩衝區的索引。
    *   `src_offset` (`int`): 來源緩衝區的起始偏移量。
    *   `dst_buf` (`int`): 目的緩衝區的索引。
    *   `dst_offset` (`int`): 目的緩衝區的起始偏移量。
    *   `len` (`int`): 要搬移的資料長度 (以元素為單位)。

### 5. `NOC` - 網路晶片通訊指令 (Unicast)

用於透過 NoC (Network-on-Chip) 在不同的 `Tcore` 之間傳送或接收資料。

*   **CSV 範例**: `NOC,SEND,0,0,1,1,2,0,2048` (傳送) 或 `NOC,IN` (接收)
*   **結構**: `NocInstr`
*   **欄位**:
    *   `is_receive` (`bool`): `true` 為接收模式，`false` 為傳送模式。
    *   `src_buf`, `src_offset`: (僅傳送) 來源緩衝區索引與偏移。
    *   `dst_x`, `dst_y`: (僅傳送) 目的 `Tcore` 的 X, Y 座標。
    *   `dst_buf`, `dst_offset`: (僅傳送) 目的 `Tcore` 上的目的緩衝區索引與偏移。
    *   `len` (`int`): 傳輸長度。

### 6. `NOC_MCAST` - 網路晶片多點廣播指令

用於將一份資料從一個 `Tcore` 同時傳送到多個目的地。

*   **CSV 範例**: `NOC_MCAST,0,0,2048,2, (1,1,2,0), (1,2,2,0)`
*   **結構**: `NocMcastInstr`
*   **欄位**:
    *   `src_buf`, `src_offset`: 來源緩衝區索引與偏移。
    *   `len` (`int`): 傳輸長度。
    *   `num` (`int`): 目的地的數量。
    *   `dests` (`std::vector<Dest>`): 一個包含所有目的地的列表，每個 `Dest` 結構包含 `x`, `y`, `buf`, `offset`。

### 7. `KV` - K/V 快取操作指令

專門用於讀寫 K/V 快取檔案的指令。

*   **CSV 範例**: `KV,WRITE,K,0,0,64`
*   **結構**: `KVInstr`
*   **欄位**:
    *   `is_write` (`bool`): `true` 為寫入，`false` 為讀取。
    *   `is_k`, `is_v` (`bool`): 標示操作對象是 K-Cache 還是 V-Cache。
    *   `layer_id` (`int`): 層的 ID。
    *   `kv_head` (`int`): K/V Cache 的 head 索引。
    *   `len_elems` (`int`): 操作的資料長度。
