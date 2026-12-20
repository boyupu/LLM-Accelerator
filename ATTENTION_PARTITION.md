# Transformer A 段切分實驗

A 的工作從 block 的第一個 RMSNorm 輸出開始，到每個 token、每個 head 的 `context` 為止。C 從這些 `context` 接手做輸出投影 `W_O`。實驗在同一份完整的 Transformer 上換掉一個 block 的 A 段指令，再沿用原本的 `W_O`、residual 和 FFN 來確認輸出接得起來。

```text
RMSNorm → QKV 投影 → 對 Q、K 做 RoPE → QK 分數 → Softmax → 乘 V
                                                                ↓
                                                   每個 head 的 context
                                                                ↓
                                                        C 的 W_O 投影
```

「切 head」像是給每人一本筆記，讓每人從頭寫完自己那本。「切 query」像是按題目分工，某個核心負責某些 token 的題目，並回答這些題目在所有 head 的結果。兩種切法都保留 causal 規則。第 `t` 個 query 只讀位置 `0…t` 的 K、V，所以後面的題目通常較費工。

## 四種排程

| 模式 | QKV 投影 | RoPE → Attention | 資料搬移 |
| --- | --- | --- | --- |
| `qkv-only` | 按 head 切 | Core 0 算完所有 head | 對照組。QKV 先寫完整張量，再分發到各 head 的 Q、K、V。 |
| `heads` | 按 head 切 | 每核算自己負責的 head | 保留舊張量布局，適合量出平行化本身的影響。 |
| `queries` | 按 head 切，核心數受 head 數限制 | RoPE 仍按 head 分工。各核負責不同的 query token，每個 query 的所有 head 在同一核心算 | 先做較長的 query，依可見 token 數派到預估工作最少的核心。RoPE 完成後，各核從共享 DRAM 讀 Q、K、V。 |
| `heads-direct` | 按 head 切 | 每核算自己負責的 head | DMA 把 QKV 投影直接寫到各 head 的位置。乘 V 的結果也直接寫到交接張量，省掉兩次中間格式搬移。 |

`heads-direct` 的 Q、K 先寫到各 head 的原始檔案，再由 VectorUnit 讀取並做 RoPE。V 直接寫到 Attention 使用的位置。這條路徑仍計算 DMA 和共享 DRAM 的實際模擬流量，每個階段之間也有完成檢查。它使用現有 Array、Vector 和 DMA 指令。

每組都建立四個實體核心，以 1 GHz、共享 25.6 GB/s DRAM 和 50 週期基礎 DRAM 延遲執行。只有指定 block 的 A 段換排程。報表的 `a_ns` 從 QKV 起算到 Attention 完成，包含階段等待與搬移。`qkv-only` 保留單核相依順序，所以它的 `attention` 計時同時包含 RoPE。其他模式的 `rope` 階段包含準備 Q、K、V，`attention` 階段包含 QK、Softmax、SV 和 context 的寫回。各階段時間屬於 SystemC 模型。

實驗範圍是 FP32 prefill 和目前產生器的 causal multi-head Attention。大投影沿用 16 KiB bank 的分塊載入和 4 KiB Array input／output scratch 限制。每組完整模型的輸出都與參考張量比較，門檻是最大絕對誤差 10⁻⁵。直寫模式從各 head 的實際輸出核對 QKV，並從交接張量的對應位置核對 context。

## 解析成本估算

用同一組排程指令估算 A 段的 cycles、DRAM bytes、請求數和 bus service cycles。範圍與 `a_ns` 一致，涵蓋 QKV、RoPE、Attention 以及各 phase 的同步收尾。可從模型讀取形狀，也可直接指定 width、heads、token 數，省去模型產生與數值模擬。

```bash
python3 new_code/examples/transformer/attention_cost.py --shape 256 4 8 --tiled --cores 4
python3 new_code/examples/transformer/attention_cost.py --model .runs/a_model256 --json
python3 new_code/examples/transformer/test_attention_cost.py
```

估算器計入 Array 分塊讀取、Vector 運算、DMA 和共享 DRAM 的傳輸排隊。每核以指令順序累加時間，各核可同時運算或等待 DRAM；匯流排每次服務一筆傳輸。這是對時間的近似，SystemC 的核內重疊和底層仲裁仍可能影響候選排序。驗證直接使用下方已發表的數字。

`--compare-qkv-reuse` 並排顯示現行排程和每個權重 tile 最多供四個 token 共用時的 QKV、A 段 cycles 與 DRAM 流量。每核在 16 KiB bank 中保留一個 tile，並在 4 KiB output scratch 中保留各 token 的部分和，直到所有 row tiles 算完才寫出 QKV。容量不足的方案會標示原因。這個選項評估的是假設排程，使用 `--json` 可查看權重流量、總流量與請求數。

```bash
python3 new_code/examples/transformer/attention_cost.py --shape 256 4 8 --tiled --cores 4 --strategies heads-direct --compare-qkv-reuse
```

SystemC 以 `--qkv-schedules token-major reuse4` 對照兩種排程。`reuse4` 用 `ARRAY LOAD` 讀入一個權重 tile，再以 `ARRAY ACCUM` 更新最多四個 token 的部分和。最後一塊完成後，DMA 從各 token 對應的 scratch 偏移寫回。在相同 Attention 策略下，兩個排程寫出的張量布局相同。執行器會核對每核 QKV MAC、實際的權重讀取次數與 bytes，以及完整模型輸出。

```bash
python3 new_code/examples/transformer/attention_partition.py \
  --runner new_code/build/bin/run_qkv --model .runs/a_model256 \
  --output .runs/a_model256_reuse_study --block 3 --cores 4 \
  --strategies heads-direct --qkv-schedules token-major reuse4
```

## 實測結果

四份模型共完成 45 組可行排程，全部通過數值驗證。下表列出可對照切法的配置。使用文末設定重跑後，各輸出目錄的 `summary.json` 會包含完整資料。

### 小模型，width 32、4 heads、5 tokens

兩層模型切 block 1，時間單位為 µs。每組都核對 172 個張量，最大絕對誤差為 2.38 × 10⁻⁶。

| 策略 | A 段 1 核 | A 段 2 核 | A 段 4 核 | 完整 forward 4 核 | A 段 DRAM bytes／請求，4 核 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qkv-only` | 39.370 | 38.747 | 37.803 | 145.713 | 80,960／540 |
| `heads` | 39.371 | 21.773 | 12.355 | 120.265 | 80,960／540 |
| `queries` | 39.371 | 23.648 | 15.122 | 123.032 | 80,960／540 |
| `heads-direct` | 32.246 | 17.579 | **9.875** | **117.785** | **75,840／380** |

固定四核時，`heads-direct` 相對只切 QKV，A 段縮短 **73.9%**，完整 forward 縮短 **19.2%**。把四核的 `heads` 和 `heads-direct` 相比，少了 5,120 bytes 與 160 次 DRAM 請求。在只有 5 個 query 可分的情況下，按 query 切的四核 Attention MAC 分布為 320／256／192／192，按 head 切則每核 240。

### 原本的 QKV preset，width 256、4 heads、8 tokens

四層模型切 block 3。下表均在四核執行 QKV，每組核對 484 個張量，最大絕對誤差為 9.30 × 10⁻⁶。

| 策略 | QKV µs | QKV 之後到 A 段完成 µs | A 段 µs | 完整 forward µs | A 段 DRAM bytes／請求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qkv-only` | 249.689 | 67.696 | 317.385 | 6,926.386 | 6,555,904／1,248 |
| `heads` | 249.689 | 17.745 | 267.434 | 6,876.435 | 6,555,904／1,248 |
| `queries` | 249.689 | 17.878 | 267.567 | 6,876.568 | 6,555,904／1,248 |
| `heads-direct` | 249.689 | 12.728 | **262.417** | **6,871.418** | **6,490,368／992** |

固定四核，A 段縮短 **17.3%**，完整 forward 縮短 **0.79%**。這次省了 54.968 µs，全部發生在 QKV 投影之後。直寫省了 65,536 bytes，但兩組 QKV 投影仍各讀約 6.29 MB 權重，QKV 佔直寫版本 A 段約 95.1%。下次若要改善這組配置的完整推論時間，單看 Attention 核數已經看不到主要耗時。

### 32-token 實驗，width 64、4 heads

兩層模型切 block 1，下表各組的 QKV 均使用四核。每組核對 820 個張量，最大絕對誤差為 3.81 × 10⁻⁶。

| 策略 | QKV µs | 準備 QKV 與 RoPE µs | Attention µs | A 段 µs | 完整 forward µs | A 段 DRAM bytes／請求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qkv-only` | 72.270 | 併入下一欄 | 243.174 | 315.454 | 1,602.430 | 2,065,408／3,456 |
| `heads` | 72.270 | 24.911 | 38.054 | 135.240 | 1,422.216 | 2,065,408／3,456 |
| `queries` | 72.270 | 24.911 | 38.611 | 135.797 | 1,422.773 | 2,065,408／3,456 |
| `heads-direct` | 72.270 | 12.623 | 33.637 | **118.535** | **1,405.511** | **1,999,872／2,432** |

`heads` 和 `queries` 的 Attention 都是每核 16,896 次 MAC，A 段只差 0.557 µs。當 token 數足夠，query 切分也能平衡工作。固定用 head 切，再加上直寫，A 段多省 16.705 µs，DRAM 請求少 1,024 次。相對四核 `qkv-only`，直寫的完整 forward 縮短約 12.3%。

### head 不足的模型，width 32、2 heads、16 tokens

兩層模型切 block 1，每組核對 232 個張量，最大絕對誤差為 3.58 × 10⁻⁶。

| 排程 | QKV 核數 | Attention 核數 | Attention µs | A 段 µs | 完整 forward µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `heads` | 2 | 2 | 16.382 | 43.969 | 337.135 |
| `queries` | 2 | 2 | 16.386 | 43.973 | 337.139 |
| `queries` | 2 | 4 | **8.384** | 35.971 | 329.137 |
| `heads-direct` | 2 | 2 | 14.334 | **35.777** | **328.943** |

按 query 切能讓 **2 個 head 的模型用到 4 核 Attention**，這組的四核各做 2,176 次 MAC。相對兩核 `queries`，Attention 用時減少約 48.8%，但 QKV 和 RoPE 仍用兩核。四核 `queries` 與兩核 `heads-direct` 的 A 段只差 0.194 µs，顯示額外核心與減少搬移都能帶來收益。

## 建議交給 C 的版本

四 head 配置先採用 `heads-direct`。它在三組四 head 模型中都縮短了 A 段，且每個核心負責的 head 從 QKV 到 context 一致。若 head 太少而 query 夠多，可把 `queries` 當作候選，並把 C 所需的讀取成本一起算進去。第一版交接維持共享 DRAM 上的明確邊界，後續量測可再評估把 A 的分片留在核心上是否划算。

每次跑完會產生 `context_layout.json`，其中 `slices_by_producer_core` 列出每個核心算出的 `(token, head)` 和位置。所有 context 都寫到同一份 DRAM 張量 `state_l{block}_concat.bin`，格式是 little-endian FP32，排列為 `[token][head][head_dim]`。每個切片的位元組偏移為 `(token × width + head × head_dim) × 4`，長度是 `head_dim × 4`。整個 Attention 階段完成後，C 就可以照這份位置表讀取。

- 以 width 256、4 heads 為例，單一 head 有 64 個值，也就是 256 bytes。Token 0 的四個 head 從偏移 0、256、512、768 bytes 開始。Token 1 從偏移 1024 bytes 開始。重跑後可在 `heads-direct_4core/` 查看 `context_layout.json` 和 `state_l3_concat.bin`。
- `heads` 和 `heads-direct` 的 context 生產者跟 QKV 的 head 擁有者相同。C 可以按 head 讀各片，乘 `W_O` 的對應列後做跨核加總。`queries` 的生產者按 token 分，同一核會產出一個 token 的所有 head。C 如果採按 head 分工，還需要把讀取與重分布成本放進比較。
- 本次完整模型用原本的單核 `W_O` 消費 `concat`，因此交接資料有在 SystemC 裡跑通。版面資訊記錄的是生產者和 DRAM 偏移，後續 C 的多核 `W_O` 可使用這份資訊安排讀取。

## 怎麼重跑

下面以 Linux／WSL 為例。建置和執行目錄都可替換。每次實驗使用新的輸出目錄。

```bash
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_qkv -j4

python3 new_code/examples/transformer/generate_full.py \
  --output .runs/a_model256 --layers 4 --heads 4 --width 256 \
  --hidden 512 --vocab 256 --tiled-projections --tokens 3 7 2 11 3 5 9 4

python3 new_code/examples/transformer/attention_partition.py \
  --runner new_code/build/bin/run_qkv --model .runs/a_model256 \
  --output .runs/a_model256_study --block 3

python3 new_code/examples/transformer/test_attention_partition_runtime.py \
  --runner new_code/build/bin/run_qkv
```

可用 `--cores`、`--strategies` 選擇組合。預設跑 1、2、4 核，再把所有結果寫入 `summary.json`。每組有各階段的模擬時間、DRAM bytes／請求數、各核心 MAC 數和張量誤差。少 head 的配置會略過無法等分 head 的組合，`queries` 仍能使用更多核心分擔 Attention。

另外三組模型都用 `--layers 2 --block 1` 對應兩層模型的最後一個 block。`--layers` 傳給產生器，`--block` 傳給實驗腳本。四組都使用預設 seed 42。

| 模型 | 其餘產生器參數 |
| --- | --- |
| 小模型 | `--heads 4 --width 32 --hidden 64 --vocab 32 --tokens 3 7 2 11 5` |
| 32-token | `--heads 4 --width 64 --hidden 128 --vocab 64 --tiled-projections --tokens 3 7 2 11 5 23 8 15 2 16 19 23 22 25 26 1 3 7 2 11 0 2 1 7 21 25 12 19 0 1 9 10` |
| 雙 head | `--heads 2 --width 32 --hidden 64 --vocab 32 --tokens 3 7 2 11 5 23 8 15 2 16 19 23 22 25 26 1` |

本次在 Windows 用 GCC 16.2 和以 C++17 重建的 SystemC 3.0.2 執行。新的執行回歸涵蓋單 token、小型分塊模型和雙 head 模型，共跑 33 組。它會核對各核心的 MAC 分布、每個 context 切片只出現一次、位元組偏移、誤差和直寫節省的 DRAM 流量。原本 `test_qkv_runtime.py` 的 direct／legacy 回歸也通過。
