# QKV 兩核分工實驗

## 一個指令執行

在專案根目錄的 PowerShell 執行 `./run_qkv.ps1`。需要 WSL Ubuntu、Python 3、CMake、G++ 與 libsystemc-dev。預設使用 WSL 的預設發行版，也可指定 `./run_qkv.ps1 -WslDistro Ubuntu`。

程式會自動產生四層、四 heads、寬度 16、三個 token 的 FP32 模型，建置 SystemC，依序驗證 Block 3 的 1／2／4 核 QKV。每次建立新的 `.runs/qkv_日期時間/`，不覆寫舊結果。

QKV 現在使用主專案 `new_code/` 的 Core、MainCtrl、ArrayUnit、DMA 與共享 DRAM，建置產物在 `new_code/build/bin/run_qkv`。舊入口 `./qkv_accelerator/run_qkv.ps1` 會轉呼叫根目錄入口。

也能從模型中控執行單一配置。`--qkv-block` 是從 0 起算的 block 編號，`--cores` 是參與 QKV 的核心數，實體平台固定四核。以下將四層模型的 Block 3 QKV 切給兩核，並完整執行其餘模型：

```powershell
.\run.ps1 --model transformer_prefill_4l_4h --backend accelerator --cores 2 --alpa off --mode baseline --qkv-block 3
```

WSL／Linux 使用同一組參數：

```bash
python3 run.py --model transformer_prefill_4l_4h --backend accelerator --cores 2 --alpa off --mode baseline --qkv-block 3
```

這條路徑將結果寫入 `.runs/<model>/qkv_block3_<unique>/core2/qkv_comparison.json`。可搭配 `--backend both --cpu-cores 1` 跑 gem5 比較。支援目前小型 FP32 prefill，Array 容量與整個 QKV 指令布局由編譯器檢查。`--qkv-block` 要使用 baseline、1 ns 時脈，與 `--block-split` 互斥。現有 Lab03、BF16 和生成模式不適用此入口。

Python 測試可從專案根目錄執行 `python3 new_code/examples/transformer/test_qkv.py`。

## 用兩位工人的比喻

- 編譯器是寫工作單的老師：把權重按 heads 分成兩份，寫出每核指令。
- Core 0 和 Core 1 是工人：看相同輸入，分別計算自己的 Q/K/V 欄位。
- Runner 是領班：輸入準備好才開工；兩人都完成且資料寫好才進下一步。
- DMA 是搬運員：按正確欄位把答案放回完整 QKV，搬運時間也算進結果。
- 參考答案是檢查表：每核小答案與完整模型的 244 個張量都要比對。

```mermaid
flowchart TD
    A[Core 0 執行前面模型及 Block 3 RMSNorm] --> B[等待輸入寫入 DRAM 完成]
    B --> C[Core 0 計算 heads 0、1]
    B --> D[Core 1 計算 heads 2、3]
    C --> E[等待兩核運算及寫入都完成]
    D --> E
    E --> F[Core 0 用 DMA 拼回 QKV]
    F --> G[Core 0 繼續 RoPE、Attention、FFN 與輸出]
    G --> H[比對每個中間張量與最終 logits]
```

## 修改位置

1. `new_code/examples/transformer/split_qkv.py`：離線切片驗證與共用欄位映射。
2. `new_code/examples/transformer/qkv_experiment.py`：產生模型、切權重、編譯四個 phases、建置及執行 1／2／4 核比較。
3. `new_code/examples/transformer/run_qkv.cpp`：SystemC runner、同時啟動、完成 barrier、逾時、每核工作量與數值檢查。
4. `new_code/CMakeLists.txt`：新增 `run_qkv` target。
5. `run_qkv.ps1`：Windows 一鍵入口，明確指定 Ubuntu。
6. `new_code/examples/transformer/test_qkv.py`：欄位完整性、非法分配與已知矩陣結果測試。

## 如何讀取結果

- `summary.json`：1／2／4 核完整模型耗時、誤差與加速比；大於 1 才是加速。
- `core2/qkv_comparison.json`：兩核結果，`pass` 應為 true。
- `phases`：prefix、qkv、gather、suffix 的實測模擬時間及 DRAM bytes。
- `qkv_macs_per_core`：兩核應為 `[1152,1152,0,0]`，證明工作分到兩核。
- `core2/qkv_core0.txt`、`qkv_core1.txt`：實際發給兩位工人的工作單。
- `core2/gather.txt`：拼接工作單，沒有使用主機 Python 偷做零成本拼接。
- `core2/qkv_columns.json`：每核負責的全域欄位。
- `core2.log`、`build.log`：模擬與建置紀錄。

## 公平比較與範圍

本機實測（`.runs/qkv_systemc_v2/summary.json`）：

| 參與 QKV 的核心數 | QKV 階段 ns | 拼接階段 ns | 完整模型 ns | 結果 |
|---|---:|---:|---:|---|
| 1 | 1239 | 5（空階段 barrier） | 140309 | PASS |
| 2 | 954 | 2238 | 142257 | PASS |
| 4 | 843 | 4398 | 144306 | PASS |

三組均檢查 244 個完整模型張量，最大絕對誤差 2.384185791015625e-6；每核 QKV 小答案最大誤差 1.5497207641601562e-6。兩核的 QKV 階段縮短約 23%，但完整模型增加約 1.39% 耗時；四核完整模型增加約 2.85% 耗時。已完成真正多核分工，但本例尚未取得端到端加速。另有 5 個 Python 測試通過。

固定四個實體核心，只改參與 QKV 的數量；其他運算仍在 Core 0。所有配置共用 25.6 GB/s DRAM、50 cycles 基礎延遲、1 GHz 時脈。QKV 都採每個 token 載入權重的 baseline 策略，沒有混入權重重用優化。每個 phase 包含五個安靜週期的完成檢查，總時間不含啟動空核心的時間。

這是 FP32 prefill、單一 block QKV 的完整原型，不支援 BF16、KV decode、多 block 同時切分、NoC 或任意大型權重 tiling。MLP bounded 模式不支援 QK/SV，因此使用既有 Transformer Array 路徑，編譯器檢查本例 Array 矩陣不超過 16 KiB、輸入輸出維度不超過 4 KiB scratch；不是通用 SRAM 配置器。

兩核不保證比單核快：每核要讀輸入，分開的答案也要搬回。若 gather 成本太高，下一個優化方向是讓每核直接繼續自己的 heads 的 RoPE 與 Attention，避免先拼回再拆開。這裡報告的是模擬器的時間，並非實體晶片測量。
