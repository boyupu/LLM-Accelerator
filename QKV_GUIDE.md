# Transformer QKV 搬移優化

## 整合後的主入口

QKV 已整合於 `LLM-Accelerator/new_code/examples/transformer/`，共用原專案的
Core、DMA、DRAM 與 CMake；不需要另外的 `qkv_accelerator` 專案。
在專案根目錄執行 `python run.py`，依序選擇 `transformer`、模型、加速器、
核心數與 `qkv` 模式。也可以用 `--workload mlp` 選擇原本的 MLP 流程。

```powershell
python run.py --workload mlp --model mlp_16_32_8 --batch-size 1 --backend accelerator --cores 4 --alpa off
python run.py --workload transformer --model transformer_prefill_4l_4h --backend accelerator --cores 4 --mode qkv --qkv-block 3
python run.py --workload transformer --model transformer_prefill_4l_4h --backend accelerator --cores 2 --mode qkv --qkv-transfer legacy
```

Windows 的 `run.py` 會轉交 WSL 的預設發行版；Linux／WSL 使用 `python3 run.py`。
`--cores` 指參與 QKV 的核心數，固定建立四個實體 core。`--qkv-block` 從 0 起算，
省略時切最後一層；`--qkv-transfer` 預設 `direct`。這兩個選項也可自動啟用
`qkv` 模式。模型必須是 FP32 prefill、heads 可被核心數整除，且各矩陣符合既有容量限制。
不支援同時套用 `--block-split`、BF16、decode 或 resident／fused 模式。

主入口使用共用的 `new_code/build/bin/run_qkv`。每次結果保留於新的
`.runs/<模型>/qkv_b<block>_<核心數>core_<搬移方式>_*/plan/qkv_comparison.json`，
包含各階段時間、DRAM 流量、每核 MAC 與完整模型張量誤差。

## 較大模型與公平的核心數比較

```powershell
python run.py --workload transformer --model transformer_qkv_4l_4h_256d --backend accelerator --compare-cores
```

這個 preset 使用 4 層、4 heads、width 256、FFN 512、vocab 256、8 個輸入 tokens，
共有 2,754,816 個合成參數。選單預設列在 Transformer 的第一項，直接使用 QKV 模式。
`--compare-cores` 對同一份權重與輸入執行 1／2／4 核，最後列出完整模型時間與相對單核加速比，
並寫入 `.runs/<模型>/qkv_comparison_*.json`。也可改用 `--cores 1` 或 `--cores 4` 單獨執行。

較大模型以 `generate_full.py --tiled-projections` 產生，沿用 MLP 的 IS/OS row tiling：
每次最多載入 16 KiB 權重，仍計算 DRAM 排隊、讀取、bank fill 與 MAC 時間。
Attention QK/SV 必須放得下一個 bank，並計入相同讀取／填入成本。DMA 與 Array 執行時皆檢查
4 KiB input/output scratch，報表的 `core_memory` 記錄實際峰值。
目前限制為 FP32 prefill、`3 × width`／FFN／vocab／token 數各不超過 1024，
且 `tokens × head_dim` 不超過 4096。這些限制不會因使用四核而放寬。

單核與四核均使用同樣四個實體 Core、1 GHz、共享 25.6 GB/s DRAM、50-cycle 基礎延遲、
逐 token 載入權重的策略。只有指定 block 的 QKV 計算平行化；完整推論的改善會小於 QKV 階段的改善。

整合後的實測（2026-11-11，Block 3，direct）：

| 參與 QKV 的核心數 | 完整模型 ns | QKV＋gather ns | 完整模型相對單核 |
|---|---:|---:|---:|
| 1 | 7,170,644 | 493,963 | 1.0000x |
| 2 | 6,929,933 | 253,252 | 1.0347x |
| 4 | 6,926,375 | 249,694 | 1.0353x |

四核完整推論時間縮短約 3.41%，QKV 路徑約加速 1.98 倍。兩核到四核改善較小，
共享 DRAM 與其餘串行運算仍限制總體加速，不能把模型放大視為必然四倍加速。
三組均驗證 484 個張量，最大絕對誤差為 `9.775161743164062e-6`，低於既有 `1e-5` 門檻。
所有核心的權重 bank 峰值不超過 16 KiB、Array input/output scratch 不超過 4 KiB。
完整配置、階段流量與每核指標見 [qkv_benchmark.json](new_code/examples/transformer/qkv_benchmark.json)。

整合回歸命令：

```bash
python3 -m unittest discover -s tools -p test_run.py
python3 -m unittest discover -s new_code/examples/transformer -p test_qkv.py
python3 new_code/examples/transformer/test_qkv_runtime.py --runner new_code/build/bin/run_qkv
python3 new_code/examples/mlp_4core_noc/test_bounded_runtime.py --runner new_code/build/bin/run_mlp_4core_noc
```

QKV runtime 測試包含小模型相容性及 width 64 的分塊模型，檢查完整張量、各核心 MAC、
direct gather 零流量、bank／scratch 峰值，以及分塊模型四核完整時間低於單核。

## 原有小模型比較腳本（相容入口）

在 PowerShell 執行：

```powershell
./run_qkv.ps1
./run_qkv.ps1 -CompareTransfers
./run_qkv.ps1 -Transfer legacy
```

需要 WSL Ubuntu、Python 3、CMake、G++ 與 libsystemc-dev。預設使用 WSL 的預設發行版，也可用 `-WslDistro Ubuntu` 指定。預設使用 direct，依序執行 1／2／4 核。`-CompareTransfers` 對同一份模型執行 legacy 與 direct 共六組。每次建立新的 `.runs/qkv_日期時間/`，保留之前結果。CMake 使用獨立的 `new_code/build-qkv/`。

Linux／WSL 的等價入口：

```bash
python3 new_code/examples/transformer/qkv_experiment.py \
  --output .runs/qkv_comparison --compare-transfers
```

輸出目錄必須不存在；可用 `--build-dir` 指定另一個建置目錄。

## 修改的資料路徑

Legacy：每核把 QKV shard 寫到自己的 DRAM 暫存檔，所有核心完成後，Core 0 再逐 token、逐 Q/K/V 區段讀回並寫入完整 QKV。4 核預設模型需要額外 72 筆 DRAM 請求來拼接 576 bytes 的輸出，額外讀寫共 1,152 bytes。

Direct：每核維持相同的 head 切分及 Array 運算，直接把 Array OUT 的 Q、K、V 三個連續區段寫入最終張量的互不重疊範圍。DMA 的 index 指定來源偏移，DRAM 指令指定最終目的偏移。所有資料傳輸仍經過真正的 DMA／DRAM 模擬；沒有主機端零成本拼接，也沒有增加新硬體指令。

單核仍一次寫完整 token 的 QKV。多核每個 token 各寫三段；雖然比原先寫暫存 shard 多兩筆寫入，但移除了暫存資料的再次讀取、再次寫出及 Core 0 的串行拼接。所有寫入完成後才啟動後續 RoPE／Attention。保留空 gather 階段的五週期完成檢查，使新舊路徑採相同的計時邊界。

## 比較範圍與正確性

預設模型為四層、四 heads、寬度 16、三個 token 的 FP32 prefill；只平行化 Block 3（從 0 起算）的 QKV，其餘運算由 Core 0 執行。始終建立四個實體 core，只變更參與 QKV 的核心數。所有配置共用 25.6 GB/s DRAM、50-cycle 基礎延遲與 1 GHz 時脈，仍每個 token 重新載入權重，沒有混入權重重用或 batch size 變更。

Runner 先將輸出填為 NaN，核對每核 MAC 數、各 shard 的值，以及完整模型的 244 個中間／最終張量；遺漏輸出、非有限值及超過 1e-5 的絕對誤差都會失敗。Direct 模式驗證時只讀取最終張量，不會在主機端補寫輸出。

這是單一 block QKV 的優化，尚未將後續 attention 延伸到各核心，也不支援 BF16、decode 或 NoC。原有小模型路徑檢查每個 Array 矩陣不超過 16 KiB；新增的較大 preset 使用上述分塊路徑，兩者輸入輸出均限制為 4 KiB scratch。模擬數字不代表實體晶片測量。

## 原有小模型結果與重現

本次同一個 runner 的六組實測，完整結果位於 `.runs/qkv_direct_validation/summary.json`：

| 參與 QKV 的核心數 | Legacy 完整模型 ns | Direct 完整模型 ns | Legacy QKV＋gather ns | Direct QKV＋gather ns |
|---|---:|---:|---:|---:|
| 1 | 140309 | 140309 | 1244 | 1244 |
| 2 | 142257 | 140330 | 3192 | 1265 |
| 4 | 144306 | 140219 | 5241 | 1154 |

四核 QKV 路徑耗時降低約 78.0%，完整模型耗時降低約 2.83%；相較單核僅快約 0.064%，
因為只有一個 block 的 QKV 被平行化。兩核仍略慢於單核，不能推論所有形狀皆能加速。
四核 QKV＋gather 的 DRAM 請求由 108 降到 60，流量由 11712 降到 10560 bytes。
Direct 的 gather 為空，僅保留 5 ns 完成檢查；真正的寫回成本包含在 QKV 階段。
六組均驗證 244 個張量，最大絕對誤差 2.384185791015625e-6。

額外八組 SystemC 測試亦通過：寬度 8／單 token 的四核完整模型由 24929 降到
23568 ns；寬度 32／五 tokens 由 152073 降到 145228 ns。這兩組是兩層模型，
不可直接與上表四層模型比較。

summary.json 包含 transfer_mode、完整模型耗時、單核加速比、數值誤差與每核 MAC 數。每個 phases 項目包含時間、DRAM bytes 與 DRAM 請求數。比較 QKV 路徑時應加總 qkv 和 gather，因為 direct 已將最終寫入移到 QKV 階段。

```bash
python3 -m unittest discover -s new_code/examples/transformer -p test_qkv.py
python3 new_code/examples/transformer/test_qkv_runtime.py \
  --runner new_code/build-qkv/bin/run_qkv
```

編譯器測試涵蓋寬度 8／16／32、不同 token 數與 1／2／4 核，獨立解讀產生的搬移指令，確認最終每個元素只寫一次且數值正確。SystemC 額外測試寬度 8／單 token 及寬度 32／五 tokens 的完整兩層模型，驗證 direct 沒有 gather DRAM 流量，以及同為四核時的總搬移量與完整推論時間低於 legacy。

主要檔案：qkv_experiment.py 產生排程；run_qkv.cpp 執行並驗證；split_qkv.py 提供共用 head 欄位映射與獨立離線驗證。
