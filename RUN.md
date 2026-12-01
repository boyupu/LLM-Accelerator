# 一個指令執行模型比較

在 Windows PowerShell，從專案根目錄執行：

```powershell
.\run.ps1
```

在 WSL Ubuntu，從專案根目錄執行：

```bash
python3 run.py
```

程式每次啟動都會掃描 `model/` 的子資料夾，依照檔案格式辨認模型，不靠資料夾名稱前綴。新增符合現有格式的模型後，下次執行選單就會自動增加。程式會依序詢問模型、CPU／加速器／兩者比較、加速器核心數，以及適用的最佳化模式。它會按需編譯 SystemC 執行器；4-core MLP 也會自動從 `model.json` 產生分割權重和各階段指令。產物放在 `.runs/`，不會覆寫原始模型。

目前 `model/` 目錄有 11 個可執行 MLP 模型。Transformer 另提供 6 個內建 preset，選取時自動產生至 `.runs/transformer_presets/`；使用 `--workload transformer --list` 查看。QKV 切分也由同一個 `run.py` 啟動，詳見本文件末段與 [QKV_GUIDE.md](QKV_GUIDE.md)。其他非 MLP 範例須先產生對應模型。

目前 11 個 MLP 都是 batch size 32，無須另加 batch 參數。每個 forward 執行完整 32 筆不同輸入；Array 仍逐筆處理，沿用每核原有 scratch 容量。畫面的整批時間與平均每筆時間會分開標示。原本 batch 1 的結果仍屬歷史資料；請重新執行以下入口產生 batch 32 計畫／cost 表，不能直接重用舊表。此次轉換前的模型資料與既有比較結果另備份於本機 `.runs/batch32_conversion/batch1_results/`。

選擇 **MLP、加速器、4 core** 後，會出現以下兩層選單：

```text
是否啟用 Alpa 風格自動切分？
  1. 是
  2. 否，使用原有四核輸出切分

選「是」後：
  1. 直接執行最佳計畫（依成本估計選擇）
  2. 每層所有可行切分各試跑一次、量測 cost，再執行最佳計畫
```

選項 2 會量測 `single`、`output2/4`、`input2/4` 的逐層成本，以及相鄰層切分之間的資料轉換成本，再選出整段計畫。容量不符的候選會略過。畫面會列出各層 cost 表，然後正式執行選出的模型；它不會枚舉所有完整模型的策略組合。

| 類型 | 新模型資料夾至少要有的辨認檔案 |
|---|---|
| MLP | `cpu_model.txt`、`input.bin`、`expected.bin`、`instructions.txt`；4-core 另需 `model.json` |
| Full Transformer | `graph.txt`、`tensors.txt`、`outputs.txt`、`instructions.txt`、`baseline.txt`、`fused.txt` |
| Attention | `config.txt`、`q.bin`、`k.bin`、`v.bin`、`expected.bin`、`instructions.txt` |
| CNN | `config.txt`、`input.bin`、`patches.bin`、`weight.bin`、`bias.bin`、`expected.bin`、`instructions.txt` |
| Transformer block | `operations.txt`、`stages.txt`、`expected_output.bin`、`instructions.txt` |
| 權重重用 | `baseline.txt`、`resident.txt`、`replacement.txt`、`expected.bin`、`expected_replacement.bin` |

選單只會列出現有執行器能辨認的格式。加入全新網路架構時，仍需建立對應的產生器和執行器；只放一個新的 `model.json` 尚不足以執行。Full Transformer 的 BF16 模式依 `graph.txt` 的 `LINEAR_BF16` 指令辨認，不依資料夾名稱。

### 編譯並模擬 Transformer prefill

FP32 prefill 可用 `--qkv-block` 指定一個 block，讓 1／2／4 核按 heads 分工計算 QKV。其餘算子由 Core 0 執行。預設 direct 模式讓各核透過 DMA／共享 DRAM 寫入完整 QKV 的不同區段；`--qkv-transfer legacy` 保留先寫 shard 再 gather 的對照路徑。從專案根目錄執行：

```powershell
.\run.ps1 --model transformer_prefill_4l_4h --backend accelerator --cores 2 --alpa off --mode qkv --qkv-block 3
```

`--qkv-block` 從 0 起算，與 `--block-split` 互斥。固定四核平台、1 ns 時脈，支援符合容量限制的 FP32 prefill。完整 1／2／4 核比較可執行 `./run_qkv.ps1`。詳見 [QKV 分工指南](QKV_GUIDE.md)。

**Lab03 訓練模型。** 本機已編譯的 `model/lab03_transformer/` 會出現在 `full_transformer` 選單，使用原始 `final_model.pth` 的權重。從專案根目錄執行：

```powershell
.\run.ps1 --model lab03_transformer --backend accelerator --cores 1 --alpa off
```

若要重建，使用裝有 PyTorch 的 Python（僅匯出時需要），將 Lab03 路徑換成自己的位置，並指定新的輸出目錄：

```powershell
& "$env:LOCALAPPDATA/Programs/Python/Python313/python.exe" new_code/examples/transformer/compile_lab03.py --lab-model-dir "$env:USERPROFILE/Desktop/DL/2026_DL_Lab03/2026_DL_Lab03/model" --output model/lab03_transformer --tokens 17 42
```

編譯時展開分解式 embedding，保留共用 block 的權重與逐步 embedding，並沿投影的輸出欄分塊。SystemC 比對 PyTorch 的各 block 輸出和完整詞彙表 logits，結果見 `baseline_comparison.json` 的 `pytorch_max_abs_error`。目前只支援不含 padding 的 FP32 prefill；不計算整張詞彙表的 Softmax，也未加入 Lab03 的 KV cache decode。原 checkpoint 留在 Lab03，生成檔案留在本機。

執行 `.\run.ps1`，選擇 `full_transformer`，即可選用以下內建模型。首次選用會編譯到 `.runs/transformer_presets/`；之後可重用產物。也可用 `--list` 查看名稱或用 `--model` 直接指定。

| 模型名稱 | 層數／heads | 模型寬度／FFN | 測試內容 |
|---|---:|---:|---|
| `transformer_smoke_1l_2h` | 1／2 | 8／16 | 2 個 prompt token，快速檢查 prefill |
| `transformer_prefill_2l_4h` | 2／4 | 32／64 | 4 個 prompt token，標準對照 |
| `transformer_prefill_4l_4h` | 4／4 | 16／24 | 3 個 prompt token，適合測試四核 block 配置 |
| `transformer_prefill_8tokens` | 2／4 | 24／48 | 8 個 prompt token，測試較長的 causal attention |
| `transformer_decode_4tokens` | 2／4 | 16／24 | 3 個 prompt token，生成 4 個 token，驗證 KV cache |

```powershell
.\run.ps1 --model transformer_decode_4tokens --backend accelerator --cores 4 --alpa off --mode baseline
```

以下在專案根目錄執行。編譯器產生運算圖、權重與參考張量，並將運算降成現有 Array、Vector、DMA、DRAM 指令。模擬由單核 SystemC 執行；`baseline` 使用 FP32，不啟用權重重用或 SwiGLU 融合。

```powershell
wsl -e python3 new_code/examples/transformer/generate_full.py --output .runs/transformer_smoke --layers 1 --heads 2 --width 16 --hidden 24 --vocab 20 --tokens 3 7 3
.\run.ps1 --model .runs/transformer_smoke --backend accelerator --cores 1 --mode baseline
```

請指定新的 `--output` 目錄。完成後查看該目錄的 `baseline_comparison.json`（`pass`、張量誤差與模擬耗時）及 `baseline_logits.bin`。驗證會比對 Python 參考張量、C++ 參考運算圖與 SystemC 輸出；多 token 輸入也會檢查 C++ 參考圖的因果性。

加入 `--generate N` 可編譯完整的單請求生成流程。Prefill 產生第一個輸出 token，後續執行 N−1 次 decode。每次 decode 只計算新位置，將新 K/V 追加到各層、各 head 的 DRAM 張量，並讀取已存在的 K/V。主機以 SystemC 的 logits 選出下一個 token，再寫入對應 embedding。輸出 ID 列在 `baseline_comparison.json` 的 `generated_tokens`。

```powershell
wsl -e python3 new_code/examples/transformer/generate_full.py --output .runs/transformer_decode --layers 2 --heads 2 --width 16 --hidden 24 --vocab 20 --tokens 3 7 3 --generate 4
.\run.ps1 --model .runs/transformer_decode --backend accelerator --mode baseline
```

Transformer 的 SystemC 執行可選 `--cores 1`、`--cores 2` 或 `--cores 4`，也可明確指定 `--alpa off`。未指定 `--block-split` 時，prefill 和 decode 都由 Core 0 執行，其餘核心閒置。2／4 核的比較報表與 logits 檔名會加上 `_2core`／`_4core`，可與單核結果並存。

```powershell
.\run.ps1 --model .runs/transformer_decode --backend accelerator --cores 4 --alpa off --mode baseline
```

FP32 prefill 可用 `--block-split` 手動把連續的邏輯 blocks 分給不同核心。每核填一個正整數，總和須等於模型 block 數。這套配置適用於內建模型、自行編譯的模型和 Lab03。

```powershell
.\run.ps1 --model transformer_prefill_4l_4h --backend accelerator --cores 2 --alpa off --block-split "2,2"
.\run.ps1 --model transformer_prefill_4l_4h --backend accelerator --cores 4 --alpa off --block-split "1,1,1,1"
.\run.ps1 --model lab03_transformer --backend accelerator --cores 2 --alpa off --block-split "3,3"
```

各核心依序執行自己的指令；前一核寫回 activation 並完成後，下一核才從模擬 DRAM 讀取。第一組含 embedding，最後一組含 LM Head。這是手動 inter-op 配置，沒有 NoC 交接、pipeline 重疊或 Alpa 搜尋。報表檔名包含 block 配置，並記錄各核心的階段耗時。

預設使用可重現的隨機權重，也能用 `--weights-dir` 匯入自備的原始張量。檔名如下，每個檔案都是 little-endian FP32、row-major、無 header。令 `d` 為模型寬度、`f` 為 FFN 寬度、`v` 為詞彙表大小，`i` 從 0 開始：

| 檔名 | 形狀 |
|---|---|
| `embedding.bin`、`lm_head.bin` | 分別為 `[v,d]`、`[d,v]` |
| `l{i}_wqkv.bin`、`l{i}_wo.bin` | `[d,3d]`（欄依 Q、K、V 排列）、`[d,d]` |
| `l{i}_wg.bin`、`l{i}_wu.bin`、`l{i}_wd.bin` | `[d,f]`、`[d,f]`、`[f,d]` |
| `l{i}_attn_gamma.bin`、`l{i}_ffn_gamma.bin`、`final_gamma.bin` | 各 `[d]` |

範圍為 decoder-only、標準多頭 attention、相鄰配對 RoPE、SwiGLU、單核 FP32 greedy 生成。以 token ID 輸入和輸出，不含 tokenizer、原生框架 checkpoint 讀取或多核最佳化。Head 維度須為偶數；編譯器檢查 16 KiB 權重 bank 與 2048 元素向量限制，模擬器每階段上限為 200,000 cycles。

可跳過選單直接指定參數：

```powershell
.\run.ps1 --model mlp_16_32_8 --backend both --cores 4 --alpa best
.\run.ps1 --model mlp_16_32_8 --backend accelerator --cores 4 --alpa profile
.\run.ps1 --model mlp_16_32_8 --backend accelerator --cores 4 --alpa off
.\run.ps1 --model mlp_16_32_8 --backend accelerator --cores 1
.\run.ps1 --model full_transformer_2l_4h_32d --backend both --mode resident
.\run.ps1 --model full_transformer_2l_4h_32d_bf16 --backend cpu --cpu minor --cpu-platform legacy
.\run.ps1 --list
```

`--backend` 可填 `cpu`、`accelerator`、`both`；`--cpu` 可填 `o3` 或 `minor`。
MLP 的 gem5 CPU 現在支援 `--cpu-cores 1` 或 `--cpu-cores 4`，每核一個執行緒；
四核沿 batch 分配樣本。預設桌機參考配置（`--cpu-platform desktop-haswell`）使用
3.2 GHz、私有 L1／256 KiB L2、共享 6 MiB L3 與 16 GiB 雙通道 DDR3-1600；
`--cpu-clock-mode matched` 才對齊加速器的 1 GHz，作為控制實驗。
`--cpu-platform legacy` 保留舊的共享 L2／SimpleMemory；`--cpu-l2` 與 minor 僅適用 legacy。
互動模式會詢問 CPU
核心數，命令列預設仍為單核。`--cores` 表示加速器核心數，CPU-only 時也可作為
CPU 核心數的別名；both 模式請分別指定。Transformer CPU 仍只支援單核。

```powershell
.\run.ps1 --model mlp_16_32_8 --batch-size 32 --backend cpu --cpu-cores 4
.\run.ps1 --model mlp_16_32_8 --batch-size 32 --backend both --cpu-cores 4 --cores 4 --alpa best
```

桌機 CPU 結果目錄包含 `-desktop-haswell-base` 或 `-desktop-haswell-matched`，四核
再加 `-cores-4`；legacy 沿用舊路徑。`run_metadata.json` 記錄 CPU 平台與時脈。
報告的是整批經過時間，已包含每次派工／完成同步，不是四核週期加總。

4-core MLP 可加入 `--partition auto`，讓編譯器在單 core、2／4 core 輸出切分和輸入切分之間，依運算與層間資料重分配的估計成本選擇整段模型的計畫：

```powershell
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --partition auto
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --layer-strategies output4,input4,input2
```

`--alpa best` 或 `--partition auto` 的產物在 `.runs/<model>/4core_plan/`；實測模式的 cost 表在 `.runs/<model>/4core_profile/profiled_costs.json`，選出計畫的正式執行結果在 `.runs/<model>/4core_profiled_plan/`。`partition_plan.json` 記錄分配與選擇成本，`comparison_4core.json` 記錄實際模擬時間及數值檢查。`--alpa off` 或 `--partition legacy` 使用原有 Gather／Broadcast。省略這些選項會進入上述選單，明確指定則跳過選單。詳見 [四核切分編譯器說明](new_code/examples/mlp_4core_noc/README.md)。

本輪五個 MLP 的完整實測可在專案根目錄依序執行：

```powershell
$models = @(
    "mlp_512_512_512_20",
    "mlp_1024_512_256_128_20",
    "mlp_256_1024_256_20",
    "mlp_64_128_64_20",
    "mlp_513_257_129_20"
)
foreach ($modelName in $models) {
    .\run.ps1 --model $modelName --backend accelerator --cores 4 --alpa profile
    if ($LASTEXITCODE -ne 0) { throw "執行失敗：$modelName" }
}
```

`profile` 量測每層可行候選與相鄰層轉換，選出路徑後再正式執行。新模型只以公式選擇時使用 `--alpa best`。兩種模式的結果分別保留在上述目錄，不能用整批 profiling probes 的總時間當作一次推論時間。

四核 MLP 強制每核 Array 的 **16 KiB 權重 bank、各 4 KiB 輸入／輸出 scratch**。
DRAM 現在由所有核心與讀寫路徑共享 **25.6 GB/s** 總頻寬；50 ns 基礎延遲可重疊，
資料就緒後依 FCFS 使用同一個傳輸資源。報表記錄傳輸 bytes、bus service cycles 與
累積 request queue-wait cycles。這是共享頻寬模型，尚非 gem5 DDR3 的 bank／row 模型。
舊的 profiling 成本表需重新量測，成本模型版本已變更。Array 大權重仍分塊讀取，
`core_memory` 回報各核峰值與讀取次數。

| 模型 | gem5 CPU | SystemC 加速器 | 加速器 4-core |
|---|---|---|---|
| Full Transformer FP32／BF16 | 有 | 有，FP32 可選 baseline／resident／fused | 尚未支援 |
| MLP FP32 | 有 | 有 | 有，含 NoC Gather／Broadcast |
| CNN、Attention、Transformer block、QKV weight reuse | 尚未有 gem5 工作負載 | 有，執行器內含主機 C++ 參考計算 | 尚未支援 |

桌機 CPU 預設 **3.2 GHz**，加速器維持 **1 GHz**。實務配置比較使用各自的模擬時間；
同時脈架構對照可選 `--cpu-clock-mode matched`，legacy 也沿用共同時脈。
MLP steady 量測三次完整 batch forward 並取平均，Transformer 量一次 forward。
CPU 的 DDR3 控制器與加速器的共享頻寬模型仍不同；兩邊都未經實體硬體校準。

第一次執行 gem5 CPU 前，請依 [CPU.md](CPU.md) 安裝／建置 gem5；SystemC 執行需要 WSL 中的 CMake、C++ 編譯器與 SystemC。可先執行 `python3 run.py --list` 檢查目前辨認到的模型。
# 統一選擇 MLP 與 Transformer QKV

在專案根目錄執行 `python run.py` 可使用互動選單；Linux／WSL 使用 `python3`。
`--workload mlp` 或 `--workload transformer` 可以直接篩選模型類型，搭配 `--list` 列出模型。

```bash
python3 run.py --workload mlp --model mlp_16_32_8 --batch-size 1 --backend accelerator --cores 1
python3 run.py --workload mlp --model mlp_16_32_8 --batch-size 1 --backend accelerator --cores 4 --alpa best
python3 run.py --workload transformer --model transformer_qkv_4l_4h_256d --backend accelerator --compare-cores
```

QKV 切分沿用共用 Core／DMA／DRAM，預設以 direct 方式寫入完整 QKV 張量；
可加 `--qkv-transfer legacy` 比較原有 gather。省略 `--qkv-block` 時切最後一層。
每次輸出保存在 `.runs/<模型>/qkv_*/plan/`；完整限制與說明見 [QKV_GUIDE.md](QKV_GUIDE.md)。
