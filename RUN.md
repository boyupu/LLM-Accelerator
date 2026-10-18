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

目前模型目錄聚焦於 MLP，共 11 個可執行模型。CNN、Attention、QKV 與 Transformer 的模型資料已移除；相關產生器及執行器仍保留，下列非 MLP 指令須先重新產生對應模型。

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

可跳過選單直接指定參數：

```powershell
.\run.ps1 --model mlp_16_32_8 --backend both --cores 4 --alpa best
.\run.ps1 --model mlp_16_32_8 --backend accelerator --cores 4 --alpa profile
.\run.ps1 --model mlp_16_32_8 --backend accelerator --cores 4 --alpa off
.\run.ps1 --model mlp_16_32_8 --backend accelerator --cores 1
.\run.ps1 --model full_transformer_2l_4h_32d --backend both --mode resident
.\run.ps1 --model full_transformer_2l_4h_32d_bf16 --backend cpu --cpu minor
.\run.ps1 --list
```

`--backend` 可填 `cpu`、`accelerator`、`both`；`--cpu` 可填 `o3` 或 `minor`。目前 gem5 CPU 永遠是 **1 core、1 thread**；`--cores 4` 指 **4-core MLP 加速器**，不會把 CPU 變成四核心。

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

四核 MLP 現在也強制每核 Array 的 **16 KiB 權重 bank、各 4 KiB 輸入／輸出 scratch**。大權重會分塊讀取並計入時間；單核輸入／輸出超過容量的候選會略過。`core_memory` 回報各核實際峰值與讀取次數。舊的計畫及 cost 表需重新編譯／量測。DRAM 仍為每核獨立的 legacy 時序，尚未統一為共享總頻寬。

| 模型 | gem5 CPU | SystemC 加速器 | 加速器 4-core |
|---|---|---|---|
| Full Transformer FP32／BF16 | 有 | 有，FP32 可選 baseline／resident／fused | 尚未支援 |
| MLP FP32 | 有 | 有 | 有，含 NoC Gather／Broadcast |
| CNN、Attention、Transformer block、QKV weight reuse | 尚未有 gem5 工作負載 | 有，執行器內含主機 C++ 參考計算 | 尚未支援 |

CPU 與加速器目前共用 `new_code/utils/simulation_clock.h` 中的 **1000 ps/cycle（1 GHz）**。gem5 CPU 使用計時記憶體和快取模型，`m5_work_begin/end` 只量一次 forward；SystemC 加速器報告的是模擬週期，4-core MLP 計入 NoC Gather／Broadcast。部分加速器範例仍固定為 1 ns 時脈，因此入口程式會在共用時脈被改動時拒絕跨架構比較。模擬器中的 Array、DRAM 和 NoC 參數尚未經實體晶片校準，顯示的時間比值只供架構估算。

第一次執行 gem5 CPU 前，請依 [CPU.md](CPU.md) 安裝／建置 gem5；SystemC 執行需要 WSL 中的 CMake、C++ 編譯器與 SystemC。可先執行 `python3 run.py --list` 檢查目前辨認到的模型。
