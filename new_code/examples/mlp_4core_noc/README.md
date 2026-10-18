# 四核 MLP 切分與靜態編譯規劃

此範例沿用四個實體 Core、現有 ARRAY／VECTOR／DMA／NOC 指令，以及 Core 0..3 對應的 8×8 NoC 節點 0..3。新增的編譯器會選擇每層的張量切分方式，並產生運算、資料重分配及 reduction 的完整執行排程。

這是借用 Alpa intra-operator 規劃思路的 FP32、batch size 1 推論原型。尚未實作模型 stage／pipeline 分配、batch 資料平行、二維切分、訓練或 Alpa 的完整編譯流程。

## 執行

Windows PowerShell，在專案根目錄執行：

```powershell
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --partition auto
```

WSL／Linux：

```bash
python3 run.py --model mlp_512_512_128_20 --backend accelerator --cores 4 --partition auto
```

自動規劃的產物放在 `.runs/<model>/4core_plan/`。省略切分相關參數時，入口會先詢問「是否啟用 Alpa 風格自動切分」，選是後再選擇「直接執行最佳計畫」或「逐層試跑全部候選後執行最佳計畫」。選否或指定 `--partition legacy`，使用原本固定四核輸出切分與 Gather／Broadcast，產物在 `.runs/<model>/4core_noc/`。

也可用參數跳過兩層選單：

```powershell
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --alpa best
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --alpa profile
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --alpa off
```

`best` 使用現有解析式成本模型選擇計畫；`profile` 先執行實際 SystemC 成本量測，使用量測表選擇後再正式執行；`off` 使用 legacy。`--alpa` 與既有的 `--partition`、`--layer-strategies`、`--partition-plan` 互斥。

也可以指定所有層使用同一策略，或逐層指定：

```powershell
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --partition input4
.\run.ps1 --model mlp_512_512_128_20 --backend accelerator --cores 4 --layer-strategies output4,input4,input2
```

`--cores 4 --partition single` 表示四個實體 core 中只使用 Core 0。單核與四核現在都限制 Array 的 16 KiB 權重 bank、各 4 KiB 輸入／輸出 scratch；四核仍沿用每核獨立的 legacy DRAM 時序，`--cores 1` 使用 50 ns／25.6 GiB/s 設定，兩者的外部記憶體條件仍不同。

## 切分候選

設 `X` 為 `[1,K]`，`W` 為 `[K,N]`。

| 名稱 | 分工 | 每層結束後的資料布局 |
|---|---|---|
| `single` | Core 0 計算完整一層 | 完整結果在 Core 0 的 Vector OUT |
| `output2`／`output4` | 使用前 2／4 個 core，沿 `N` 切權重與 bias，各自執行 activation | 結果沿 `N` 分散在各 core 的 Vector OUT |
| `input2`／`input4` | 使用前 2／4 個 core，沿 `K` 切輸入與權重，產生 partial sums | 加總後在 Core 0 執行一次 bias 與 activation，結果保留在 Vector OUT |

切片是連續且盡量等長的範圍，餘數分配給前面的 core。維度小於參與 core 數時，空切片的 core 保持閒置。第一版固定使用編號從 0 開始的 core，尚未搜尋任意實體 placement。

輸入切分的數學定義為：

\[
Y=\phi\left(\sum_c X_cW_c+b\right)
\]

遠端 partial sum 經 NoC 傳入 Core 0 的 Vector WEIGHT，再以 VECTOR ADD 累加。Bias 只加一次，SiLU 在所有 partial sums 合併後執行。改變 FP32 加總順序可能造成微小數值差異，runner 沿用完整模型參考值及 `1e-5` 絕對誤差檢查。

## 層間資料重分配

- `outputP → inputP`：平衡切片範圍相符，直接將各 core 的 Vector OUT 複製到自己的 Array IN，沒有 NoC payload。
- 輸出已集中於 Core 0：下一層需要完整輸入時 Broadcast，需要輸入切片時 Scatter。
- 輸出分散且下一層布局不相符：先 Gather 到 Core 0 的 DMA K_BUFFER，再依下一層需求傳送。
- 最後一層：必要時 Gather，經 DMA／DRAM 寫出 `output_4core.bin`。

傳送使用既有 unicast，每個遠端傳輸 phase 的 sender 與 receiver 同時啟動，完成後才開始下一個 phase。這沿用目前接收 FIFO 無來源配對資訊的限制，沒有加入並行 collective 或 multicast。

## MainCtrl 執行整合

每個 core 的 MainCtrl 會讀取同一份執行 manifest，依自己的 core ID 選出並預先解碼本地指令，保留各層策略與 phase 游標。外層在每個跨 core barrier 釋放下一個 phase；各 MainCtrl 自行取得下一段指令，未參與的 core 以空序列保持同步，不再由 runner 逐段注入指令檔。

外層仍等待所有執行單元與 NoC 完成，避免只看到指令派送完畢就過早進入下一個 phase。策略搜尋仍在 Python 編譯階段完成。介面與同步規則詳見 [MainCtrl 說明](../../Core/MainCtrl/README.md)。

## 自動選擇方式

`partition.py` 對每層列出可行候選，以動態規劃選擇整段 MLP 的最低估計成本組合：

\[
D_i(s)=L_i(s)+\min_t\left[D_{i-1}(t)+R_{i-1}(t,s)\right]
\]

`L` 包含每層的權重讀取、Array 運算、DMA、bias／activation，以及輸入切分所需的 reduction。第一層另包含輸入讀取；`R` 是前後層布局轉換。最後選擇時還會加入最終 Gather／export 成本。

候選數固定為 5，轉移搜尋為 `O(層數 × 5²)`；實作也保留最佳路徑，供產生指令使用。每次推論直接執行編譯好的計畫，不會重新搜尋或試跑所有候選。

成本模型讀取現有 Array、DMA、Vector、DRAM 與 NoC 的相關常數，並採用近似的指令發送及 phase 開銷。各 core 的獨立運算取最大成本；遠端傳輸的 sender、network、receiver 採序列成本。它沒有精確重現所有指令重疊和控制器週期，**最佳化的是估計成本，不能保證是實際模擬時間最快的計畫**。

## 逐層實測 cost 模式

`profile_partitions.py` 會為每層的每個可行候選建立一個獨立運算 probe，各執行一次。Probe 使用完整模型的參考 activation 作為該層輸入，包含相同的權重讀取、Array、DMA、bias／activation，以及必要的 reduction。每一個候選輸出都會與完整層的參考結果比較。

相鄰兩層之間，每個可行的策略配對也會量測一次資料轉換成本；兩邊各有五個候選時是 25 個配對。轉換前先準備來源布局，準備時間不列入轉換成本。全部 probes 編入一份 MainCtrl 可執行的 profiling 排程，避免為每個候選重新啟動一次模擬器。

成本計算區分：

- 第一層：輸入讀取加上層內執行成本。
- 其他層：只計層內執行；輸入如何到達由層間轉換成本負責，避免重複計算。
- 最後一層：另加最終 Gather／export。
- 初始 idle／控制器啟動的固定開銷另外紀錄，加入所選計畫總成本。

畫面會列出各層的 `single`、`output2/4`、`input2/4` 成本。完整的層內成本與轉換矩陣存於 `.runs/<model>/4core_profile/profiled_costs.json`。動態規劃直接使用此完整量測表，沒有缺漏項目時才接受，不會默默混入解析估計。

選出的正式執行結果在 `.runs/<model>/4core_profiled_plan/`，其輸入依照完整模型的實際資料流傳遞，並再次做端到端數值檢查。Profiling 目錄的 `comparison_4core.json` 是整批 probes 加上資料準備的總時間，**不能視為單次模型推論時間**；應查看正式執行目錄的結果。

`partition_plan.json` 中，`selection_cost_source` 為 `systemc_profile` 或 `analytical`，`selection_cost_cycles` 是用來選擇計畫的成本；原有 `estimated_cycles` 保留為解析式對照值。實測模式選出的是這個候選集合與量測表下的最低成本組合，仍受現有模擬器及其記憶體／NoC 模型限制。

獨立編譯器可用 `--profile-costs <json>` 重用已量測的表；會檢查模型指紋及成本／硬體設定是否相符。相同量測表也會保存到正式計畫目錄。

### 每核 Array 容量與權重分塊

四個實體 core 都啟用 bounded MLP 路徑，包括固定四核輸出切分及編譯計畫模式：

| Buffer | 每核容量 | 執行時行為 |
|---|---:|---|
| Array 權重 bank | 16 KiB FP32 | 大 shard 按連續輸入 rows 分塊讀入；每塊都計入 DRAM 等待、bank 填入及計算時間 |
| Array 輸入 scratch | 4 KiB，即 1024 FP32 | DMA 在接收或配置 Array buffer 前檢查範圍，ArrayUnit 再檢查實際輸入大小 |
| Array 輸出 scratch | 4 KiB，即 1024 FP32 | ArrayUnit 在計算前檢查輸出維度，DMA 也檢查對應傳輸範圍 |

例如 1024×128 的每核權重 shard 是 512 KiB，會分成 32 塊、每塊 32×128 FP32；不會先將整份 shard 讀到 Array bank。部分和保留在有容量限制的輸出向量中，直到所有輸入 rows 完成，之後才做跨 core reduction、bias 與 activation。

分塊由 ArrayUnit 執行，MainCtrl 繼續派送原本的 `ARRAY IS` 指令；計畫記錄各 shard 的 `weight_tile_rows`、`weight_tiles`。成本模型逐塊估計 DRAM 與 bank fill 成本。超過本地 4 KiB 輸入／輸出上限的策略不參與搜尋，編譯器會嘗試其他可行的 input/output 切分；目前不另外做輸入／輸出 scratch 的細分塊。

`comparison_4core.json` 的 `memory_profile` 為 `bounded-array-v2`，`core_memory` 列出各 core 的實際 bank／scratch 峰值、權重讀取次數、bytes 與填入週期。Vector 仍有自己的 2048-element 容量檢查；DMA 中間 gather buffers 與整體 SRAM 生命週期尚未統一建模，不能把這三個 Array buffer 的限制解讀為整個 core 的總 SRAM 上限。

外部 DRAM 本輪仍為每核獨立的 legacy 設定，尚未加入四核共用總頻寬的競爭。容量統一不等於已完成單核／四核的完整公平效能比較。

新版計畫使用 `MLP_PLAN 2`，接著列出 `MEMORY 16384 4096 4096`，由 MainCtrl 共用解析器檢查是否符合實際硬體。四核 runner 會拒絕直接執行舊版 unbounded manifest，請重新執行編譯器或入口程式。舊的 cost 表也因記憶體 profile 變更而失效；`--alpa profile` 會重新量測。既有 `partition_plan.json` 仍可用 `--plan` 重用策略選擇並重新編譯。

## 分開編譯與執行

```bash
python3 new_code/examples/mlp_4core_noc/compile_plan.py \
  --model model/mlp_512_512_128_20 --output .runs/manual_plan --strategy auto
cmake --build new_code/build --target run_mlp_4core_noc -j4
./new_code/build/bin/run_mlp_4core_noc .runs/manual_plan
```

可用 `--plan <json>` 取代 `--strategy`，指定每層策略。JSON 格式如下，層數必須與模型相同：

```json
{
  "layers": [
    {"strategy": "output", "cores": 4},
    {"strategy": "input", "cores": 4},
    {"strategy": "input", "cores": 2}
  ]
}
```

根目錄入口對應選項為 `--partition-plan <json>`。也可以將已產生的 `partition_plan.json` 作為 `--plan` 輸入，重現其策略；其他衍生欄位會重新計算，不會直接採用手動修改的切片或 phase。

獨立編譯器另提供 `--cost-model <json>`，覆寫 `CostModel` 的部分估計或容量參數，例如 `{"max_weight_shard_bytes": 262144}`。這些覆寫只影響編譯規劃，不會修改 C++ 模擬器參數。

`max_weight_shard_bytes` 是額外的 shard 准入限制，與實際 16 KiB bank 不同。bank／scratch 容量必須與 C++ 硬體常數一致，不能只修改成本 JSON 來放寬實際容量。要改硬體容量，需修改 `array_params.h` 並重新建置。

## 主要檔案與結果

| 檔案 | 用途 |
|---|---|
| `compile_plan.py` | 模型驗證、策略選擇、完整模型 reference 匯出、切分及排程產生 |
| `profile_partitions.py` | 逐層候選與層間轉換的 SystemC 實測、候選數值檢查及 cost 表 |
| `partition.py` | 候選、成本模型、層間轉換、動態規劃及指令 lowering |
| `Core/MainCtrl/ExecutionPlan.h` | MainCtrl 與 runner 共用的 manifest 格式解析與檢查 |
| `Core/MainCtrl/MainCtrl.cpp` | 每個 core 的計畫載入、本地指令預先解碼、phase 選擇及派送 |
| `PlannedExecution.h` | runner 的模型檢查、跨 core barrier 與時間紀錄 |
| `partition_plan.json`（產物） | 每層策略、core 切片、權重 bytes、成本參數、候選搜尋紀錄、phase 與 NoC payload bytes |
| `execution_plan.txt`（產物） | 由上述計畫 lowering 的執行 manifest，列出每個 phase 的參與者與指令檔 |
| `comparison_4core.json`（產物） | 實際模擬時間、每個 phase 的時間、策略及數值檢查結果 |

Runner 有 manifest 時依照排程執行，不會自行重新推算分割範圍。執行前會檢查版本、模型尺寸、core 編號及指令檔。重新執行 legacy generator 會清除舊的 plan 標記，避免誤用；重新編譯則在最後才發佈執行 manifest。

`comparison_4core.json` 的 `plan_executor` 欄位為 `MainCtrl`，表示本次由核心控制器持有計畫並選取本地指令。

最小容量驗證：先建置 runner，再執行 `python3 new_code/examples/mlp_4core_noc/test_bounded_runtime.py --runner new_code/build/bin/run_mlp_4core_noc`。它使用暫存模型驗證大型／不整除權重分塊、DMA／Array 越界拒絕、舊 manifest 拒絕，以及小模型完整 profiling 與選路徑後的實際執行。

小型規劃器檢查可執行：

```bash
python3 new_code/examples/mlp_4core_noc/test_partition.py
```

它檢查動態規劃與小型完整枚舉一致、相符切片的本地傳遞與 reduction 順序，以及容量／手動計畫的拒絕條件。數值正確性由實際 runner 對完整 FP32 MLP 參考值檢查。所有模擬時間仍受現有未經硬體校準的模型參數影響。
