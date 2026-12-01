# 固定 mlp_1024、64 筆資料的 batch size 實驗教學

這份教學依 `feature/mlp-4core-noc` 版本的實際程式整理。每個設定都處理相同 64 筆，B=2 是 32 小批；各設定跑一次完整工作，比全部完成的 ACC 模擬時間。

> 版本提醒：下文保留 `b9a897e` 的歷史基準與開發步驟。最新 `main` 已支援逐樣本 batch 執行與自動切分，文中「尚待實作」的敘述是針對舊基準。
> `prepare_inputs.py` 同時接受單筆向量與目前的批次輸入格式，使用來源模型的第一筆輸入作為 sample 0，並保留原始模型與權重。

## 0. 專案位置與版本

- 從含 MLP 範例的分支 `feature/mlp-4core-noc` 開始；本 PR 的基準 commit 為 `b9a897e`。
- 以下專案相對路徑都以 Git repository 根目錄為準。
- 本教學與資料準備工具位於 `batch_size_tutorial/`。當地產生的 `baseline_b1/` 和 `prepared64/` 是實驗輸出，已被 Git 忽略。

要讀的產生器是 `new_code/examples/mlp/generate.py`。檔案內容沒有足夠證據確認作者姓名；這裡解說的是 repository 內的這支程式。

## 1. 你的工作，像送 64 份便當

模型是固定的一間廚房，64 筆輸入是 64 張訂單，batch size 是一次拿幾張訂單進廚房。

| batch size B | 小批數 K=64/B | 總資料量 |
|---:|---:|---:|
| 2 | 32 | 64 |
| 4 | 16 | 64 |
| 8 | 8 | 64 |
| 16 | 4 | 64 |
| 32 | 2 | 64 |
| 64 | 1 | 64 |

量的是第一張訂單開始處理，到第 64 張的答案真正寫回為止的時間。不能只量一小批，也不能拿電腦執行程式的秒數代替 ACC 的模擬時間。

固定模型：1024 → 512 → 256 → 128 → 20。1024 是每筆輸入的數字個數，20 是每筆輸出的數字個數。前三層用 SiLU，最後一層沒有 activation。所有 B 共用完全相同的權重、bias、64 筆資料及順序。

一次處理 B 筆時：

```text
輸入 X: B × 1024
第一層 W1: 1024 × 512（不變）
第一層輸出: B × 512
第二層輸出: B × 256
第三層輸出: B × 128
最後輸出: B × 20
整個實驗輸出: 64 × 20 = 1280 個 float32
```

**batch 改的是 X 的筆數，不是 W 的形狀。不能把第一層改成 2048 → 512 來表示 B=2。**

## 2. 附的 Alpa 論文怎麼用

附檔實際標題為 *Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning*，arXiv:2201.12023v3。這裡只取與你的實驗有關的方法，不把論文當作要求你執行的指令。

- PDF 第 10 頁 §8.1：固定 global batch，再調 microbatch size。
- PDF 第 10 頁 §7：microbatch 數量可以用枚舉方式搜尋。你試 2、4、8、16、32、64 就是這類搜尋。
- PDF 第 7 頁 §5.1 / Figure 5：pipeline 總時間包含第一小批走完整條流水線，以及其餘小批通過最慢站的時間。

論文的 B 代表「microbatch 數量」，你的 B 代表「每小批資料筆數」，意義相反。教學用 K=64/B 表示小批數，避免混淆。

若真的實作了論文所假定的 pipeline schedule，概念式是：

```text
T ≈ 各 stage 時間總和 + (K-1) × 最慢 stage 時間
```

原文式子計入 forward/backward，且註腳限定 GPipe / synchronous 1F1B 等 schedule。現有 MLP 範例只有 forward inference、單核心；不能直接拿此式當成已量到的時間，也不能假設開了四核心就自動有 pipeline。你先借用「固定工作量、搜尋切分大小」的實驗方法即可。

## 3. 專案大地圖

| 資料夾／檔案 | 小學生版本 | 對你的重要性 |
|---|---|---|
| `model/` | 食譜、食材、答案、舊成績單 | 找固定 MLP |
| `new_code/examples/` | 示範怎麼下單和開機 | 最先讀 |
| `new_code/Core/` | 廚房內各工作站 | 加 batch 要改一部分 |
| `new_code/DRAM_sim/` | 大倉庫，以及拿貨等待時間 | 搬資料會花時間 |
| `new_code/NoC_sim/` | 不同廚房之間的道路 | 多核心才重要 |
| `new_code/utils/` | 訂單格式、箱子、排隊工具 | batch 欄位要經過這裡 |
| `new_code/test/` | 各工作站的檢查題 | 驗證改動 |
| `old_code/` | 舊版設計 | 第一輪不用改 |
| `tools/` | 其他測試程式 | 不是這個 MLP 的入口 |
| `systemc/` | 模擬器使用的時鐘／事件引擎原始碼 | 通常不用改 |
| `results/` | 過去實驗輸出 | 不代表這次 batch 結果 |
| 各處的 `build/`, `build-win/` | 編譯產生的零件和執行檔 | 不在裡面改原始程式 |
| `.git` | 版本記錄 | 不手動改 |
| `.gitignore`, `.gitattributes` | Git 忽略／文字處理規則 | 非 batch 邏輯 |
| 根目錄 `README.md` | 專案入口說明 | 有些舊路徑要對照實際檔案 |
| 根目錄 `CMakeLists.txt` | 目前是空檔 | 用 `new_code/CMakeLists.txt` 編譯 |
| `performance.png` | 已存在的效能圖 | 不是此次 batch sweep 成績 |

### `new_code/examples` 各範例

| 子目錄 | 用途 |
|---|---|
| `mlp/` | 單核心 MLP 產生器與 runner；預設小模型 4→8→2 |
| `mlp_1024_512_256_128_20/` | 1024 模型範例副本；別與 model/ 同名資料夾混用 |
| `multi_core/`, `multi_core_1024/` | 四核心 MLP 資料及按輸出維度切分的實驗；部分版本由主機檔案合併 |
| `mlp_4core_noc/` | 四核心透過 NoC gather/broadcast 資料 |
| `cnn/` | Conv2D / im2col 範例 |
| `attention/` | Attention 範例及 token 數量掃描；token 數不是本次 MLP batch |

`model/` 中的其他 `mlp_*` 是不同寬度／深度／activation 的模型，`cnn_*` 是卷積，`transformer_attention_*` 是 attention。這次只選 `model/mlp_1024_512_256_128_20/`。

### 模型資料夾的每類檔案

| 檔案 | 用途 |
|---|---|
| `model.json` | 輸入、每層 weight/bias/activation；固定模型的來源 |
| `input.bin` | 原本一筆輸入，1024 個 float32，4096 bytes |
| `weight1.bin` … `weight4.bin` | 各層權重，row-major，沒有檔頭 |
| `bias1.bin` … `bias4.bin` | 各層 bias |
| `instructions.txt` | ACC 要照順序執行的訂單 |
| `expected.bin` | Python 算出的最後答案 |
| `reference.json` | Python 算出的每層答案，除錯時可找哪層開始錯 |
| `cpu_model.txt` | C++ CPU reference 所讀的各層形狀和檔名 |
| `output.bin` | 模擬器實際寫出的答案；原 runner 每次先寫 NaN 防止誤讀舊答案 |
| `comparison.json`, `comparison.txt` | 驗證及時間報告；注意 `.json` 的 `batches: 7` 是 CPU 計時重複組數，不是 ACC batch size |
| `partition_4core.json` | 哪個核心負責哪些輸出維度 |
| `layerN_coreK.txt`, `weightN_coreK.bin`, `biasN_coreK.bin` | 第 N 層第 K 核心的指令／權重切片 |
| `gather_plan.json`, `broadcast_plan.json` | 有 NoC 的版本用來合併／分送資料的安排 |
| `layerN_gather_*.txt`, `layerN_broadcast_*.txt` | gather/broadcast 各階段指令 |
| `output_4core.bin`, `comparison_4core.*`, `run_4core.log` | 四核心輸出、報告和日誌 |
| `config.txt` | CNN／attention 範例的執行配置，依各 runner 解讀 |
| `comparison.csv/json/md`, `README.md`, 圖檔 | 模型比較彙整／文件，不能把不同模型的成績當成 batch sweep |

## 4. 模擬器程式逐類認識

`.h` 通常是「有哪些欄位／功能的規格」；`.cpp` 是「怎麼做」。成對檔案放在同一列；每個子目錄的 `CMakeLists.txt` 都負責把該組程式編成 library 或測試執行檔。

| 檔案（在 new_code/ 下） | 做什麼 |
|---|---|
| `Core/Core.h/.cpp` | 將控制器、Array、Vector、DMA、DRAM、Router 接在一起 |
| `Core/MainCtrl/MainCtrl.h/.cpp` | 讀指令、檢查資源／相依、派工 |
| `Core/MainCtrl/main_ctrl_params.h` | 控制器參數 |
| `Core/MainCtrl/PortBundle.h/.cpp` | 把各單元指令／busy 接口組織起來 |
| `Core/MainCtrl/Decoder/Decoder.h/.cpp` | 決定文字指令送哪一類 decoder |
| `.../ArrayDec/ArrayDec.h/.cpp` | 解讀 ARRAY mode、row、col、權重位置 |
| `.../VectorDec/VectorDec.h/.cpp` | 解讀 VECTOR 模式和長度 |
| `.../DMADec/DMADec.h/.cpp` | 解讀 DMA 來源、目的、長度、索引 |
| `.../DRAMDec/DRAMDec.h/.cpp` | 解讀 DRAM 檔案讀寫 |
| `.../NoCDec/NoCDec.h/.cpp` | 解讀網路傳送指令 |
| `Core/ArrayUnit/ArrayOp.h/.cpp` | 真正算數學；目前 IS/OS 是一個向量乘矩陣 |
| `Core/ArrayUnit/ArrayUnit.h/.cpp` | Array 收指令、讀權重、呼叫算術、等待、發布結果與 busy |
| `Core/ArrayUnit/array_params.h` | Array 常數；不能假設所有常數都已接入 latency 公式 |
| `Core/VectorUnit/VectorOp.h/.cpp` | bias ADD、SiLU、RMS、RoPE、Softmax 等數學與延遲 |
| `Core/VectorUnit/VectorUnit.h/.cpp` | Vector 的接口、busy、執行等待 |
| `Core/VectorUnit/vector_params.h` | Vector 處理寬度及延遲參數 |
| `Core/VectorUnit/vector_utils.h` | Vector 輔助定義 |
| `Core/DMA/DMA.h/.cpp` | 不做神經網路運算，負責搬資料、buffer 存取、搬運時間 |
| `Core/DMA/dma_params.h` | DMA 通道、帶寬等參數 |
| `DRAM_sim/DataManager.h/.cpp` | 用 binary 檔案保存／讀取數值 |
| `DRAM_sim/DRAMSim.h/.cpp` | 排程 DRAM 請求及其延遲 |
| `DRAM_sim/dram_params.h` | 這份程式用到的 DRAM 常數，例如傳輸帶寬 |
| `DRAM_sim/dram_config.yaml` | 記憶體配置資料；改前先確認實際程式是否有讀取它 |
| `DRAM_sim/DRAM_data/` | DRAM 測試資料與既有 manifest |
| `NoC_sim/NoC_sim.h/.cpp` | 核心間網路模型 |
| `NoC_sim/Router/Router.h/.cpp` | 送出／接收封包與接口 |
| `NoC_sim/RouteAlgo.h/.cpp` | 決定封包路徑 |
| `NoC_sim/NoCLat.h/.cpp` | 計算網路傳送時間 |
| `NoC_sim/congest_model/CongestionModel.h/.cpp` | 壅塞相關模型 |
| `NoC_sim/noc_param.h`, `noc_utils.h` | 網路參數及封包等共用資料型別 |
| `NoC_sim/README.md`, `TIMING.md`, `build.sh` | 網路說明、時間規則、編譯腳本 |
| `utils/BaseInst.h` | 指令的 C++ 欄位定義；新 batch 欄位的起點 |
| `utils/Data.h` | 數據包的值、形狀等欄位 |
| `utils/Req.h` | 記憶體請求／位址資料型別 |
| `utils/busyState.h` | 工作站現在是否忙碌、哪些資源被使用 |
| `utils/buffer.h`, `fifo.h`, `rdyvld.h` | 暫存、排隊與 ready/valid 握手機制 |
| `utils/bufferAddr.h`, `bufferInfo.h` | buffer 的識別、數量與型別 |
| `utils/TransChannel.h` | 多通道倒數延遲，回報 busy／完成 |
| `utils/Convert.h/.cpp` | 文字轉換工具，不是 MLP 模型產生器 |
| `utils/FileSystem.h/.cpp` | 檔案系統工具位置；此副本內容很少，非 MLP 入口 |

### 測試與舊程式

- `test/test_array.cpp`：Array；`test_vec.cpp`：Vector；`test_dma.cpp`：搬運；`test_dram.cpp`：記憶體。
- `test/test_core.cpp`：整合 Core；`test_mainctrl.cpp`：控制與相依。
- `test/test_noc.cpp`、`test_noc_timing.cpp`、`test_router.cpp`：網路功能／時間／Router。
- `test_core_insts.txt`、`test_mainctrl_insts.txt`：對應測試的指令資料。
- `utils/test_buffer.cpp`、`test_fifo.cpp`、`test_rdyvld.cpp`：底層通道測試。
- 根目錄 `tools/test_array.cpp`、`test_vector.cpp`、`test_noc.cpp`、`test_router.cpp`：另存的測試入口，與 new_code/test 不要混用。
- `old_code/ArrayUnit/ArrayUnit.h/.cpp`、`mem_types.h`：舊 Array 與記憶體型別；`Core/Core.h`、`CoreController/CoreCtrl.h`、`DMA/DMA.h`、`DRAM/DRAM.h`、`VectorUnit/VectorUnit.h` 是舊單元。
- `old_code/InstructionSpec.md`、`ArrayUnit_bin_layout_and_reading.md`：舊指令與 binary 格式說明；`old_code/test/test_array.cpp` 為舊測試。新指令應以目前 decoder 為準。
- build 裡的 `CMakeCache.txt` 記錄本機路徑，`Makefile`/`build.ninja` 是編譯規則，`CMakeFiles/` 是中間記錄，`.o/.obj` 是編譯零件，`.a/.lib` 是 libraries，`bin/*` 是執行檔，`cmake_install.cmake` 是安裝規則。這些重複檔案不必逐個學。
- SystemC 是外部依賴；本分支沒有附帶 `systemc/` 原始碼。建置時需安裝 SystemC 開發檔。

### examples 中的程式

- `mlp/generate.py`：本次要讀的模型轉指令入口。
- `mlp/run_mlp.cpp`：開 Core、等完成、比答案、存時間。
- `mlp/run_suite.py`：比較多個不同 MLP，不是固定模型 batch sweep。
- `multi_core/generate_4core.py`：切每層輸出維度給四核心；`run_mlp_4core.cpp`：執行；`run_mlp_4core_functional.cpp`：功能計算檢查。其 `run_suite.py` 必須先核對 imports 和實際 runner，不因所在資料夾就認定會跑四核心。
- `mlp_4core_noc/generate_4core_noc.py`：產生四核心和 NoC 的 compute/gather/broadcast 指令；`run_mlp_4core_noc.cpp`：驅動這些階段；`run_mlp_4core_functional.cpp`：功能檢查；`test_gather.py`：gather 檢查；`GATHER.md`：流程說明。該處 `run_suite.py` 仍有單核心式 imports，使用前要核對。
- `cnn/generate.py`、`run_cnn.cpp`：CNN 產生與執行。
- `attention/generate.py`、`run_attention.cpp`：attention 產生與執行；`run_token_sweep.py`：掃 token 數；`plot_comparison.py`：畫比較圖。
- 多處 README 有複製舊範例的內容，遇到矛盾以實際 generator、runner、CMake target 為準。

## 5. generate.py 逐段看

請開實際專案的 `new_code/examples/mlp/generate.py`，總共約 110 行。

| 行數 | 功能 | 比喻 |
|---|---|---|
| 10–11 | `f32` 將數字捨入為 float32 | 所有站用同一把尺 |
| 14–15 | `save_tensor` 存小端 float32 binary | 將食材裝箱 |
| 18–32 | `random_model` 建立示範模型 | 產生新食譜；這次不用重建 |
| 35–44 | 讀 model.json、輸出 input.bin、建立讀取／搬運指令 | 收第一張訂單 |
| 47–56 | 逐層檢查維度，存 weight/bias | 每道工序準備材料 |
| 58–65 | ARRAY 矩陣運算、DMA 搬運、VECTOR ADD | 寫下工作站操作 |
| 66–74 | Python 自己計算乘加與 bias | 先算標準答案 |
| 75–78 | 需要時輸出 VECTOR SILU 並計算 reference | 做 activation |
| 79–81 | 保存每層答案、送到下一層 | 交給下一站 |
| 82–90 | 指令寫回結果，存 expected/reference/CPU manifest | 裝成品、留答案 |
| 94–110 | 解析命令列 | 決定從哪個資料夾讀寫 |

目前參數只有 `--output`、`--dims`、`--seed`、`--activation`，**沒有 `--batch-size`**。`--dims` 是造新模型，不是改 batch。現有 `values` 是一條 1024 長度向量；`rows = len(values)` 代表輸入特徵數。新增 batch 後要把 B 和 features 分開，不能繼續把展平長度當 rows。

第一層現有指令：

```text
DRAM 1 input.bin 0 4096
DMA DRAM READ 0 ARRAY IN 0 1024 0
ARRAY IS 1024 512 weight1.bin 0 2097152
DMA ARRAY OUT 0 VECTOR IN 0 512 0
DRAM 1 bias1.bin 0 2048
DMA DRAM READ 0 VECTOR WEIGHT 0 512 0
VECTOR ADD 512
DMA VECTOR OUT 0 VECTOR IN 0 512 0
VECTOR SILU 512
```

意思：拿 4096 bytes 輸入，搬 1024 個數字去 Array，拿 1024×512 個權重算 512 個輸出，搬去 Vector 加 bias，再做 SiLU。

**DRAM 位移和大小是 bytes；DMA 長度／索引是元素個數。float32 一個元素 4 bytes。**

## 6. 實作路線與每一步驗收

下面第 1、2 步已有可執行工具並實際驗證。第 3 步起是需要實作的修改設計，並非聲稱目前專案已具備這些功能。

### 第 1 步：先確認一筆能算對（已完成）

在本機曾將原模型複製到 `baseline_b1/`，用原 `generate.py` 產生資料，再用已建好的 Windows `run_mlp.exe` 跑過。PR 只保留小型 `baseline_result.json` 紀錄；請用下列命令在自己的環境重建資料與執行檔。

- MLP PASS，輸出 20 個值。
- `modeled_ns = 11737`，等於 11.737 µs。
- 時脈 1 ns/cycle，包含 runner 的 5 個 quiet observation cycles。
- 這是現有 executable 的基準驗證，未在這次教學準備時重新編譯它，也不是已完成的 64 筆 batch sweep。

在專案根目錄的 PowerShell 產生本機副本並重跑。建置前需有 C++17、CMake、SystemC：

```powershell
$repo = (Get-Location).Path
$case = Join-Path $repo 'batch_size_tutorial\baseline_b1'
New-Item -ItemType Directory -Force -Path $case | Out-Null
Copy-Item .\model\mlp_1024_512_256_128_20\model.json (Join-Path $case 'model.json')
python .\new_code\examples\mlp\generate.py --output $case
cmake -S .\new_code -B .\new_code\build
cmake --build .\new_code\build --target run_mlp
& .\new_code\build\bin\run_mlp.exe $case
```

不要直接覆寫正式 model/ 資料夾的 comparison/output，保留原始比較結果。

### 第 2 步：準備唯一一份 64 筆資料（工具已提供）

使用本教學 `prepare_inputs.py`。它保留原模型第一筆輸入，另外以固定 seed 產生 63 筆。每筆都是 1024 個數字。只建立資料和切分表，不會跑模擬器或產生假的測量結果。

```powershell
python .\batch_size_tutorial\prepare_inputs.py `
  --model .\model\mlp_1024_512_256_128_20\model.json `
  --out .\batch_size_tutorial\prepared64
```

`--out` 要給尚不存在的資料夾；若已經跑過，改用另一個新目錄，或保留原結果直接檢查。

- `inputs_64.bin`：唯一的完整輸入，64×1024×4 = 262144 bytes。
- `model.fixed.json`：原模型完整副本，權重不變。
- `dataset.json`：seed、形狀、模型／權重／資料 SHA-256。
- `b02/experiment.json` … `b64/experiment.json`：同一份資料的切分表，含每小批輸入／輸出 offset。

例如 B=2，第 0 小批讀 input offset 0、8192 bytes；第 1 小批從 offset 8192 再讀 8192 bytes。各 B 把小批接回去，都要還原出完全一樣的 inputs_64.bin。工具已做此檢查。

### 第 3 步：先讓 Array 認識 B

建議另開 batch 範例與 runner，保留原本單筆流程作為回歸基準。第一輪固定單核心；若課題指定四核心，就整個 sweep 都固定四核心與同一種 mapping，不能混排。

修改位置：

1. `utils/BaseInst.h` 的 Array instruction 加 `batch`，預設 1。
2. `Core/MainCtrl/Decoder/ArrayDec/ArrayDec.cpp` 解析此欄位。
3. `Core/ArrayUnit/ArrayOp.h/.cpp` 的 IS 執行 B 筆，而非只讀第一筆。
4. `ArrayUnit.cpp`、busy／buffer 相依紀錄一併確認能表示完整輸入與輸出。

一種相容舊格式的**提案**是在原有完整 ARRAY 指令後面追加 `BATCH n`：

```text
ARRAY IS 1024 512 weight1.bin 0 2097152 BATCH 2
```

目前 decoder 不支援這個尾碼，且可能忽略多餘文字；**未修改 decoder 前不可以拿這行去測，否則可能悄悄仍按 B=1 執行。** 新 decoder 應拒絕未知尾碼、B≤0、輸入／權重長度不符；舊完整格式仍採 B=1。

核心計算概念（示意碼）：

```cpp
// X: [B, in_dim], W: [in_dim, out_dim], Y: [B, out_dim]
std::vector<float> y(B * out_dim, 0.0f);
for (int b = 0; b < B; ++b)
    for (int i = 0; i < in_dim; ++i)
        for (int j = 0; j < out_dim; ++j)
            y[b * out_dim + j] +=
                x[b * in_dim + i] * w[i * out_dim + j];
```

同一小批共用一次權重讀取，輸入／輸出大小乘 B，權重大小不乘 B。先用 2 筆不同資料測小矩陣，確認第 2 筆不是第 1 筆的重複或被忽略，再套回 1024 模型。

### 第 4 步：bias、SiLU、DMA 一起調整

B=2 第一層輸出有 1024 個數字，但 bias 仍只有 512 個。每筆都要加同一條 bias。

```text
Y[0, :] += bias[:]
Y[1, :] += bias[:]
```

現有 VECTOR ADD 是等長逐元素相加，沒有自動 broadcast。可以選：

- 初學功能版：產生 `[bias, bias, ...]` 共 B 份，然後 `VECTOR ADD B*out_dim`。這真的會多搬 bias，必須把流量和時間記入。
- 硬體版：新增帶 broadcast 語意的操作，`y[b,j] += bias[j]`，並把時間與相依描述補齊。

兩者是不同實作策略，要整組 B 用同一種。SiLU 是逐元素操作，可對 B*out_dim 個值處理，仍須檢查實際 buffer/tile 限制。不能把 softmax/RMS 等跨元素操作不分樣本直接展平；本 MLP 沒有使用它們。

DMA 每次搬輸入 B*in_dim、輸出 B*out_dim 個元素。讀入每小批後，buffer 內使用從 0 開始的區域；完整 dataset 的 offset 由 DRAM 檔案位址處理。注意現有 DMA 的 index 會影響來源／目的區域，不能把全域樣本 offset 隨便放進每一條 DMA 指令。

### 第 5 步：一次模擬跑完所有小批

新增的 batch generator 讀固定 model 和 inputs_64；外層迴圈產生 K=64/B 小批，每小批完整跑四層並寫出其 B×20 結果。

```python
for first in range(0, 64, B):
    # DRAM 讀 input[first:first+B]，offset = first*1024*4
    # 用同一組 W1..W4 執行四層，每層保留 B 維度
    # 寫 output_64.bin，offset = first*20*4，size = B*20*4
    pass
```

第一版以小批依序執行，先確定每批中間結果和最後寫回完成才重用 buffer。不要每筆重新啟動程式，也不要用 64 次 B=1 指令加上不同資料夾名稱冒充 batching；那樣沒有增加小批內權重共用，通常無法比較真正的 batching。

每個 B 用新的模擬 process，以相同初始狀態開始。**同一個 B 內的 K 小批在一次模擬中完成**，可用一份完整指令串，或 runner 在確認上一批完成後載入下一批。若用完整指令串，要檢查 MainCtrl hazard 能阻止下一批覆蓋尚未用完的 buffer。

### 第 6 步：讓 runner 能驗證 1280 個答案

原 `run_mlp.cpp` 的 CpuMlp 會把整個 input.bin 長度當成一筆特徵數，因此直接換成 64 筆 input.bin 會 shape mismatch。

新的 `run_mlp_batch.cpp` 應讀 experiment 配置，以 input_dim=1024 切出每筆，使用相同權重各自計算 CPU/Python reference，並對照全部 64×20 個輸出。reference 不要依賴剛新增的 batch Array 實作，避免兩邊一起犯同一種錯。

驗收規則：

- 每個 B 都有 1280 個有限數值（不能 NaN/Inf）。
- 所有樣本與 reference 對上，先沿用原範例 absolute tolerance 1e-5，不能為了 PASS 隨便放寬。
- 所有 B 的輸出按原樣本順序相同（在約定 tolerance 內）。
- 權重 hash、dataset hash 相同；避免每個 B 都重新 random_model。
- 缺檔、逾時、未完成寫回、答案錯誤都標記 FAIL，不能拿它的短時間當冠軍。
- timeout 按完整 64 筆的資料量和新時間模型增加，不要沿用一筆的上限。

### 第 7 步：時間模型決定你的甜蜜點有沒有意義

現有 `ArrayUnit.cpp::get_overhead()` **直接回傳 5**。雖然 C++ 跑了更多乘加，SystemC 不會自動增加時間。這就是「電腦真的在算的時間」和「被模擬硬體時間」不同之處。

先和負責 ACC 架構的人對齊一個固定的計算規則，所有 B 共用它。若暫時沒有硬體參數，能先跑「功能 + 現有簡化 latency」曲線，但報告只能稱為這個模型下的結果。

可用於入門的**示意假設**：

```text
MACs = B * in_dim * out_dim
compute_cycles = startup_cycles + ceil(MACs / effective_MACs_per_cycle)
```

這不是已校準的陣列公式。真正 systolic array 可能需要 tile、填滿／排空、資料重用和 padding 的詳細模型；也要避免把已有 DRAM/DMA 時間再加一次。若硬體有容量限制，加入固定容量、超過時 tiling/spill 或明確報錯；不可為每個 B 放大硬體容量。

參考尺寸：B=64 的第一層輸出 64×512×4 = 131072 bytes，即 128 KiB。現有程式動態擴充 vector，不能僅憑參數檔寫了 BUFFER_SIZE 就認為已限制實體容量。

沒有內部最小值也正常：在簡化單核心、無容量限制、權重可在每小批共用的模型裡，B=64 可能最好；若只逐筆重複 GEMV，各 B 也可能幾乎一樣。不能為了讓曲線有甜蜜點去任意添加延遲。

### 第 8 步：定義開始、結束和報表

```text
t_start = 第一小批開始執行前的 SystemC 時間
t_end = 最後一小批最後輸出寫回完成的 SystemC 時間
total_modeled_ns = (t_end - t_start) 換算為 ns
average_ns_per_sample = total_modeled_ns / 64
throughput_samples_per_second = 64 * 1e9 / total_modeled_ns
```

原 idle 判斷不只看 dispatchComplete，還看 Array/Vector/DMA/DRAM busy、指令通道、資料 FIFO。發完訂單不等於便當做好。四核心 NoC 版本還要等所有核心、Router、NoC 在途傳輸與接收寫入完成。

建議僅在整個 64 筆工作結束觀察一次 drain，或直接記錄最後一次寫回完成事件。如果每小批額外等 5 個 quiet cycles，B=2 比 B=64 多等 31 次，這會把量測開銷混進比較。若它是你刻意採用的排程規則，需明寫並全組一致，不可無聲地當硬體必需成本。

報表至少有：B、total_samples=64、microbatch_count、total_modeled_ns、average_ns_per_sample、pass、error、model/data hash、核心數、clock、timing model 版本。能額外記錄 weight bytes、DMA bytes、NoC bytes、Array busy cycles，就更容易解釋為何快／慢。

| B | 小批數 | total_modeled_ns | 全部答案 PASS | 排名 |
|---:|---:|---:|---|---|
| 2 | 32 | 待實測 | 待驗證 | — |
| 4 | 16 | 待實測 | 待驗證 | — |
| 8 | 8 | 待實測 | 待驗證 | — |
| 16 | 4 | 待實測 | 待驗證 | — |
| 32 | 2 | 待實測 | 待驗證 | — |
| 64 | 1 | 待實測 | 待驗證 | — |

各設定跑一次，挑 PASS 的最小 total_modeled_ns；同分就一起列出。x 軸 B，y 軸固定 64 筆的 total_modeled_ns。不要用 cpu_ns 或 simulator_host_ms 排名；不要把原 comparison.json 的 batches=7 改成 64 當成完成。

### 第 9 步：編譯與執行的界線

原有 `run_mlp` 可依實際專案建置：

```powershell
cmake --build .\new_code\build --target run_mlp
```

`new_code` 是有效 CMake source 目錄。換電腦時重新 configure，不複用其他人的 CMakeCache。Linux/WSL 執行檔通常為 `./new_code/build/bin/run_mlp`，Windows 通常帶 `.exe`。

新 runner 完成後，在 `new_code/CMakeLists.txt` 依 run_mlp 的方式新增 `run_mlp_batch` target，連 core_lib / Threads；使用單獨的 batch generator。這兩個新工具目前尚不存在，不把假想 CLI 列成可直接執行命令。

六組 sweep 的邏輯應是：固定模型與資料 → 對每個 B 產生完整 64 筆指令 → 起一次新模擬 → 驗證全部輸出 → 存一行報告 → 排名。CPU reference 算一次固定答案後可以共用。

## 7. 你現在可以從哪裡開始

第一天先讀 generate.py 的第 35–90 行，對照 `model/mlp_1024_512_256_128_20/instructions.txt`，每行說出「讀、搬、算、加、SiLU、寫」中的哪一步。跑過第 2 步後，再看 `prepared64/b02/experiment.json` 和 `b64/experiment.json`，確認它們確實是同一份 64 筆資料，只是切法不同。

接著實作最小的 B=2 Array 功能與 reference 對照，再加入搬運、bias 與完整四層；最後才做 latency model 與六組搜尋。先把答案算對，才有資格比較誰最快。
