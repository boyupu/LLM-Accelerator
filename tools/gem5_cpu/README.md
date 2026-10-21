# gem5 CPU 模擬器與桌機參考配置

## CPU 的來歷

使用 gem5 官方開源專案的 **v25.1.0.0**，固定 commit
`7a2b0e413d06c5ce7097104abef3b1d9eaabca91`。
安裝腳本將官方原始碼留在 WSL 的建置快取，並將執行檔與工作負載所需的
標頭／ROI 標記組語檔複製到專案內（Git 忽略的）`tools/gem5`。
gem5 是電腦架構模擬器；此處選用其中的 **X86O3CPU** 作為 CPU 基準。

O3CPU 是可設定的亂序執行 CPU 模型。官方說明指出，其設計概念部分參考
Alpha 21264；此處的 X86O3CPU 執行的是 x86 指令，而不是 Alpha 指令。
現在提供 `desktop-haswell` 與 `legacy` 兩種配置。模型入口與 MLP／Transformer
shell runner 預設使用前者；底層 `run_cpu.py` 預設保留 legacy，供舊指令重現。
桌機配置參考 Intel Core i5-4570 的公開規格與 Haswell 文件，仍未校準到實體
晶片，也沒有經過本專案的 180 nm 實體設計驗證。請稱為「Haswell 桌機參考配置
的 gem5 X86O3CPU 模擬」，不要稱為 i5-4570 的實測成績或精確複製。

## 功能

| 功能 | 模擬的行為與用途 |
| --- | --- |
| 指令管線 | 取指、解碼、暫存器重新命名、發射／執行／寫回、提交 |
| 亂序執行 | 在資料就緒與資源允許時先執行可進行的指令，並依序提交結果 |
| 分支預測 | 模擬預測與預測錯誤後的管線恢復 |
| 運算單元 | 依功能單元的數量、延遲及管線設定安排整數、浮點與 SIMD 等操作 |
| 記憶體存取 | Load/store 排程、快取命中／未命中以及記憶體回應時間 |
| 統計 | 輸出模擬 cycles、指令數、IPC 與快取等統計；實際欄位依 stats.txt 為準 |

目前使用 SE（syscall emulation）模式：執行 Linux x86-64 靜態連結程式，
由 gem5 模擬必要的系統呼叫；不需要啟動完整 Linux 作業系統。

## CPU 與加速器的時脈

桌機配置的 CPU 固定 **3.2 GHz**，加速器仍讀取 `simulation_clock.h`，目前為
**1 GHz**；CPU 與 uncore／記憶體使用分開的 clock domain。比較時使用各自的
時間，不能直接相除兩邊的 cycles。4 THz gem5 tick 頻率能精確表示 312.5 ps
CPU 週期；這是模擬時間解析度，不是 CPU 時脈。

桌機預設 `--cpu-clock-mode base`，代表參考平台基頻；使用
`--cpu-clock-mode matched` 才將 CPU 核心時脈對齊加速器。matched 保留相同桌機
快取與 DDR3 配置（uncore 仍假設為 2 GHz），不是將整台平台的頻率同比縮放。
同時脈用於架構控制實驗，實務配置比較不強制同時脈。

只有 `legacy` 模式才共用 `new_code/utils/simulation_clock.h` 中的
`kClockPeriodPs = 1000`，也就是 **1 GHz、1 ns/cycle**。

- 完整 Transformer 加速器 `run_full.cpp` 的時脈與每次模擬步進使用此常數。
- `run_cpu.py --platform legacy` 讀取同一常數來設定 CPU 的 SrcClockDomain。
- 如果另外指定 `--clock`，程式會檢查其週期；與加速器不同便拒絕執行。
- 修改共同常數後，必須重新編譯加速器，才會更新其執行檔。
- 這項共用設定目前涵蓋完整 Transformer 比較程式；其他獨立 example 尚未整合。

換算使用 `模擬時間 = cycles × clock period`。legacy 的 10,000 cycles = 10 µs；
桌機配置的 10,000 cycles = 3.125 µs。
這是被模擬 CPU 的時間，與 Windows 電腦的實際 CPU 時脈或執行 gem5 所花時間無關。
1 GHz 是目前加速器程式的模擬設定，不代表已驗證 180 nm 硬體可以達到此時脈。

## 目前 CPU 配置

| 項目 | desktop-haswell（入口預設） | legacy |
| --- | --- | --- |
| CPU | X86O3CPU，MLP 可選 1／4 核，每核 1 thread | O3／Minor，1／4 核 |
| CPU 時脈 | 預設固定 3.2 GHz；matched 可對齊加速器，無 turbo／DVFS | 共用設定，現在 1 GHz |
| 前端／提交寬度 | fetch／decode／rename／dispatch／commit = 4，issue／writeback = 8 | gem5 O3 預設各 8 |
| 佇列 | ROB 192、IQ 60、LQ 72、SQ 42 | O3 預設 |
| L1I／L1D | 每核各 32 KiB、8-way | 每核各 32 KiB、2-way |
| L2 | 每核私有 256 KiB、8-way | MLP steady 共用 2 MiB；cold 預設無 |
| L3 | 所有核心共用 6 MiB、12-way | 無 |
| 主記憶體 | 16 GiB，雙通道 DDR3-1600，以 MemCtrl 模擬 bank／row／refresh／排隊 | 512 MiB SimpleMemory，50 ns／25.6 GiB/s |
| DRAM 理論總頻寬 | 25.6 **GB/s**（十進位），所有核共享 | 25.6 **GiB/s**（二進位），所有核共享 |

單核桌機測試只啟用一個 O3 core，仍保留相同的共享 L3 與記憶體，作為核心數
對照；不是宣稱存在單核 i5-4570。cold 不做 forward 暖機，但不會移除桌機的
實體快取階層；steady 仍為兩次暖機加三次量測。

### 規格依據與模型假設

- [Intel i5-4570 官方規格](https://www.intel.com/content/www/us/en/products/sku/75043/intel-core-i54570-processor-6m-cache-up-to-3-60-ghz/specifications.html)：4 核／4 執行緒、3.2 GHz 基頻、6 MB LLC、雙通道 DDR3-1600、25.6 GB/s。
- [Intel Optimization Reference Manual Volume 2](https://cdrdv2-public.intel.com/821614/356477-Optimization-Reference-Manual-V2-050.pdf)，第 1 章：Haswell 的管線、佇列與快取組織。gem5 的 x86 micro-ops 不等同 Intel micro-ops，寬度／佇列只是近似對應。
- [gem5 DDR3 模型](https://github.com/gem5/gem5/blob/v25.1.0.0/src/python/gem5/components/memory/dram_interfaces/ddr3.py)：Micron DDR3-1600 時序，tCL／tRCD／tRP = 13.75 ns，含 refresh 與 bank 時序；16 GiB 為本專案選擇的 DIMM 容量，不是 CPU 固定規格。

快取的 gem5 tag／data／response latency 分別設定 L1 = 2／2／2、L2 = 6／6／6、
L3 = 12／12／12 cycles；這些是各 stage 參數，不是經量測的端到端命中延遲。
L1／L2 使用 CPU clock；L3、共用匯流排與記憶體控制器使用假設的 2 GHz uncore。
MSHR、匯流排寬度與 64-byte channel interleave 都是明列的模型假設。
classic coherent crossbar 不等於 Intel ring／slice hash／inclusive LLC；
功能單元、分支預測器、TLB 沿用 gem5，沒有加入 Intel uop cache 或硬體預取器。
工作負載仍為通用 x86-64 編譯的 C++ 參考迴圈，不是最佳化 BLAS／AVX2 基準。

O3 的寬度是模型管線的寬度上限，不能直接解讀成每 cycle 完成 8 條 x86 指令。
上述 cache、記憶體及 CPU 資源是目前實驗配置，尚未校準到指定的真實處理器。
legacy 的 SimpleMemory 不模擬完整 DDR 的 bank／row 時序。
25.6 GiB/s 是獨立的初始記憶體設定；它並不等於加速器在 1 GHz 下名義上的
256 bytes/cycle（256 GB/s）。因此**時脈相同只是比較的一項條件**，
後續仍須統一工作負載、精度、量測範圍與記憶體假設，才能解讀加速比。

## 使用方式

### MLP 單核與四核

```powershell
.\run.ps1 --model mlp_16_32_8 --batch-size 32 --backend cpu --cpu-cores 4
.\run.ps1 --model mlp_16_32_8 --batch-size 32 --backend cpu --cpu-cores 1
.\run.ps1 --model mlp_16_32_8 --batch-size 32 --backend both --cpu-cores 4 --cores 4 --alpa best
```

互動選單可分別選擇 CPU 與加速器核心數；命令列省略 `--cpu-cores` 時保留單核預設。
使用 `--cpu-platform legacy` 可回到舊模式。`--cpu minor` 與 `--cpu-l2` 僅適用 legacy；
桌機參考配置固定為 O3、私有 L2 與 DDR3，會拒絕這些互斥設定。
CPU-only 模式也接受 `--cores 4`；both 模式的 `--cores` 仍只表示加速器核心數。
四核執行一個共享位址空間的 pthread 工作負載，主執行緒也參與運算，共四個
執行緒將 batch 分成連續且互不重疊的樣本範圍。權重唯讀共用，所有輸出皆驗證。
樣本數不能整除四時仍正確分工；batch 小於四時部分執行緒沒有樣本。
目前沒有沿單筆樣本的特徵維度平行化，Transformer 工作負載仍只支援單核。

執行緒建立、結束和檔案載入排除於 ROI；每次 forward 的派工與完成 barrier
包含在 ROI。steady 保留兩次暖機、三次量測；cold 不做 forward 暖機，但也不計
執行緒建立時間。`roi_cycles` 是整段經過的時脈週期，不是四核週期加總；
`cycles_per_iteration`／`time_per_iteration_us` 是完整 batch 的平均 forward 成本。

legacy 結果沿用原目錄；桌機配置結果使用 `-desktop-haswell-base` 或
`-desktop-haswell-matched`，四核另加 `-cores-4`，
避免覆寫舊配置及單核基準。
`run_metadata.json` 記錄 cores、threads、cache topology、batch_execution 與
worker_sample_counts，也記錄平台、CPU 時脈、快取、DDR3 通道與未校準項目。

WSL 亦可直接執行：

```bash
bash tools/gem5_cpu/run_mlp.sh model/mlp_16_32_8 o3 steady auto 4 desktop-haswell
bash tools/gem5_cpu/run_mlp.sh model/mlp_16_32_8 o3 steady 2MiB 4 legacy
```

### 主動執行完整 Transformer

在專案根目錄的 PowerShell 執行：

```powershell
.\tools\gem5_cpu\run_transformer.ps1 fp32
.\tools\gem5_cpu\run_transformer.ps1 bf16
```

也可以在 WSL 執行 `bash tools/gem5_cpu/run_transformer.sh fp32` 或 `bf16`。
腳本會編譯靜態 Linux x86-64 CPU 程式、載入專案既有的模型資料，
再讓 gem5 的 X86O3CPU 執行完整的 Transformer forward。
`run_full.cpp` 與 gem5 執行的 CPU 程式共用
`new_code/examples/transformer/cpu_model.h` 中的運算圖實作。
FP32 與 BF16 使用各自的模型資料；BF16 在 CPU 上由軟體轉換，並非原生 BF16 指令。

gem5 的 `m5_work_begin/end` 標記包住**一次 forward**，因此載入模型檔、
驗證結果和列印輸出都排除在量測範圍外。程式會比對所有預期輸出，
容許最大絕對誤差 `1e-5`；不通過時會回傳錯誤。
桌機預設結果目錄分別是 `tools/gem5_cpu/m5out-transformer-fp32-desktop-haswell-base`
與 `tools/gem5_cpu/m5out-transformer-bf16-desktop-haswell-base`；matched 使用相應後綴，
legacy 保留舊路徑：

- `run_metadata.json` 記錄 forward 的 ROI cycles、時間、CPU 型號與時脈。
- `stats.txt` 是同一段 forward 的 CPU／cache 統計。
- `config.ini` 記錄 gem5 實際採用的元件與時脈。

若模型檔變更，先依模型目錄的 README 重新產生資料，再執行上述指令。
相同時脈讓時間換算一致；CPU 的快取、記憶體與運算資源目前仍是模擬配置，
因此加速比需要連同這些假設一起報告。
以下是 legacy 配置的歷史資料，不能當作桌機配置結果：
補回原始 Vector 指令的完整硬體延遲下限後，fused FP32 加速器為
57,446 cycles，對應 gem5 CPU 的 535,496 cycles，約 9.32 倍。
BF16 加速器為 57,318 cycles；gem5 CPU 的 2,547,806 cycles 包含軟體 BF16 轉換。
原始延遲與修正細節見 `model/full_transformer_2l_4h_32d/latency_restoration.md`。

### 安裝測試與版本

在專案根目錄的 PowerShell 檢查版本：

```powershell
.\tools\gem5_cpu\gem5.ps1 '--build-info'
```

在 WSL 終端機進入專案根目錄，執行最小安裝測試：

```bash
bash tools/gem5_cpu/build_smoke.sh
tools/gem5/build/X86/gem5.opt --outdir=tools/gem5_cpu/m5out-smoke \
    tools/gem5_cpu/run_cpu.py --binary tools/gem5_cpu/bin/smoke --cpu o3
```

不需要手動給時脈；預設會自動與加速器同步。
輸出有 `stats.txt`、`config.ini` 與 `run_metadata.json`。
metadata 會記錄時脈來源、週期與 CPU／記憶體配置。
smoke 測試只驗證安裝；統計包括整個程式啟動，尚未量測 Transformer forward 的 ROI。
舊的 `run_full.cpp` CPU Time 仍是本機 C++ 執行時間，尚未替換成 gem5 結果。

重新建置（WSL）：

```bash
bash tools/gem5_cpu/build_local.sh
```

編譯暫存放在 WSL 的 `~/.cache/codex-builds/llm-accelerator-gem5-v25.1`，
完成後將執行檔複製回專案內 `tools/gem5/build/X86/gem5.opt`，
並複製編譯 CPU 工作負載需要的 `include/gem5` 與 `m5op.S`。
建置依賴已安裝在 WSL Ubuntu：
`build-essential scons python3-dev zlib1g-dev libgoogle-perftools-dev pkg-config m4 libpng-dev`。

## 官方資料

- [gem5 v25.1.0.0 原始碼](https://github.com/gem5/gem5/tree/v25.1.0.0)
- [O3CPU 架構與來源](https://www.gem5.org/documentation/general_docs/cpu_models/O3CPU)
- [X86O3CPU 定義](https://github.com/gem5/gem5/blob/v25.1.0.0/src/arch/x86/X86CPU.py)
- [O3 預設配置](https://github.com/gem5/gem5/blob/v25.1.0.0/src/cpu/o3/BaseO3CPU.py)
- [時脈與 SE 設定](https://www.gem5.org/documentation/learning_gem5/part1/simple_config/)
- [建置說明](https://www.gem5.org/documentation/general_docs/building)
