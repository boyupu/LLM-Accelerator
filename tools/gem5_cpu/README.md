# gem5 CPU 模擬器與加速器同時脈比較

## CPU 的來歷

使用 gem5 官方開源專案的 **v25.1.0.0**，固定 commit
`7a2b0e413d06c5ce7097104abef3b1d9eaabca91`。
安裝腳本將官方原始碼留在 WSL 的建置快取，並將執行檔與工作負載所需的
標頭／ROI 標記組語檔複製到專案內（Git 忽略的）`tools/gem5`。
gem5 是電腦架構模擬器；此處選用其中的 **X86O3CPU** 作為 CPU 基準。

O3CPU 是可設定的亂序執行 CPU 模型。官方說明指出，其設計概念部分參考
Alpha 21264；此處的 X86O3CPU 執行的是 x86 指令，而不是 Alpha 指令。
它沒有對應到某一顆特定的 Intel 或 AMD 商用 CPU，也沒有經過本專案的
180 nm 實體設計驗證。因此簡報應稱為「gem5 X86O3CPU 模擬基準」。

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

## CPU 與加速器共用時脈

兩者讀取同一個來源：`new_code/utils/simulation_clock.h` 中的
`kClockPeriodPs = 1000`，也就是 **1 GHz、1 ns/cycle**。

- 完整 Transformer 加速器 `run_full.cpp` 的時脈與每次模擬步進使用此常數。
- `run_cpu.py` 讀取同一常數來設定 CPU 的 SrcClockDomain。
- 如果另外指定 `--clock`，程式會檢查其週期；與加速器不同便拒絕執行。
- 修改共同常數後，必須重新編譯加速器，才會更新其執行檔。
- 這項共用設定目前涵蓋完整 Transformer 比較程式；其他獨立 example 尚未整合。

換算使用 `模擬時間 = cycles × clock period`。目前 10,000 cycles = 10 µs。
這是被模擬 CPU 的時間，與 Windows 電腦的實際 CPU 時脈或執行 gem5 所花時間無關。
1 GHz 是目前加速器程式的模擬設定，不代表已驗證 180 nm 硬體可以達到此時脈。

## 目前 CPU 配置

| 項目 | 設定 |
| --- | --- |
| CPU | X86O3CPU，1 core、1 thread |
| 時脈 | 共用設定，現在為 1 GHz |
| O3 管線資源 | gem5 v25.1.0.0 預設；取指／解碼／rename／issue／commit 寬度各 8，ROB 192 entries |
| L1 instruction/data cache | 各 32 KiB、2-way；tag/data/response latency 各設定 2 cycles |
| L2 | 無 |
| 記憶體 | 512 MiB SimpleMemory、延遲 50 ns、頻寬 25.6 GiB/s |

O3 的寬度是模型管線的寬度上限，不能直接解讀成每 cycle 完成 8 條 x86 指令。
上述 cache、記憶體及 CPU 資源是目前實驗配置，尚未校準到指定的真實處理器。
SimpleMemory 不模擬完整 DDR 的 bank／row 時序。
25.6 GiB/s 是獨立的初始記憶體設定；它並不等於加速器在 1 GHz 下名義上的
256 bytes/cycle（256 GB/s）。因此**時脈相同只是比較的一項條件**，
後續仍須統一工作負載、精度、量測範圍與記憶體假設，才能解讀加速比。

## 使用方式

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
每次執行的目錄分別是 `tools/gem5_cpu/m5out-transformer-fp32` 和
`tools/gem5_cpu/m5out-transformer-bf16`：

- `run_metadata.json` 記錄 forward 的 ROI cycles、時間、CPU 型號與時脈。
- `stats.txt` 是同一段 forward 的 CPU／cache 統計。
- `config.ini` 記錄 gem5 實際採用的元件與時脈。

若模型檔變更，先依模型目錄的 README 重新產生資料，再執行上述指令。
相同時脈讓時間換算一致；CPU 的快取、記憶體與運算資源目前仍是模擬配置，
因此加速比需要連同這些假設一起報告。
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
