# CPU 模擬操作與新模型接入指南

這份文件給組員與協助修改程式的 AI 閱讀。專案的 CPU 基準預設使用 **gem5 v25.1.0.0 的 X86O3CPU**，執行 Linux x86-64 程式。MLP 可選單核／四核，每核一個執行緒；Transformer 仍為單核。它會統計被模擬 CPU 的週期；Windows／WSL 主機實際花費的執行時間，以及 `run_full.cpp` 印出的 `CPU Time`，都不是這項週期量測。

目前入口預設 `--cpu-platform desktop-haswell`：以 Intel i5-4570 公開資料建立
桌機參考配置，CPU 使用 3.2 GHz、私有 L1／256 KiB L2、共享 6 MiB L3 與 16 GiB
雙通道 DDR3-1600。這是規格引導的模型，不是經校準的 i5-4570 複製品。
`--cpu-clock-mode matched` 可對齊加速器的 1 GHz，作為排除頻率差異的控制實驗。
`--cpu-platform legacy` 保留舊的 1 GHz、共享 L2 與 SimpleMemory；底層
`run_cpu.py` 仍預設 legacy，供既有直接呼叫重現。完整設定、來源與假設見
[`tools/gem5_cpu/README.md`](tools/gem5_cpu/README.md)。

四核加速器現已共用 25.6 GB/s 總 DRAM 頻寬，讀寫競爭同一傳輸資源；CPU 使用
詳細 DDR3 控制器模型，兩者的記憶體假設仍不同。報告應列出平台與實際時脈，
以模擬時間比較，不能直接相除不同時脈的 cycles。

## 這個 CPU 從哪裡來（下表保留 legacy 配置來源）

| 層次 | 來源與本專案所做的事 |
|---|---|
| 模擬器 | 使用 [gem5 官方開源專案](https://github.com/gem5/gem5)的 [v25.1.0.0 正式版本](https://github.com/gem5/gem5/releases/tag/v25.1.0.0)，固定原始碼 commit `7a2b0e413d06c5ce7097104abef3b1d9eaabca91`。`tools/gem5_cpu/build_local.sh` 從官方倉庫下載、檢查 commit，然後編譯本機的 gem5 執行檔；本專案沒有自行設計一顆 CPU RTL。|
| CPU 核心模型 | 選用 gem5 內建的 [`X86O3CPU`](https://github.com/gem5/gem5/blob/v25.1.0.0/src/arch/x86/X86CPU.py)。官方原始碼顯示它結合 x86 ISA 與 [`BaseO3CPU`](https://github.com/gem5/gem5/blob/v25.1.0.0/src/cpu/o3/BaseO3CPU.py) 的亂序執行模型。gem5 [O3CPU 文件](https://www.gem5.org/documentation/general_docs/cpu_models/O3CPU)說明其設計概念寬鬆參考 Alpha 21264；這**不是** Alpha 指令集，也**不是**某款 Intel／AMD 商用處理器的複製品。|
| 實驗配置 | 本專案的 [`tools/gem5_cpu/run_cpu.py`](tools/gem5_cpu/run_cpu.py) 支援 1／4 core、每核 1 thread、x86-64 SE 模式、共用 1 GHz 時脈、每核各 32 KiB 的 L1 指令／資料快取。MLP steady 預設共用 2 MiB L2，cold 預設無 L2；所有核心共用一份 512 MiB SimpleMemory（50 ns、總頻寬 25.6 GiB/s）。O3 預設的 fetch／decode／rename／issue／commit 寬度各 8、ROB 192 entries，來自上述 gem5 版本的 `BaseO3CPU.py`，並非本專案量測某顆實體 CPU 得到的參數。|
| 被執行的模型 | [`tools/gem5_cpu/cpu_transformer.cpp`](tools/gem5_cpu/cpu_transformer.cpp) 和 [`new_code/examples/transformer/cpu_model.h`](new_code/examples/transformer/cpu_model.h) 是**本專案撰寫**的 Transformer CPU 工作負載，並非 gem5 附帶的預訓練模型或標準 CPU benchmark。gem5 執行編譯後的 x86-64 程式並統計其週期。|

簡報或論文可寫成：「CPU 基準為 gem5 v25.1.0.0（commit `7a2b0e4`）之 X86O3CPU，x86-64 syscall-emulation 模式，單核心／單執行緒，時脈 1 GHz；快取和主記憶體採本專案設定。」gem5 官方[引用指南](https://www.gem5.org/getting_started/)建議引用 *The gem5 Simulator: Version 20.0+*，並在方法中註明使用版本；上列設定與工作負載也應一起交代。這是架構模擬結果，沒有校準到特定商用 CPU，也不是 180 nm 實體晶片量測。

## 第一次在組員電腦上安裝

在有 WSL Ubuntu 的 Windows 電腦，或 Ubuntu Linux 上，先取得本專案並進入專案根目錄。`tools/gem5/` 是本機安裝目錄，已被 Git 忽略；**clone 專案後必須各自建置一次**。

```bash
sudo apt update
sudo apt install build-essential scons python3-dev zlib1g-dev libgoogle-perftools-dev pkg-config m4 libpng-dev
GEM5_BUILD_JOBS=2 bash tools/gem5_cpu/build_local.sh
```

安裝腳本會下載固定版本的官方 gem5 原始碼、編譯 `tools/gem5/build/X86/gem5.opt`，並放入編譯 CPU 工作負載需要的 `tools/gem5/include/gem5/` 與 `tools/gem5/util/m5/src/abi/x86/m5op.S`。首次編譯可能花較久；記憶體足夠時可提高 `GEM5_BUILD_JOBS`。後續執行既有模型不用每次重編 gem5。

在 WSL 檢查安裝：

```bash
tools/gem5/build/X86/gem5.opt --build-info
```

若只想檢查安裝與 CPU 設定，可執行：

```bash
bash tools/gem5_cpu/build_smoke.sh
tools/gem5/build/X86/gem5.opt --outdir=tools/gem5_cpu/m5out-smoke \
  tools/gem5_cpu/run_cpu.py --binary tools/gem5_cpu/bin/smoke --cpu o3
```

Smoke 測試包含程式啟動，**不能**當成模型 forward 的 CPU 成績。

## 跑目前的 Transformer

本節原有的 535,496 cycles 等參考數字屬於 legacy 歷史配置，不可當作新桌機
參考配置的結果；新結果請讀取含平台／時脈模式後綴目錄的 metadata。

在專案根目錄的 Windows PowerShell：

```powershell
.\tools\gem5_cpu\run_transformer.ps1 fp32
.\tools\gem5_cpu\run_transformer.ps1 bf16
```

或在 WSL／Ubuntu 終端機：

```bash
bash tools/gem5_cpu/run_transformer.sh fp32
bash tools/gem5_cpu/run_transformer.sh bf16
```

腳本會把 `tools/gem5_cpu/cpu_transformer.cpp` 編譯成靜態連結的 Linux x86-64 執行檔，載入 `model/full_transformer_2l_4h_32d/` 或 `model/full_transformer_2l_4h_32d_bf16/`，執行一次 forward，並比對預期輸出。若模型資料缺失或重新修改過產生器，可先在專案根目錄執行 `python3 new_code/examples/transformer/generate_full.py`；BF16 使用 `--bf16`。產生器目前固定為 2 層、4 heads、width 32、FFN 64、4 tokens 的示範模型。

桌機預設結果會寫入 `tools/gem5_cpu/m5out-transformer-fp32-desktop-haswell-base/`
或 `tools/gem5_cpu/m5out-transformer-bf16-desktop-haswell-base/`；matched 使用相應
後綴，legacy 保留原 `m5out-transformer-fp32/`／`m5out-transformer-bf16/`：

| 檔案 | 看什麼 |
|---|---|
| `run_metadata.json` | `roi_cycles`、`roi_time_us`、`clock_period_ps`、CPU／記憶體配置、程式退出碼 |
| `stats.txt` | 該量測區間的指令、IPC、cache 等 gem5 統計 |
| `config.ini` | gem5 實際配置 |

`m5_work_begin(0, 0)` 到 `m5_work_end(0, 0)` 是量測區間（ROI）。現有程式在 ROI **之前載入**模型，在 ROI **之後檢查**輸出，所以 `roi_cycles` 對應一次 forward。程式必須正常退出、驗證通過，並有完整的 ROI 標記，結果才可使用。FP32 的已知參考結果是 CPU **535,496 cycles**、融合加速器 **57,446 cycles**；BF16 CPU **2,547,806 cycles** 包含軟體 BF16 轉換，不能稱為原生 BF16 CPU 指令效能。

## 用同一套運算圖格式跑另一組模型資料

`run_transformer.sh` 的 `fp32`／`bf16` 只選擇目前兩個固定目錄。若新的模型能表示成 `new_code/examples/transformer/cpu_model.h` 已支援的運算，請建立新的模型目錄，例如 `model/my_transformer/`，並準備：

| 檔案 | 格式與用途 |
|---|---|
| `tensors.txt` | 每行 `名稱 元素數`；每個名稱須有同名 `.bin` 輸入張量 |
| `outputs.txt` | 每行 `名稱 元素數`；每個名稱須有 `expected_名稱.bin` 參考結果 |
| `graph.txt` | 每行一個 `運算 輸入A 輸入B 輸出 整數參數...`，按執行順序排列 |
| `*.bin`、`expected_*.bin` | CPU 讀取的 little-endian FP32 陣列；位元組數應為元素數的 4 倍 |

範例格式可對照 `model/full_transformer_2l_4h_32d/`。例如：

```text
# tensors.txt
x 32
w 1024

# outputs.txt
y 32

# graph.txt（實際檔案不要放這些註解行）
LINEAR x w y 0 0 32 32
```

這代表長度 32 的輸入與 32×32 權重做線性運算；目錄還要有 `x.bin`、`w.bin`、`expected_y.bin`。`graph.txt` 目前支援 `COPY`、`LINEAR`、`LINEAR_BF16`、`QK`、`SV`、`RMS_NORM`、`ROPE`、`SOFTMAX`、`SILU`、`ADD`、`MUL`。各運算的整數參數與索引方式以 `cpu_model.h` 和既有 `graph.txt` 為準。`LINEAR_BF16` 是 CPU 軟體轉換後做 FP32 累加；輸入 manifest 仍是 FP32 `.bin`。

在 WSL／Ubuntu 的專案根目錄執行自訂目錄：

```bash
bash tools/gem5_cpu/build_transformer.sh
mkdir -p tools/gem5_cpu/m5out-my-transformer
tools/gem5/build/X86/gem5.opt --outdir=tools/gem5_cpu/m5out-my-transformer \
  tools/gem5_cpu/run_cpu.py \
  --binary tools/gem5_cpu/bin/transformer_cpu --cpu o3 --roi -- \
  "$PWD/model/my_transformer"
```

查看 `tools/gem5_cpu/m5out-my-transformer/run_metadata.json` 的 `roi_cycles` 與 `roi_time_us`。請為每組模型使用獨立的 `--outdir`，避免覆寫結果。若只更換權重／輸入，仍須更新參考結果；若更改網路層數、寬度或算子順序，也須重建 `graph.txt`。**只修改 `model.json` 不會讓 CPU runner 自動換模型。** 目前的 `generate_full.py` 尺寸與路徑寫在程式內，不能直接用 CLI 載入任意模型。

## 跑不同架構或外部模型

其他 MLP、CNN 目錄或外部 PyTorch 模型**不能只把路徑傳給** `run_transformer.sh`；它們目前沒有上述 `CpuModel` manifest／運算圖契約。可選兩條路：

1. **沿用圖格式**：把模型轉成上述檔案；新算子要在 `cpu_model.h` 的 `CpuModel::run()` 加入相同數學定義，並更新模型產生器與獨立參考輸出。若要和加速器比較，還須產生對應的加速器指令並確認兩邊執行相同工作。
2. **另寫 CPU 工作負載**：在 WSL 以 C/C++ 實作該模型的 forward，編譯成靜態連結的 Linux x86-64 執行檔，用同一個 `run_cpu.py` 跑。這條路不受現有 Transformer 圖格式限制。

自訂工作負載的 `main` 應採這個順序（下列為需自行補上載入、運算、驗證函式的範本）：

```cpp
#include <gem5/m5ops.h>

int main(int argc, char** argv) {
    auto model = load_model(argc, argv);  // 自行實作；不計入 forward ROI
    m5_work_begin(0, 0);
    auto output = forward(model);         // 只量這段；避免在此印字或讀檔
    m5_work_end(0, 0);
    return verify(output) ? 0 : 1;       // 自行實作；不計入 ROI
}
```

假設原始碼存成 `tools/gem5_cpu/my_cpu_runner.cpp`，編譯與執行方式為：

```bash
mkdir -p tools/gem5_cpu/bin
g++ -std=c++17 -O3 -static -march=x86-64 \
  -Itools/gem5/include tools/gem5_cpu/my_cpu_runner.cpp \
  tools/gem5/util/m5/src/abi/x86/m5op.S \
  -o tools/gem5_cpu/bin/my_cpu_runner
tools/gem5/build/X86/gem5.opt --outdir=tools/gem5_cpu/m5out-my-cpu-model \
  tools/gem5_cpu/run_cpu.py \
  --binary tools/gem5_cpu/bin/my_cpu_runner --cpu o3 --roi -- \
  "$PWD/model/my_model"
```

`--` 後面是傳給客體程式的參數；上例傳入模型目錄。`run_cpu.py` 目前只接受一次成對的 `m5_work_begin/end`。如果客體是 Windows `.exe`、直接執行 `.py`，或需要動態連結的 PyTorch 環境，這個 SE runner 無法照上述命令直接跑；請先製作符合條件的 Linux 工作負載，或另行設計 gem5 執行環境。模型大到超過目前 512 MiB 模擬記憶體時，也要修改 `run_cpu.py` 的記憶體配置。

## 比較結果與交給 AI 的工作規則

- 報告 `run_metadata.json` 的 `roi_cycles`、`roi_time_us`，並註明 CPU 類型、實際核心／執行緒數、時脈與記憶體設定。steady 的每次 forward 使用 `cycles_per_iteration`／`time_per_iteration_us`；不要把主機上的執行秒數寫成 CPU 模擬時間。
- CPU 與加速器需使用相同模型、輸入、輸出、精度、batch 和 forward 範圍，先檢查輸出。跨時脈比較使用各自的推論時間；同時脈也不能忽略不同快取、頻寬與記憶體控制器假設。
- 改 `kClockPeriodPs` 時，legacy／matched CPU 會讀新值，base CPU 仍為 3.2 GHz；加速器必須重新編譯。四核 MLP 目前固定為 1 ns，入口會拒絕不支援的改頻。
- 原始硬體延遲已補回目前完整 Transformer 加速器：RMSNorm 至少 951 cycles，短 Softmax 至少 313 cycles。請勿再使用舊的 29–30 µs 優化圖；最新數據見 [`model/optimization_history/README.md`](model/optimization_history/README.md)。

請 AI 協助新模型時，先閱讀本檔、`tools/gem5_cpu/run_cpu.py`、`tools/gem5_cpu/cpu_transformer.cpp`、`new_code/examples/transformer/cpu_model.h` 和目標模型的資料格式。先判斷新模型可否沿用現有運算圖；若不能，實作新的 Linux x86-64 CPU forward 與獨立驗證。保持 ROI 只包住欲比較的計算，確認兩邊時脈和輸出正確，再報週期與比較限制。
## Legacy MLP steady-forward CPU profile (2026-10-17)

For MLP models, `run.py` now defaults to `--cpu-profile steady`. This is a
**forward-only** workload using the selected batch size, not backpropagation or a training step.
It loads weights once, preallocates intermediate vectors, warms up with two
forwards, then measures three forwards in one gem5 ROI. The reported CPU
cycles/time are **per forward** (ROI total divided by three). The illustrative
CPU model adds a 2 MiB L2 cache to the 32 KiB L1 caches; memory remains
SimpleMemory at 50 ns and 25.6 GiB/s. These parameters are not calibrated to
a specific manufactured CPU.

```bash
python3 run.py --model mlp_512_512_128_20 --batch-size 32 --backend both --cpu-profile steady --cpu-platform legacy
python3 run.py --model mlp_512_512_128_20 --batch-size 32 --backend cpu --cpu-profile cold --cpu-platform legacy
```

`cold` runs one forward without warmup or L2 but still preallocates
intermediates. The prior original guest result stays in its unsuffixed
`m5out-mlp-<model>-<cpu>/` directory. New profile results are saved separately
as `m5out-mlp-<model>-<cpu>-steady-l2-2MiB/` or `-cold-l2-none/`. The CPU profile includes no
backward pass, optimizer, or parameter updates; do not compare its time to a
full training step. The SystemC accelerator also remains a forward-only model
with uncalibrated memory timing.

## Bounded one-core MLP comparison

The interactive launcher uses a capacity-bounded SystemC profile for one-core
MLP. It repeats the same batch-1 forward pass twice as warmup and measures
the following three passes, matching the gem5 CPU iteration counts. The
accelerator has a 16 KiB FP32 weight bank, 4 KiB input scratch and 4 KiB output
scratch. A matrix is read in contiguous row tiles no larger than the bank,
with modeled transfer, bank fill and eight-lane MAC cycles on every tile.
The largest bundled MLP (`1024 -> 512 -> 256 -> 128 -> 20`) needs 169 weight
requests per forward. Its external memory uses the same *per-request* 50 ns
base delay and 25.6 GiB/s bandwidth setting as gem5 SimpleMemory at 1 GHz.
This is a declared assumption, not a calibrated memory controller or an
equivalent cache hierarchy.

```bash
python3 run.py --model mlp_1024_512_256_128_20 --batch-size 32 --backend both --cores 1 --cpu-l2 2MiB --cpu-platform legacy
python3 run.py --model mlp_1024_512_256_128_20 --batch-size 32 --backend both --cores 1 --cpu-l2 4MiB --cpu-platform legacy
```

The CPU result is under
`tools/gem5_cpu/m5out-mlp-<model>-o3-steady-l2-<size>/run_metadata.json`;
the accelerator result is `.runs/<model>/bounded_1core/comparison.json`. These
paths preserve historical `model/<model>/comparison.json`. Report both CPU L2
sizes alongside any ratio: the 2.77 MB largest model exceeds 2 MiB L2 but
fits 4 MiB L2. The gem5 O3 CPU is an educational model without named-chip
calibration. Four-core MLP now enforces the same Array bank/scratch capacities,
and shares a 25.6 GB/s read/write bandwidth budget across cores; it still
does not use this legacy external-memory/steady profile. Transformer runs
also do not use this profile.
