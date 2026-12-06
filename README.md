# LLM Accelerator

以 C++17 與 SystemC 模擬神經網路加速器的教學與實驗專案。從模型產生加速器指令，觀察運算單元、記憶體與核心間資料搬移的時間，再將模擬輸出與參考結果比對。

## 快速開始

在 Ubuntu 或 Windows 的 WSL Ubuntu 安裝依賴，接著從儲存庫根目錄執行。

```bash
sudo apt update
sudo apt install build-essential cmake libsystemc-dev python3

python3 run.py --list
python3 run.py --workload mlp --model mlp_16_32_8 --backend accelerator --cores 1
python3 run.py --workload mlp --model mlp_16_32_8 --backend accelerator --cores 4 --alpa best
```

在 Windows PowerShell 可用 `./run.ps1` 將相同參數轉交給 WSL。執行入口會建置所需的 runner。gem5 是選用的 CPU 比較環境，設定方式見 [CPU.md](CPU.md)。

## 可執行的實驗

| 實驗 | 內容 |
| --- | --- |
| FP32 MLP | 提供 11 個合成模型。四核模式可按層指定輸入或輸出切分，也可用解析成本或 SystemC profiling 選擇策略。預設 batch 為 32，樣本依序使用同一組核心。[模型清單](model/README.md) · [四核 MLP](new_code/examples/mlp_4core_noc/README.md) |
| Transformer | 提供小型 decoder-only 模型的 prefill 與 decode。QKV 模式將指定 block 的投影依 attention head 分配給 1、2 或 4 個核心。[執行方式](RUN.md) · [QKV 指南](QKV_GUIDE.md) |
| CNN 與 attention | 提供 Conv2D、單查詢 attention 和權重重用等獨立範例，透過各自的產生器準備模型資料。[CNN 產生器](new_code/examples/cnn/generate.py) · [Attention 產生器](new_code/examples/attention/generate.py) |
| CPU 比較 | 可用 gem5 作為 MLP 的 CPU 參考，並記錄所選 CPU 核心數、時脈和平台設定。[gem5 runner](tools/gem5_cpu/README.md) |

以下範例比較同一個 Transformer preset 在 1、2、4 個核心上執行指定 block QKV 投影的差異。其餘運算依序執行，報表會記錄完整模型時間、分段時間與數值誤差。

```bash
python3 run.py --workload transformer --model transformer_qkv_4l_4h_256d --backend accelerator --compare-cores
```

## 程式結構

| 路徑 | 用途 |
| --- | --- |
| [`run.py`](run.py) | 選擇模型、執行後端及核心數，準備資料並啟動 runner。 |
| [`new_code/Core/`](new_code/Core/) | MainCtrl 解碼及派送指令，ArrayUnit 執行矩陣運算，VectorUnit 執行向量運算，DMA 負責資料搬移。 |
| [`new_code/NoC_sim/`](new_code/NoC_sim/) | 核心間封包傳輸及路由時序模型。 |
| [`new_code/DRAM_sim/`](new_code/DRAM_sim/) | DRAM 存取及共享頻寬模型。 |
| [`new_code/examples/`](new_code/examples/) | 模型資料產生器、四核 MLP 規劃器與 SystemC runner。 |
| [`new_code/test/`](new_code/test/) | 核心模組、資料搬移與網路時序測試。 |

## 如何解讀結果

- 每次比較請記錄模型、batch size、核心數、切分策略及時脈設定。四核 MLP 的 `modeled_ns` 是整批的 SystemC 模擬時間。
- 模擬時間取決於運算與記憶體時序假設。CPU 與加速器的時間比可用來比較實驗設定，實際晶片效能仍需另外量測。
- 四核 MLP 與 QKV 的執行報表輸出至 `.runs/`。各模式的詳細指令及報表位置見 [RUN.md](RUN.md)。

## 致謝

本專案源自學長於 CBI 專案中開發的加速器模擬器架構與基礎程式，原始架構的設計貢獻歸於原作者。後續工作在此基礎上加入 MLP、Transformer、指令產生、切分規劃與 CPU 比較，作為學習、實驗和功能驗證之用。
