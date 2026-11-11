# MainCtrl：指令派送與編譯計畫執行

MainCtrl 保留原本的順序派送與資料相依檢查，並提供兩種指令來源：

| 模式 | 指令來源與階段選擇 |
|---|---|
| 原有指令檔模式 | 建構時讀取一個指令檔；完成後可用 `loadInstructions()`／`startExecution()` 開始下一段 |
| 編譯計畫模式 | `loadExecutionPlan(path, core_id)` 讀取完整 manifest，自行選出本 core 的各階段指令並預先解碼；以 `startNextPlanPhase()` 依序執行 |

## 與自動切分編譯器的分工

Python 編譯器負責依全域成本選擇 `single`、`output2/4` 或 `input2/4`，並產生張量切片、運算指令和跨 core 傳輸排程。

每個 MainCtrl 讀取同一份 `execution_plan.txt`，保留其模型層與策略資訊，並依自己的 `core_id` 取得本地指令。每個 core 都有自己的 phase 游標；該 phase 沒有分配給此 core 時，執行空指令序列並保持閒置，游標仍與其他 core 同步。

模擬器外層只負責模型尺寸檢查、跨 core 的 barrier、NoC／執行單元完成檢查及計時。它不再逐 phase 指定本地指令檔，也不會重新選擇切分策略。

這是 SystemC 模擬器的控制整合；檔案解析與預先解碼不代表已實作可綜合的硬體指令記憶體。

## 呼叫順序

1. 先讓每個 core 完成初始 idle 指令，並等待所有執行單元與 NoC 排空。
2. 對所有 core 呼叫 `loadExecutionPlan(manifest_path, core_id)`。載入時檢查 manifest，並解碼自己的全部本地指令。
3. 在同一個 barrier release，對所有 core 呼叫 `startNextPlanPhase()`；sender 和 receiver 必須一起啟動。
4. 等待所有 core、DMA／Router／NoC 與其他執行單元完成，再釋放下一個 phase。
5. 最後檢查所有 core 的 `planDispatchComplete()`。

`dispatchComplete()` 與 `planDispatchComplete()` 表示指令已派送完成，**不表示所有執行單元或網路傳輸已完成**。外層 barrier 的排空檢查仍然必要，不能只看派送完成就啟動下一個 phase。

## 主要介面

| 介面 | 用途 |
|---|---|
| `loadExecutionPlan(path, core_id)` | 載入計畫及本 core 指令；不得覆蓋執行中的指令流或尚未走完的計畫 |
| `startNextPlanPhase()` | 由 MainCtrl 選擇下一階段；沒有計畫、沒有下一階段或派送尚未完成時拒絕啟動 |
| `nextPlanPhase()` | 下一個 phase 的索引，用於檢查跨 core 游標同步 |
| `planPhaseCount()` | 計畫的總 phase 數 |
| `planDispatchComplete()` | 所有 phase 是否已走完且最後一段指令已派送完畢 |
| `executionPlan()` | 唯讀的模型層策略及 phase metadata |

啟用計畫模式後，`loadInstructions()`／`startExecution()` 會拒絕外部插入另一段指令，避免覆蓋編譯器選定的流程。一般未載入計畫的使用者仍沿用原有介面。

Manifest 的共用解析器位於 `ExecutionPlan.h`，與四核 runner 共用同一套版本、模型鏈、core 編號、階段順序及指令檔檢查。MainCtrl 另會檢查本地 NoC 指令的 sender ID 與自己的 core ID 一致。計畫指令預先解碼一次，因此後續 phase release 不需重新讀取指令檔。

四核 bounded MLP 使用 `MLP_PLAN 2`，header 後的 `MEMORY` 行指定每核 weight/input/output bytes，解析器會檢查是否等於 `array_params.h` 的實際容量。舊版 manifest 仍可由共用解析器辨認，但四核 runner 會要求重新編譯，避免把 unbounded 計畫及舊成本當成新版結果。權重分塊在 ArrayUnit 內完成，MainCtrl 的 phase 派送介面不變。

序列 batch 使用 `MLP_PLAN 3`，MEMORY 後的 `BATCH B L` 指定樣本數與每筆的邏輯層數。manifest 展開成 `B*L` 層，允許在樣本邊界重新從模型輸入維度開始，並要求每筆都有最終 export。每個 MainCtrl 仍載入一次計畫，按原有 phase 游標執行；沒有新增 batch 資料平行或放大 Array scratch。
