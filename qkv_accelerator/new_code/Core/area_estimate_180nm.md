# 180 nm / 100 MHz 架構面積預算

日期：2026-10-07。這是附帶假設的工程預算，不是合成、佈局結果或統計信賴區間。
不曾讀取學校伺服器 PDK，也沒有改動 Core、時脈或 buffer 設定。
專案沿用學長的架構供學習；本文件僅估算目前延伸架構的一個硬體化方案。

## 範圍與時脈

- 一個 Core，FP32，8 條 Array MAC lanes，一個 VectorUnit，包含 RMS、Softmax、SiLU/MUL 融合。
- 180 nm 製程、100 MHz（10 ns）作為規劃目標，沒有證明 timing closure。
- Area 包含假設的片上 SRAM、運算器、暫存器、控制與簡化 DMA/Router 互連。
- 不包含外部 DRAM、DDR PHY、pads、PLL、封裝；不把 DataManager 或效能統計計數器當成硬體需求。
- SRAM 以 macro 實作，不以 flip-flop RAM 替代。
- 現有軟體 FIFO 儲存 tensor 指標，不代表硬體要配置 16 份完整 tensor buffer；FIFO 深度與資料寬度仍待硬體介面定義。

## 容量假設

| 儲存 | KiB | 依據 |
|---|---:|---|
| Resident weights | 16 | 現有 4096 個 FP32 元素 |
| Softmax scratch | 8 | 現有 2048 個 FP32 元素 |
| Vector IN / WEIGHT / OUT | 24 | 預算假設：各 8 KiB，涵蓋 2048 維向量 |
| Array IN / OUT | 8 | 預算假設：各 4 KiB，上限各 1024 個 FP32 元素 |
| DMA scratch | 8 | 預算假設：K/V/RMS scratch 合計，不是每塊各 8 KiB |
| 合計 | 64 | 僅前兩項為現有明確固定配置；後 40 KiB 未實作容量限制 |

Array 與 DMA 在 SystemC 中仍可動態擴充，因此 64 KiB 是一個條件式硬體化方案，
不能聲稱覆蓋目前所有可接受的輸入。它可涵蓋目前 tiny Transformer 的資料需求，
但不是完整任意模型支援規格。指令 FIFO、NoC 封包儲存也尚未逐位元定義。
高頻寬讀寫需要 banking、位址安排與必要的埠；分成過多小 bank 可能超過下列 SRAM 預算。
例如現有 resident fill 假設每 cycle 64 個 FP32 元素，不能只用單一 32-bit SRAM 埠實現。

## 運算器與控制預算

採用以下共享方案：Array 8 個 FP32 multiplier + 8 個 FP32 adder；Vector 8 個
multiplier + 8 個 adder，在 RMS、Softmax、融合、RoPE、ADD/MUL 間共用。
Vector 的八個 multiplier 可同時供融合管線兩級各四 lane 使用。
四個 exp lanes 共用於 Softmax 與融合；另預留四個可每 cycle 接收輸入的 sigmoid/division
lanes，以及 scalar normalization。這些資源配置是估算假設，尚未有 RTL 實現。
不能由舊算子的 functional loop 或 PROCESS_CHUNK=128 推導出 128 個物理運算器。

| 項目 | 面積預算 (mm²) | 計算／假設 |
|---|---:|---|
| Array 算術 | 0.60–1.12 | 8 × (mul 0.05–0.08 + add 0.025–0.06) |
| Vector 共用算術 | 0.60–1.12 | 同上；不再把 RMS、Softmax、融合逐一重複加總 |
| 特殊函數單元 | 0.80–2.40 | 四 exp lanes、四 sigmoid lanes、scalar sqrt/inverse 的未校準預留 |
| 暫存器、選擇器、控制、DMA/Router | 0.40–1.00 | 未校準預留，包含管線暫存與簡化介面控制 |
| 邏輯 cell 合計 | 2.40–5.64 | 上述預算相加 |

所有運算器係數都是工程假設，不是從本專案合成取得；尤其 SFU 的精度、
異常值處理、division throughput 與 pipeline 會顯著影響面積。
完整 IEEE-754 或 exp 準確度要求可能超過本區間。
Host std::exp 的結果並未定義 exp 電路，不能把模擬等待八 cycles 當成已存在的 IP。

## SRAM 與 Core 面積

以較密集的 180 nm compiler SRAM 為情境，假設含周邊的面積密度
7.5–15 µm²/bit。歷史大 bank 單埠／雙埠資料提供此量級參考，
不代表目前可取得或能符合所有 banking 要求的 macro。

64 KiB = 524288 bits；SRAM 面積 = 524288 × (7.5–15) / 1e6
= **3.93–7.86 mm²**。

Core 規劃近似式：

`SRAM macro area + logic cell area / logic utilization + macro 通道預留`

邏輯區 utilization 假設 60–70%，macro 通道額外預留 0.4–1.5 mm²。
低側：3.93216 + 2.40/0.70 + 0.4 = 7.76 mm²。
高側：7.86432 + 5.64/0.60 + 1.5 = 18.76 mm²。

因此此 **64 KiB / compiler SRAM 情境的 Core 預算約 8–19 mm²**，
中間規劃值可取 **13 mm²**（正方形約 3.6 mm × 3.6 mm）。
這不是包含 pads 的 die size，macro 配置可能使形狀與面積不同。

只計已確定的 24 KiB，SRAM 依相同密度假設為 1.47–2.95 mm²，
但此數字省略必要的其他 buffer，不能用來宣稱完整 Core 面積。

若改用公開 GF180 `sram512x8m8wm1` 拼接，官方尺寸為 431.86 × 484.88 µm，
每個 512-byte macro 為 0.2094002768 mm²。
64 KiB 需 128 顆，光 SRAM 即 **26.80 mm²**；代入上述邏輯／通道預算後，
Core 約 **31–38 mm²**，另有 bank mux 與其 timing 未校準。
這是不同 SRAM 實作情境，不是對 TSMC 180 nm 的直接預測。

## 與效能數字的關係

現有比較仍假設 1 GHz；本文件沒有改變 benchmark 的時脈。
若所有週期數保持相同，fused 的 29382 cycles 在 100 MHz 換算為 293.82 µs。
但 FP32 multiply + accumulation 的回授路徑可能無法在 10 ns 完成，
新增 pipeline/stall 或 accumulator interleaving 會改變週期數。
因此 293.82 µs 只是等週期換算，不是證明此 Area 能達到該效能。

## 公開來源與後續校準

- [University of Crete，0.18 µm SRAM 面積／效能範例，slides 3、6、7](https://www.csd.uoc.gr/~hy534/06a/s21_mem_tech_sl.pdf)：較密集的大 bank SRAM 情境的量級參考。
- [GF180 官方 SRAM 尺寸](https://gf180mcu-pdk.readthedocs.io/en/latest/IPs/SRAM/gf180mcu_fd_ip_sram/cells/gf180mcu_fd_ip_sram__sram512x8m8wm1/gf180mcu_fd_ip_sram__sram512x8m8wm1.html)：public macro 拼接情境直接計算。
- [OpenROAD：估算與流程階段](https://openroad.readthedocs.io/en/latest/contrib/DesignSpaceExploration.html)：合成面積與佈局結果需分開。

校準時優先取得實際可使用 SRAM macro 的容量、尺寸、埠、cycle time，
再對選定的 FP32 mul/add 與 SFU RTL 做少量合成。來源可以是公開資料或使用者提供的
報告摘要；不需要讀取學校伺服器 PDK。每次更改 lane 數、精度、SRAM 容量或共用策略後
重新計算預算；面積與能達到的排程必須一起評估。
