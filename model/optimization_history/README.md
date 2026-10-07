# 目前架構修改與效能紀錄

沿用學長架構供學習；下列修改是目前專案的延伸。資料來自 history.txt，未重新執行模型。

固定案例：完整 tiny decoder Transformer，2 層、4 heads、寬度 32、FFN 64、4 tokens，隨機未訓練權重。

| 累積修改階段 | 模擬時間 (μs) | 比前一步省下 (μs) | 時間減少 | 單步加速倍率 | 累計倍率 |
|---|---:|---:|---:|---:|---:|
| 8-lane FP32 基準 | 58.659 | — | — | — | 1.000× |
| 常駐權重 LOAD/REUSE | 57.822 | 0.837 | 1.43% | 1.014× | 1.014× |
| 串流 RMS / RMSNorm | 39.322 | 18.500 | 31.99% | 1.470× | 1.492× |
| 串流 Softmax | 29.798 | 9.524 | 24.22% | 1.320× | 1.969× |
| SiLU / MUL 算子融合 | 29.382 | 0.416 | 1.40% | 1.014× | 1.996× |
| 混合 BF16 投影 | 29.254 | 0.128 | 0.44% | 1.004× | 2.005× |

時間減少 = (前一步時間 − 本步時間) / 前一步時間；倍率 = 前一步時間 / 本步時間。各百分比不能直接相加。

## 修改內容、原理與取捨

1. **有限資源 Array MAC**：八條 MAC lanes 跨 clock 處理 output tiles，尾端遮罩；較接近有限運算資源，但單 cycle FP32 MAC／SRAM 埠仍是假設。沒有同一完整模型在此改動之前的紀錄，不能給出單獨加速倍率。

2. **常駐權重 LOAD/REUSE**：16 KiB bank 載入一次後跨 token 重用；增加 SRAM／控制。初期完整案例權重讀取從 349184 降至 91136 bytes（約 73.90%），時間改善 1.43%。

3. **RMS / RMSNorm 管線**：八 lane 平方、加法樹與 normalization；20 次呼叫共 520 cycles。增加運算／管線資源，改變部分 FP32 捨入。RMS_NORM 也新增標準 epsilon 慣例與解碼。

4. **Softmax 管線**：max tree、四 lane exp、sum tree 與 reciprocal scaling；33 次呼叫共 805 cycles，scratch 8 KiB。exp 仍以 host math 模擬，硬體實作與精度未校準。

5. **SiLU/MUL 融合**：新增 VECTOR SILU_MUL 與四 lane 管線；八組融合避開 4096 bytes 中間讀寫。指令從 2040 降至 2000，增加管線暫存與控制。

6. **混合 BF16 投影**：QKV、輸出投影、FFN 使用 BF16 輸入／權重與 FP32 累加；權重檔案、DRAM packet 與 resident bank 是 packed 16-bit。其餘運算含 LM head／Attention 維持 FP32。增加 converter／scratch／格式控制，40 次投影含 192 個轉換 cycles；權重讀取 91136→50176 bytes（44.94% 減少）。

7. **MainCtrl 配套**：LOAD/REUSE 資源依賴、delta-cycle busy 傳遞與解碼擴充，支援上述架構；沒有獨立效能紀錄，不另列加速倍率。

8. **模型與量測工具**：完整 Transformer 圖與獨立參考、fused/BF16 對照模式、history 追加、面積預算與比較報告。這些屬於支援／量測工作，不等於獨立硬體加速。

## 解讀限制

起始 baseline 使用當時的八 lane Core 與舊 RMS/Softmax；並非最原始 Core。後續是累積修改。

最新 FP32 階段累計倍率約 1.996×；含 BF16 的最新階段約 2.005×。BF16 改變數值精度，應另看 precision_comparison.md。

BF16 logits 相對 L2 誤差約 0.535%，最大絕對差約 0.0161，這個案例 greedy token 相同；不能推論真實模型品質不變。

CPU Time 是每次實測、會波動；BF16 CPU reference 含軟體轉換，不拿它當本圖的架構加速基準。

所有時間假設 1 GHz；若排程週期不变，在 100 MHz 時均乘十且倍率不变，但排程與時序尚未驗證。

未實作：通用 tiling／partial sums、多 token GEMM、完整 double buffering、online attention、RTL 與實際 area/timing synthesis。
