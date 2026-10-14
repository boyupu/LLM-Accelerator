# 加速器優化歷程（補回硬體延遲）

本圖依四次**已通過輸出檢查**的完整 Transformer 模擬結果製作。四個模式使用相同的 1 GHz 時脈（1 cycle = 1 ns），並已補回原始 Vector 完整指令延遲。

| 修改階段 | 模擬週期 | 時間 (µs) | 較前一步縮短 | 累計加速 | Array 讀取量 |
|---|---:|---:|---:|---:|---:|
| 8-lane FP32 基準 | 58,659 | 58.659 | — | 1.000× | 349,184 B |
| 常駐權重 LOAD/REUSE | 57,822 | 57.822 | 1.43% | 1.014× | 91,136 B |
| SiLU / MUL 算子融合 | 57,446 | 57.446 | 0.65% | 1.021× | 91,136 B |
| 混合 BF16 投影 | 57,318 | 57.318 | 0.22% | 1.023× | 50,176 B |

基準版到 BF16 版共縮短 1,341 cycles（2.29%）。圖的縱軸從 56.8 µs 起，便於看出較小的差異；請以表中絕對週期解讀效果。

Array 讀取量包含動態 Attention K/V 資料，不全是模型權重。

RMS 與 Softmax 的管線仍保留，但完成時間至少為學長原程式的完整指令延遲：此模型中 RMSNorm 951 cycles、短 Softmax 313 cycles。因此，先前把 RMS／Softmax 管線各算成一次大幅加速的六階段歷程已不適用。SiLU/MUL 融合採舊版兩條指令延遲之和作為下界。

各階段來源：

- 8-lane FP32 基準：`model/full_transformer_2l_4h_32d/baseline_comparison.json`
- 常駐權重 LOAD/REUSE：`model/full_transformer_2l_4h_32d/resident_comparison.json`
- SiLU / MUL 算子融合：`model/full_transformer_2l_4h_32d/fused_comparison.json`
- 混合 BF16 投影：`model/full_transformer_2l_4h_32d_bf16/bf16_comparison.json`

`history.txt` 保留舊模擬紀錄，其中 29–30 µs 和由此得到的 CPU 加速比不適用於目前的延遲模型。CPU 與加速器的記憶體系統不同，這些時間也不是晶片實測。

重新產生圖表：`py new_code/examples/transformer/plot_optimization_history.py`。
