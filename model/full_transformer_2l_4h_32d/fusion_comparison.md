# SiLU / MUL Fusion Comparison

Both modes use resident weights and the same MAC, RMSNorm and Softmax engines.

| Mode | Modeled time (us) | Fused calls | Fused cycles | Checked tensors |
|---|---:|---:|---:|---:|
| resident | 57.822 | 0 | 0 | 148 |
| fused | 57.446 | 8 | 296 | 146 |

Modeled latency reduction: 0.65%.
Intermediate DRAM payload avoided: 4096 bytes (read + write).
This payload is derived from fused element counters; it is not an aggregate DRAM bus counter.
Logits are bit-identical; both modes pass the independent unfused float32 graph reference.
Fused mode checks all remaining tensors and confirms the two SiLU intermediate tensors stay unwritten.
The CPU graph stays unfused for comparison; CPU timing is an unoptimized host measurement.
Accelerator timing assumes 1 GHz and pipelined exp/sigmoid resources; no silicon timing/area calibration.
