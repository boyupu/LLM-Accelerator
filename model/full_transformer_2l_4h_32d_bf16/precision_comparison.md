# Mixed BF16 Projection Experiment

BF16 inputs/weights with FP32 accumulation: QKV, attention output and FFN gate/up/down.
Attention QK/SV, LM head, residual, RMSNorm, Softmax and fused SiLU/MUL remain FP32.
Both architectures use resident weights and SiLU/MUL fusion.

| Mode | Modeled time (us) | Array weight read bytes | Compute cycles | Conversion cycles |
|---|---:|---:|---:|---:|
| fp32 | 29.382 | 91136 | 11660 | 0 |
| bf16 | 29.254 | 50176 | 11660 | 192 |

Array weight payload reduction: 44.94%.
Modeled latency reduction: 0.44%.
BF16 implementation max absolute error against independent BF16 reference: 4.17232513e-07.
Logits max absolute deviation from FP32: 0.0160958767.
Logits RMSE: 0.00513144508; relative L2 error: 0.535435%.
Logits cosine similarity: 0.999985819.
Probability max absolute deviation: 0.0011152178; KL(FP32 || BF16): 1.89402204e-05.
Greedy token: FP32=26, BF16=26; agreement=True.
Max tensor deviation: 0.02708745 (l1_gated).

Implementation correctness and quantization deviation are separate measurements; token agreement is not a quality guarantee.
Reference graph operations are independent of Core; mixed reference and original FP32 references are kept separately.
Weights are real little-endian 16-bit files, packets and resident storage. The 16 KiB bank fits 8192 BF16 or 4096 FP32 elements.
Activation DRAM/DMA remains FP32; Core converts eight inputs/cycle into BF16 scratch before each projection.
Conversion cycles are included; no extra MAC lanes or assumed 2x arithmetic throughput.
Array compute-cycle counters exclude conversion cycles; total modeled time includes them.
CPU mixed-reference timing includes software conversions and is not a native BF16 CPU benchmark.
Timing assumes 1 GHz, not the 100 MHz planning target; no silicon area or timing validation.
Random untrained weights, one tiny prompt. No trained-model accuracy or perplexity claim.
