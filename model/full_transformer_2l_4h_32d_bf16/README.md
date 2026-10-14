# Mixed BF16 Tiny Transformer

This experiment extends the senior student's accelerator architecture for learning.
The original FP32 model remains in the sibling full_transformer_2l_4h_32d directory.

QKV, attention output, FFN gate/up/down use BF16 operands with FP32 accumulation.
Attention QK/SV, LM head, RMSNorm, Softmax, residual, RoPE and SiLU/MUL stay FP32.
Both compared modes use resident weights and SiLU/MUL fusion.

From the repository root in WSL:

```bash
cmake --build new_code/build --target test_array run_full_transformer -j2
python3 new_code/examples/transformer/compare_precision.py
```

Individual BF16 execution after generation:

```bash
python3 new_code/examples/transformer/generate_full.py --bf16
./new_code/build/bin/run_full_transformer bf16
```

The runner uses fused.txt in this directory. graph.txt and expected_*.bin implement
the independent mixed-precision reference, and original FP32 constants are retained
for the CPU reference. Actual Array weight loads use *.bf16.bin (two bytes/element).
Activation transport stays FP32 and conversion is explicitly timed in Core.
The 16 KiB resident bank holds up to 8192 BF16 elements; MAC lane count stays eight.

precision_comparison.md / JSON separate implementation errors against BF16 references
from deviations from FP32 (tensor errors, logits RMSE/relative L2/cosine similarity,
probability error/KL and greedy-token agreement). Independent implementation checks
pass at 1e-5 tolerance; quantization quality has no universal tolerance or guarantee.

CPU mixed-reference timing includes software conversion, not native BF16 CPU execution.
Modeled time remains at 1 GHz, distinct from the 100 MHz area-planning target.
No physical multiplier, SRAM port, area, power or timing validation has been performed.
Random untrained weights and one prompt cannot establish real-model accuracy.
