# Complete Transformer Comparison

Two decoder blocks, 4 heads, width 32, SwiGLU hidden 64, vocabulary 32, prompt [3,7,2,11].

| Architecture | CPU Graph Time (us) | Modeled Time (us) | Weight Read Bytes | Resident Computes |
|---|---:|---:|---:|---:|
| baseline | 47.314 | 58.659 | 349184 | 0 |
| resident | 42.454 | 57.822 | 91136 | 44 |

Weight traffic reduction: 73.9%.
Modeled latency reduction: 1.4%.
Greedy next token ID: 26; checked tensors: 148.

CPU and simulator agree with an independent float32 reference; baseline/resident logits are bit-identical.
CPU is an unoptimized C++ graph executor, not framework/BLAS inference. It excludes file I/O.
Array uses 8 MAC lanes; compute cycles=11660, MACs=87296.
RMS pipeline uses 8 lanes; calls=20, cycles=19020.
Softmax uses 4 exponential lanes; calls=33, cycles=10329.
Modeled time assumes 1 GHz; finite-lane compute and memory models are not hardware-calibrated.
Random weights have no trained language capability. Greedy selection is host postprocessing.
