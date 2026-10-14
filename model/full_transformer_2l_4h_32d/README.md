# Complete Tiny Decoder-Only Transformer

This example executes an entire causal Transformer forward pass from token
embedding to vocabulary logits, rather than an isolated Attention or FC segment.
It runs through Core's real instruction/data paths on the BOYU branch.

## Architecture

| Setting | Value |
|---|---|
| Decoder blocks | 2 |
| Model width | 32 |
| Attention heads / head dimension | 4 / 8 |
| SwiGLU hidden width | 64 |
| Vocabulary size | 32 |
| Input token IDs | [3, 7, 2, 11] |
| Numeric format | float32 |
| RMSNorm epsilon | 1e-5, inside sqrt |
| Positional encoding | adjacent-pair RoPE |
| Parameters | fixed random weights, seed 42; not trained |

```text
Token IDs -> embedding lookup via DRAM/DMA
  -> [RMSNorm
      -> fused QKV projection -> split into 4 heads
      -> RoPE for Q/K at each token position
      -> causal QK -> Softmax -> weighted V
      -> concatenate heads -> Wo -> residual addition
      -> RMSNorm -> SwiGLU FFN -> residual addition] x 2
  -> final RMSNorm -> LM head -> logits for every input position
  -> last-position Softmax -> host greedy next-token selection
```

This is full prompt/prefill evaluation. Query at position t uses only the
first t+1 K/V rows, which implements causal masking without materializing
masked future scores. Each head's K/V tensors are token-major. No padding is
present in this four-token prompt. Dropout is disabled for inference.

## Run

From repository root in the WSL terminal:

```bash
python3 new_code/examples/transformer/generate_full.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_full_transformer -j2
./new_code/build/bin/run_full_transformer resident
```

To regenerate, run both architectures and save the comparison:

```bash
python3 new_code/examples/transformer/compare_full.py
```

Individual baseline run:

```bash
./new_code/build/bin/run_full_transformer baseline
```

To compare resident weights with and without Core SiLU/MUL fusion:

```bash
python3 new_code/examples/transformer/compare_fusion.py
```

The generator also emits `fused.txt`; `run_full_transformer fused` executes it.
Both modes use the same resident weights. Eight `VECTOR SILU_MUL 64` instructions
replace eight SiLU/MUL pairs, reducing instructions from 2040 to 2000. The SiLU
intermediates bypass DRAM and stay in Core pipeline registers. Fused mode checks
146 remaining tensors against the original unfused reference and confirms that
the two eliminated SiLU tensors remain unwritten. See `fusion_comparison.md` for
current results. The avoided read/write payload is 4096 bytes; this is separate
from Array weight traffic. Each full run appends its metrics to history.txt.

Mixed BF16 projections can be compared with the fused FP32 architecture using
`python3 new_code/examples/transformer/compare_precision.py`. The BF16 data and
precision comparison are saved separately under `model/full_transformer_2l_4h_32d_bf16`.
This experiment keeps FP32 accumulation, attention and Vector arithmetic, and
reports numerical deviations independently from implementation correctness.

## Actual Core Integration

QKV, Wo, gate, up, down and LM-head projections use ARRAY LOAD followed by
ARRAY IS REUSE for each token. There are 11 resident loads and 44 resident
computations in the whole model. The largest bank allocation is a 32x96 fused
QKV matrix, 3072 elements (12 KiB), within the new 16 KiB capacity.

Attention QK/SV uses explicit per-head cache reads with causal prefix lengths.
The baseline uses identical fused QKV mathematics but fetches each projection's
weights for every token; it isolates resident-weight architecture behavior,
not fusion itself. Intermediate tensors intentionally spill to backing DRAM.
Head splitting, concatenation and embedding lookup use DMA's internal scratch
buffer and DRAM offsets; their tensor data are not computed on the host at runtime.

RMS_NORM is a new Vector instruction represented as the existing RMS mode
with a numerical-convention flag. It computes x*gamma/sqrt(mean(x*x)+eps).
Old RMS commands retain the legacy sqrt(mean(x*x))+eps convention. Vector enums
remain compatible with existing tests. VectorUnit executes both with a
streaming 8-lane square/reduction/scale pipeline, while retaining the original
951-cycle complete instruction latency as a lower bound on completion.
Pairwise reduction/shared reciprocal can change float32 rounding.

## Verification and Results

148 complete output/intermediate tensors are compared to an independent
Python reference with float32 rounding (absolute tolerance 1e-5). CPU execution
implements the equations independently in C++, without calling ArrayOp/VectorOp.
The current fused FP32 and BF16 runs passed their respective reference checks. Current checks
also cover standard RMSNorm zero/nonzero inputs and a causal perturbation:
modifying only the last prompt token leaves all earlier logits unchanged.

The current fused FP32 run takes **57,446 cycles (57.446 us at 1 GHz)**,
with 75 Array weight reads and 91,136 bytes. The mixed BF16 run takes
**57,318 cycles**. Both pass independent output checks and predict token 26.
The 20 width-32 RMS instructions take 19,020 cycles; the 33 short Softmax
instructions take 10,329 cycles. The eight fused SiLU/MUL instructions take
296 cycles. Original complete instruction latencies are restored as lower bounds;
the internal pipelined calculations are not charged a second time.

The regenerated baseline/resident/fusion/precision reports and
`model/optimization_history` chart use the restored latencies. At 1 GHz,
baseline takes 58,659 cycles, resident weights take 57,822, fused FP32 takes
57,446, and mixed BF16 takes 57,318. The older 29-30 us entries in
`history.txt` remain historical; they must not be used for current speedups.
Array-port read bytes include dynamic Attention K/V data as well as model
parameters. They are not the entire model's DRAM traffic (which also includes
embeddings, intermediate reads and writes).

CPU timing is an unoptimized single-thread C++ graph executor, including
graph dispatch/bookkeeping, with resident tensors and preallocated outputs.
It uses 3 warmup passes and 7 batches of 20 passes, reporting the median batch
average. No file I/O is timed. This is not an optimized PyTorch/BLAS benchmark.

Accelerator time is modeled at 1 GHz and includes tensor reads, intermediate
writes, transfers, bank loading and final writes, plus completion drain. Array
compute now uses 8 MAC lanes with one reduction step per output tile per cycle.
The model performed 87296 MACs in 11660 compute cycles, including output scaling
and pipeline overhead. RMS keeps the original 951-cycle minimum while its active
work follows the finite pipeline schedule. Softmax uses an 8-lane max
tree, four pipelined exponent lanes, a sum tree, and 8-lane normalization. The
exponent scratch buffer costs 8 KiB; extra SFUs, trees and registers cost area
and power, and multi-lane buffer bandwidth is assumed. Exact host std::exp is
delayed by an assumed 8-cycle latency, not replaced by a hardware approximation.
Tree reduction/shared reciprocal slightly changes rounding. The original
Softmax timing is `69*ceil(dim/128)+244`: four elements take 313 cycles,
and 2048 take 1348 cycles. Detailed schedules are in Core/VectorUnit/README.md.
These results are not validated hardware speedups. Full-model performance is
also limited by vector operations and intermediate transfers.

## Files

- model.json: architecture and tensor/operation counts.
- embedding.bin, gamma.bin, rope*.bin, l*_w*.bin, lm_head.bin: model tensors.
- graph.txt: typed forward graph used by the CPU executor.
- tensors.txt / outputs.txt: tensor manifests.
- instructions.txt: resident-bank accelerator program (2040 instructions).
- baseline.txt: compatible fetch-and-compute program for the same graph.
- expected_*.bin: independent intermediate/reference results.
- state_*.bin: generated per-run outputs, reset to NaN before simulation.
- baseline_logits.bin / resident_logits.bin: complete [4,32] logits snapshots.
- *_comparison.txt/JSON and comparison.md/JSON: timings and verification.
- [history.txt](../../history.txt): append-only run history at the repository
  root, one row per baseline/resident execution, independent of working directory.
  Records Taipei time (UTC+8), mode, MAC lanes, CPU graph and modeled time in
  microseconds, compute cycles, weight reads/bytes, reuse count, maximum error
 and PASS/FAIL. Runtime errors after opening the model directory are recorded
  as ERROR with unavailable metrics marked NA. Existing entries are preserved;
  generation and summary-only commands do not clear or append the history.
  New runs also prepend a compact RMS/Softmax architecture/counter comment without
  changing the old tabular columns or removing historical records.

The graph contains 389 operations. Generator dimensions are deliberately
fixed for this first complete example; editing JSON alone does not reconfigure
the model. To extend dimensions, update and regenerate the graph while respecting
resident-bank capacity and Vector limits, or implement tiled compilation.

## Scope

This is a complete small decoder-only model forward pass and one greedy token
selection, not a pretrained language model or encoder-decoder Transformer.
Random weights cannot produce meaningful language. No training, tokenizer,
sampling policy, iterative generation loop, or incremental decode/cache-reuse
API is included. It can serve as a correctness and architecture test before
adding larger dimensions, depth, batching or generation support.
