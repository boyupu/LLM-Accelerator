# Single-Head Transformer Decode Block

This baseline executes one pre-norm decoder block step with model width 32,
SwiGLU hidden width 64 and 16 valid cached positions. Weights and history are
synthetic, seed 42. It is a functional architecture experiment, not a trained
LLM or hardware implementation.

```text
x -> RMS1 -> Q/K/V projections
             Q/K -> adjacent-pair RoPE at position 15
             K/V -> update last slot of the cache
             QK -> Softmax -> SV -> Wo
  -> residual addition with x
  -> RMS2 -> gate/up projections -> SiLU(gate) * up -> down projection
  -> residual addition -> output
```

## Run

From the repository root in WSL:

```bash
python3 new_code/examples/transformer/generate.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_transformer_block -j2
./new_code/build/bin/run_transformer_block
```

The runner restores initial cache contents and replaces intermediate outputs
with NaN sentinels before each simulation, so stale outputs cannot pass checks.
All 18 intermediate stages and both updated caches are compared to independent
Python float32 reference calculations, with absolute tolerance 1e-5.
The CPU path computes the same equations independently in C++.

## Results

Observed CPU time: 3.382 us; modeled accelerator time at 1 GHz: 3.409 us.
All stages passed; maximum simulator error was 1.19209e-7.
CPU time is a median of seven batches of 1000 runs after 20 warmup runs,
with resident tensors and preallocated intermediate buffers, excluding file I/O.
It includes stage lookup/bookkeeping and restoration of synthetic CPU history;
it is not an optimized framework/BLAS baseline. Timings vary between runs.

| Sampled Unit Activity | Busy Cycles |
|---|---:|
| Array | 284 |
| Vector | 2308 |
| DMA (any active channel) | 637 |
| DRAM (any pending request) | 694 |

Busy counters can overlap and are not additive. `stage_times.csv` reports
per-operation cycle samples from unit busy assertion to output publication.
Array durations include its weight read wait; Vector durations cover its
operation latency. Neither is a complete end-to-end layer latency including
all input/output transfers. Both RMS operations took 951 cycles each;
Softmax took 313 cycles. These observations reflect configured models.

There are 108 instructions, 48640 declared DRAM-read bytes (including Array
weight requests), and 2944 declared DRAM-write bytes. Intermediates deliberately
spill to DRAM to provide an inspectable baseline before data-flow optimization.

## Files

- model.json: configuration, numerical conventions and traffic counts.
- instructions.txt: existing Array/Vector/DMA/DRAM commands for the block.
- stages.txt and operations.txt: reference shapes and execution-stage mapping.
- weight, gamma, input and rope .bin files: raw float32 inputs.
- k_initial.bin and v_initial.bin: synthetic history; first 15 K rows are
  treated as already position-encoded, and the last row is replaced by this step.
- expected_*.bin: reference stages and updated caches.
- state_*.bin, kcache.bin and vcache.bin: per-run simulated output files.
- comparison.txt/JSON and stage_times.csv: verification and profiling results.

## Scope and Next Architecture Work

RMS follows the existing simulator definition:
`x * gamma / (sqrt(mean(x*x)) + 1e-5)`. This differs from the common RMSNorm
definition with epsilon inside the square root. It is intentionally documented
and preserved in this baseline, not claimed as numerically identical to Llama.
RoPE uses adjacent pairs. All cache positions are valid for the final-position
query, so no future-token masking is needed in this single decode step.

The baseline is one head and one step. Multi-head/GQA, prefill, batch execution,
embedding/logits, multiple blocks, and trained-model imports are not implemented.
Array latency is still fixed; physical capacity and tiling are not modeled.
No claim of real hardware speedup follows from these timing numbers.

The next architecture experiments are:

1. Calibrate compute latency and enforce actual buffer capacity; examine RMS
   latency before claiming performance improvement.
2. Compare separate Q/K/V projections with a fused QKV projection while
   maintaining equal mathematical work and identical output checks.
3. Keep normalized inputs and intermediates local; measure reduced DRAM traffic.
4. Add tiled compute and persistent weight buffers, then double buffering.
5. Extend to multiple heads and longer cache histories with proper tiled Softmax.
