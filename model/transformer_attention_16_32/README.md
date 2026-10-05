# Transformer Attention Segment

Single-query, single-head scaled dot-product attention, float32, seed 42.
Q has shape [1,32]; K and V each have shape [16,32]. All 16 cached tokens are
valid for this query (for example, a query at the end of the cached sequence).

```text
scores = Q K^T / sqrt(32)    -> ARRAY QK
P = softmax(scores)         -> VECTOR SOFTMAX
context = P V               -> ARRAY SV
```

This is an attention computation segment, not a full Transformer block or
trained model. Q/K/V are precomputed random tensors. QKV projection, RoPE,
causal/padding mask application, output projection, residual connection,
normalization, MLP, and KV-cache updates are outside both execution paths.

## Run

From the repository root in WSL:

```bash
python3 new_code/examples/attention/generate.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_attention -j2
./new_code/build/bin/run_attention
```

The runner defaults to this model directory. An optional first argument
selects another directory containing the same configuration and exported files.

## Files

- model.json and config.txt: configuration and generation seed.
- q.bin, k.bin, v.bin: raw float32 input tensors; K/V are token-major.
- instructions.txt: nine existing Core instructions, including transfers.
- expected_scores.bin: 16 scaled QK scores.
- expected_probs.bin: 16 Softmax probabilities.
- expected.bin: 32 reference context elements.
- output.bin: context written by simulated DMA and DRAM.
- comparison.txt and comparison.json: timings and validation metrics.

The CPU executes attention directly from the same Q/K/V tensors using a
single-thread C++ implementation with preallocated buffers. The reference is
computed independently in Python with float32 rounding. CPU and simulator
results are checked at all three stages, using absolute tolerance 1e-5.
Softmax probabilities must also be nonnegative and sum to one within tolerance.
Intermediate simulator results are observed without consuming data channels.

## Timing

| Measurement | Observed Time |
|---|---:|
| CPU measured attention execution | 0.196 us |
| Accelerator modeled execution, assumed 1 GHz | 0.417 us |
| Simulator host wall time | 10.929 ms |

All stages passed; maximum numerical errors were zero in this run.
CPU timing uses 1000 warmup iterations and seven batches of 10000 iterations,
reporting the median batch-average time. Tensor loading, allocation and output
file I/O are excluded; output consumption is included. Timings vary by run.

The table above records the initial test. The runner now supports configurable
token counts and head dimensions up to 2048, with adaptive CPU warmup and
repetitions. Current benchmark counts are recorded in comparison.txt/JSON.
See [token sweep results](../attention_comparison.md) for a same-run comparison.

From the repository root:

```bash
python3 new_code/examples/attention/run_token_sweep.py
python3 new_code/examples/attention/generate.py --tokens 2048 --head-dim 32
./new_code/build/bin/run_attention model/transformer_attention_2048_32
```

Modeled accelerator time includes Q/K/V reads, DMA transfers, Array/Vector
operations, final output write and five idle observations for completion.
Software simulator host time is separately reported and is not hardware
execution time. Existing placeholder latency models and unmodeled physical
capacity/tiling prevent these results from establishing hardware speedup.
CPU uses ordinary C++ loops, not an optimized framework attention backend.
