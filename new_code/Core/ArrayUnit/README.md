# Resident Weight Buffer on BOYU

ArrayUnit separates weight loading from computation with one resident bank
containing up to 4096 float32 elements (16 KiB). This changes Core behavior.

```text
DRAM -> ARRAY LOAD -> resident weight bank
                              |
input buffer -> ARRAY REUSE ---+-> Array operation -> output buffer
                 repeated without additional weight requests
```

## Commands

```text
ARRAY LOAD <rows> <cols> <file> <offset_bytes> <size_bytes>
ARRAY IS <rows> <cols> REUSE
ARRAY OS <rows> <cols> REUSE
ARRAY QK <rows> <cols> REUSE
ARRAY SV <rows> <cols> REUSE
```

LOAD fetches weights, fills the bank, and becomes idle without computing an
output. REUSE requires a valid bank with exact rows/cols and issues no weight
request. IS/OS versus QK layout interpretation remains the caller's responsibility.
Another LOAD replaces the bank; there are not multiple tagged slots.

Legacy fetch-and-compute commands remain supported and invalidate the bank.
With bounded MLP disabled, the legacy compatibility path preserves the old
unlimited weight-packet behavior; explicit LOAD/REUSE enforces resident capacity.
Large workloads using that unbounded compatibility path are
not claimed to fit physical SRAM. Bare legacy commands remain decodable for
scheduling tests but executing them without a weight request raises an error.

The one-core MLP runner's `--bounded` mode and all four-core MLP runs instead
bound legacy IS/OS FP32 fetches to the 16 KiB bank. They split each row-major weight matrix into
contiguous row tiles, fetches and fills one tile at a time, and accumulates
partial outputs across tiles. Input and output vectors are limited to 4 KiB
each. Runners that do not enable bounded MLP retain the compatibility behavior above.

## State and Scheduling

- Before LOAD: invalid; REUSE raises an error.
- During LOAD: Array busy, old bank invalid.
- After LOAD: ready with declared rows/cols; computation preserves weights.
- Shape mismatch/capacity overflow: explicit error, not silent truncation.
- Legacy fetch: invalidates the bank; subsequent REUSE needs another LOAD.

MainCtrl serializes Array operations. LOAD does not consume Array IN/OUT, so
Array-buffer DMA alone does not block it. REUSE does not need a fresh weight
request, so unrelated pending DRAM work alone does not block it. Compute/DMA
buffer hazards remain checked. Asynchronous loading and double buffering are
not implemented.

Bank fill is modeled at 64 float32 elements/cycle plus 5 overhead cycles after
DRAM access. Compute uses the finite-lane schedule described below. Capacity and
fill rate are configured in array_params.h; latency is not hardware-calibrated.
Counters expose weightReadRequests(), weightReadBytes(), reuseComputations()
and residentWeightElements(), based on actual fetched/completed work.

## Controlled Experiment

From the repository root in WSL:

```bash
python3 new_code/examples/transformer/generate_weight_reuse.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_weight_reuse -j2
python3 new_code/examples/transformer/compare_weight_reuse.py
```

Eight different inputs use one shared 32x96 combined QKV matrix. Both paths
use the same matrix/layout: the comparison isolates weight reuse, not separate
versus fused QKV. Outputs must match reference results and each other bit-for-bit.
Focused cases check replacement, missing LOAD, shape, capacity and invalidation.

See model/qkv_weight_reuse_32_96_8/comparison.md for results. This is a repeated
projection microbenchmark, not an optimized full Transformer. The earlier
single-step block generator still uses legacy commands. Physical capacity-aware tiling and
arithmetic throughput modeling remain future architecture work.

The complete model in model/full_transformer_2l_4h_32d now integrates this bank
into QKV, Wo, FFN and LM-head projections, with multiple tokens sharing each
loaded matrix. The earlier single-step block remains a legacy baseline.

## Finite-Lane Compute Engine

ArrayUnit now executes multiplication/accumulation across simulated clock edges,
rather than calculating an entire matrix instantly and waiting five cycles.
Eight lanes each own one output accumulator. A reduction input is broadcast
to the active lanes each cycle; output groups wider than eight use additional
tiles. The final partial tile masks unused lanes. Row accumulation order is
preserved, keeping the same float32 results as the functional ArrayOp reference.

For IS, OS and SV, compute cycles are:

```text
rows * ceil(cols / MAC_LANES) + COMPUTE_PIPELINE_CYCLES
```

QK uses token-major K indexing and adds one scale cycle per output tile.
Pipeline overhead is five cycles. Loading/waiting for weights is additional
and excluded from these compute counters. MAC_LANES is configured in
array_params.h. LOAD has no arithmetic work and does not affect MAC counters.

The engine reports computeCycles(), macOperations(), activeMacCycles() and
outputTiles(). Active cycles include masked-lane tiles; MAC count includes only
valid lanes. The full Transformer validates cycles/MACs against its graph.
The Array test covers all four modes and a 3x10 matrix with a partial second tile.

This is an abstract hardware schedule assuming a single-cycle MAC with feedback,
one input broadcast and up to eight weight reads per cycle. SRAM banking conflicts,
FP32 implementation latency, pipeline feedback hazards and physical resource
mapping are not modeled. IS and OS currently share this GEMV schedule; this is
not a cycle-accurate systolic-array implementation. Legacy streaming capacity
and output buffer capacity remain as previously documented.

## Mixed BF16 Projections

Explicit instruction variants are supported; old instructions remain FP32:

```text
ARRAY LOAD_BF16 rows cols weight.bf16.bin offset_bytes size_bytes
ARRAY IS_BF16 rows cols REUSE
ARRAY OS_BF16 rows cols REUSE
ARRAY IS_BF16 rows cols weight.bf16.bin offset_bytes size_bytes
```

Packed requests must contain rows*cols*2 bytes and aligned offsets. The decoder
tags the Array instruction and DRAM request with BF16 precision. DataManager reads
little-endian 16-bit values, DRAM packets keep those values packed, and the resident
bank stores uint16_t weights. REUSE validates both shape and precision. LOAD/legacy
fetch still invalidates the prior bank. QK/SV do not have BF16 variants in this step.

Bank capacity stays 16384 bytes: 4096 FP32 or 8192 BF16 weights. The fill bandwidth
stays 256 bytes/cycle, plus five overhead cycles, rather than assuming unchanged
element bandwidth. Weight byte counters use the physical packed payload. The DRAM
read model keeps its legacy base latency and floor division, but computes transfer
time in bytes at the previous 64 FP32 elements/cycle (256 bytes/cycle). No memory
protocol or physical bandwidth calibration is implied.

Before each BF16 projection, eight RNE converters process input elements per cycle
into a local packed activation scratch. Conversion costs ceil(rows/8) cycles and
2*rows bytes of scratch. Original input/output buffers and activation DRAM/DMA stay
FP32. Scratch/input maximum dimensions still require a hardware capacity specification.
Weights expand only at the modeled multiplier input; BF16 input and weight products
feed FP32 accumulators, and outputs remain FP32. RNE preserves signed zeros,
subnormals, NaN and infinities; finite overflow may round to infinity.

There are still eight MAC lanes. The compute schedule and throughput do not
automatically improve with precision; modeled elapsed time includes conversions,
weight transfers and bank fill. computeCycles() excludes conversion cycles.
Additional counters expose bf16Computations(), bf16MacOperations(),
bf16ConvertCycles(), bf16ConvertElements(), and residentWeightBytes().

The complete experiment uses BF16 for QKV, attention output, and FFN gate/up/down.
It retains FP32 attention QK/SV, LM head, residual, RMSNorm, Softmax, RoPE and fused
SiLU/MUL. Both precision modes use resident weights and SiLU/MUL fusion. Run:

```bash
cmake --build new_code/build --target test_array run_full_transformer -j2
./new_code/build/bin/test_array
python3 new_code/examples/transformer/compare_precision.py
```

Results are in model/full_transformer_2l_4h_32d_bf16/precision_comparison.md and JSON.
Python generates an independently rounded BF16 graph reference; the C++ CPU graph
also implements its own conversion rather than calling the Core helper. Correctness
is checked against BF16 references, while a separate comparison reports deviations
from the original FP32 model. Same greedy token is an observation, not an accuracy
acceptance criterion. The CPU timing includes software conversions and must not
be presented as a native BF16 CPU implementation.

Trade-offs: packed weights reduce payload and increase capacity at fixed SRAM bits;
converters, scratch, tags and mixed-format control add hardware. Host FP32 arithmetic
emulates BF16 operands and FP32 accumulation; this does not synthesize a BF16 multiplier
or prove area/timing improvements. The bank remains 16 KiB, so this experiment does
not itself halve SRAM area. Only a random untrained toy model was evaluated.
The legacy ArrayOp helper explicitly rejects BF16; the supported execution path
is ArrayUnit, and the mixed CPU reference implements its equations independently.

## Bounded single- and four-core MLP

Both MLP runners enable the same bounded Array execution path. Each core has a
16 KiB FP32 weight bank and separate 4 KiB input/output scratch buffers, specified
by `RESIDENT_WEIGHT_BYTES`, `MLP_INPUT_SCRATCH_BYTES` and `MLP_OUTPUT_SCRATCH_BYTES`.
An ordinary `ARRAY IS` weight shard is fetched in contiguous row tiles that fit
the bank; the whole shard is never first fetched into Array storage. Every tile
incurs DRAM transfer and bank-fill cycles. Output accumulators retain the original
input-row reduction order across tiles, and remain within output scratch limits.

DMA validates Array transfer ranges before accepting a transfer, and ArrayUnit
checks dimensions and actual input-buffer size. Oversized local input/output
vectors are rejected; the planner filters such sharding candidates. This does
not introduce input/output tiling, a total SRAM budget for Vector/DMA buffers,
or a shared four-core external-memory controller.

`peakWeightBankBytes()`, `peakInputScratchBytes()`, `peakOutputScratchBytes()`,
`weightReadRequests()` and `weightBankFillCycles()` expose actual execution
counters, also reported per core by the four-core runner.
