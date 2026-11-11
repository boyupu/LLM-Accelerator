# Streaming RMS / RMSNorm Engine

VectorUnit executes RMS, Softmax and fused SiLU/MUL with clocked pipelines.
The original VectorOp instruction latencies are retained as lower bounds on
completion. A pipeline may expose internal work earlier, but its result is not
published or released to the next instruction before the original latency.
Other Vector modes retain their original latency models.

```text
input buffer -> 8 square lanes -> pipelined pairwise add tree
                                      -> partial-sum accumulator
                                      -> mean / sqrt / reciprocal unit
input + gamma -> same 8 multiplier lanes (two passes) -> output buffer
```

The square stage issues one chunk per cycle. Three add-tree stages and a
partial-sum feedback accumulator run concurrently with later input chunks.
Unused lanes in a tail chunk are zeroed. After the final square sum is ready,
one scalar unit computes the normalization factor. The multiplier lanes then
compute x*gamma and multiply by the factor in two cycles per chunk.

For C = ceil(dim / RMS_LANES), the internal pipeline schedule is:

```text
RMS_SETUP_CYCLES + C + RMS_TREE_STAGES + 1 + RMS_INVERSE_CYCLES + 2*C
```

Defaults are 8 lanes, 3 tree stages, 2 setup cycles, and 8 scalar inverse cycles.
Instruction time is `max(pipeline cycles, 951)`, where 951 is the original
complete RMS latency. A 32-element vector now takes 951 cycles (26 active
pipeline cycles plus 925 hold cycles); a 2048-element vector takes 951 cycles
(782 active plus 169 hold). The original 951 is not added to the pipeline
schedule, which would count the same work twice.
Input and gamma must fit the configured 2048-element Vector capacity.

RMS_NORM preserves epsilon inside sqrt; legacy RMS preserves epsilon outside
sqrt and its all-zero handling. Pairwise reduction and multiplication by a
shared reciprocal change floating-point rounding versus scalar sequential
reduction/division. Comparisons therefore use tolerances, not old bit patterns.
The functional VectorOp remains an independent numeric helper with its original
RMS latency return; VectorUnit applies that same latency floor.

Counters expose rmsCalls(), rmsCycles() and rmsSquareElements(). The full
Transformer validates its 20 calls and 19,020 RMS cycles against its graph.
Tests cover the previous Vector modes plus zero input, lane-aligned length,
partial tail, multiple chunks, exact cycle counts and squared-element counts.

This is an abstract hardware schedule: single-cycle FP32 multiply/add and
partial-sum feedback, sufficient buffer read ports, and an assumed 8-cycle
scalar normalization unit. Physical FP latency, SRAM banking conflicts,
RTL timing closure and resource/power use are not calibrated. Tree pipelining
is within one instruction; independent RMS instructions do not overlap.

Full-sample history.txt at the repository root keeps the previous tabular
columns and adds a short architecture comment before each new run, including
RMS engine type, lanes, calls, cycles and scalar-unit latency.

## Streaming Softmax Engine

```text
input -> 8-lane max tree -> maximum
input - maximum -> 4 pipelined exp lanes -> sum tree -> denominator
                   -> exponent scratch buffer
scratch * reciprocal(denominator) -> 8-lane normalization -> output
```

Subtracting the maximum prevents overflow and preserves Softmax probabilities.
The maximum and sum trees process successive chunks concurrently. Four exponent
lanes accept a new chunk every cycle; results become available after an assumed
8-cycle latency. Inactive sum lanes are zero and maximum lanes are -infinity.
Negative-infinity attention masks are supported; NaN, positive infinity and an
all-masked vector are rejected. Normalization starts after the denominator is
ready. Instructions themselves remain serialized.

For M=ceil(dim/8), E=ceil(dim/4), the internal pipeline count is:

```text
2 + (M+3+1) + (E+8+2+1) + 4 + M
```

The original complete instruction latency is
`69*ceil(dim/128)+244` cycles. The reported instruction time is the larger
of that latency and the pipeline count. Dimensions 1..4 and 32 therefore take
313 cycles; dimension 2048 takes 1348 cycles. The full sample has 33 Softmax
calls (112 exponent elements), totaling 10,329 cycles.
softmaxCalls(), softmaxCycles() and softmaxExpElements() expose these counters.

Trade-offs: four exponential units, comparator/add trees, pipeline registers,
control and a 2048-float scratch buffer (8 KiB) cost area and energy. Buffer
bandwidth must support the configured lane counts; three passes and scratch
traffic can be costly for long vectors. Existing multiplier/reciprocal resources
can be time-shared because Vector instructions do not overlap. Tree sums and a
shared reciprocal introduce floating-point rounding differences.

The simulator uses exact host std::exp with delayed availability, not an RTL
exponential approximation. Its throughput, 8-cycle exponential latency, 4-cycle
reciprocal latency and SRAM ports are assumptions requiring hardware calibration.
The independent functional VectorOp retains its legacy Softmax latency return;
VectorUnit applies its latency as a lower bound. History comments include
Softmax configuration/counters.

## Fused SiLU / MUL (SwiGLU)

`VECTOR SILU_MUL <dim>` reads gate from VECTOR IN and up from VECTOR WEIGHT,
and writes `SiLU(gate) * up` to VECTOR OUT. Both operands must contain dim
elements and dim must be in 1..2048. Existing instruction enum values are retained.

```text
gate + up -> 4 exp lanes (8 cycles) -> stable sigmoid (4 cycles)
          -> gate * sigmoid (1 cycle) -> * up (1 cycle) -> output
```

Each clock issues at most four elements; tags, valid bits, original gate and up
advance with the intermediate value. Tail lanes are masked. SiLU results remain
in pipeline registers, bypassing the output buffer and external DRAM until the
final multiplication. No full-vector activation scratch bank is added.
Only the final result is published after the pipeline drains; busy protects both
input buffers throughout the instruction using the existing MainCtrl DMA hazards.

Pipeline cycles = `2 + ceil(dim/4) + 14`. For the fused instruction, the
original separate SiLU and MUL complete latencies are added as a conservative
lower bound; completion uses the larger of this bound and the pipeline count.
That is 37 cycles for dim=64 (32 pipeline + 5 hold) and 528 for dim=2048.
Counters are siluMulCalls(), siluMulCycles(), and siluMulElements(). The stable
positive/negative sigmoid equations and the two separate float32 multiplies
preserve the original SiLU then MUL rounding sequence.

The pipeline assumes four exp and four sigmoid units accepting one chunk per
cycle, plus two four-lane multiplier stages. Exp resources may be shared with
Softmax because instructions are serialized; pipelined per-lane sigmoid throughput
requires more resources than Softmax's single scalar reciprocal. The exp and
division use host math with delayed availability, not RTL approximations.
Register storage, bandwidth, FP latencies, area and power require calibration.
At long dimensions fusion need not reduce arithmetic cycles versus the legacy
128-element SiLU/MUL latency formulas; avoiding intermediate transfers is a
separate benefit. This is explicit fusion, not arbitrary graph optimization.

The complete Transformer generator retains its unfused graph/reference and
resident/baseline instruction files and emits fused.txt separately. Fused mode
removes only eight SiLU/MUL pairs with no other intermediate consumer, avoiding
512 FP32 intermediate writes and reads (4096 bytes of DRAM payload). This amount
is derived from fused element counts, not an aggregate DRAM bus measurement.
The two eliminated intermediate tensors are checked to remain unwritten; the
other 146 tensors are checked against the independent unfused reference.
