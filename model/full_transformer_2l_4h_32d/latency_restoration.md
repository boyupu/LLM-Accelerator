# Restore original Vector hardware latency assumptions

The original `08bae13` VectorOp returned a complete instruction latency, and
VectorUnit waited that many cycles before publishing a result. The newer RMS,
Softmax, and fused SiLU/MUL pipelines had bypassed that wait. They now hold
their results until **max(pipeline schedule, original complete latency)**.
This is a conservative bound, not a second delay added to the same work.
Array's original 5-cycle completion overhead, DMA, DRAM, RoPE, and independent
elementwise latencies already remained in place.

| Operation in this model | Pipeline-only cycles | Original latency bound | Applied cycles | Calls |
| --- | ---: | ---: | ---: | ---: |
| RMSNorm, width 32 | 26 | 951 | 951 | 20 |
| Softmax, length 1–4 | 24 | 313 | 313 | 33 |
| Fused SiLU/MUL, width 64 | 32 | SiLU 23 + MUL 14 = 37 | 37 | 8 |

Softmax's original formula is `69*ceil(dim/128)+244`. For longer vectors the
pipeline can remain the slower bound; for example length 2048 is 1348 cycles
under the original formula versus 1045 pipeline cycles. Fused SiLU/MUL uses
the sum of the original separate instructions as a conservative bound because
no physical timing for the new fused path is available.

After restoration, a single complete forward takes 57,446 accelerator cycles
for fused FP32 and 57,318 for mixed BF16 at the shared 1 GHz model clock.
The corresponding gem5 X86O3CPU forwards are 535,496 and 2,547,806 cycles.
The FP32 ratio is approximately 9.32x for these two simulation configurations.
Their CPU and accelerator memory systems still differ; this is an architecture
comparison, not a measured silicon speedup. Prior 18.23x/87.09x ratios and
the old six-stage optimization-history timeline used the shorter pipeline-only
delays. The current four-stage chart uses these restored latencies.
