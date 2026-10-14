# Resident Weight Buffer Architecture Comparison

Historical snapshot: these times used the former fixed compute latency.
Core now has an 8-lane MAC engine; regenerate this comparison before using
its latency figures with current full-model results. Weight traffic counts
remain valid for the unchanged input/weight reuse pattern.

8 inputs, each with 32 elements; one shared 32x96 QKV projection matrix.
Both paths do identical mathematical work; all outputs match bit-for-bit.

| Architecture | Weight Read Requests | Weight Read Bytes | Modeled Time (ns) |
|---|---:|---:|---:|
| Legacy fetch + compute | 8 | 98304 | 853 |
| Resident LOAD + REUSE | 1 | 12288 | 522 |

Weight traffic reduction: 87.5%.
Modeled latency reduction: 38.8%.

Timing includes all input reads, output writes, explicit bank load, compute, and completion drain.
The clock is assumed to be 1 GHz. Array compute still takes a fixed 5 cycles.
This demonstrates modeled data-reuse savings, not measured real hardware speedup.
The bank holds 4096 float32 elements (16 KiB); this matrix uses 3072 (12 KiB).

Checks passed: replacement with different weights, REUSE before LOAD, incompatible shape,
capacity overflow, and invalidation after legacy fetch-and-compute.

## Rerun

From repository root in WSL:

```bash
python3 new_code/examples/transformer/compare_weight_reuse.py
```

See [Core architecture specification](../../new_code/Core/ArrayUnit/README.md).
