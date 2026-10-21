# MLP CPU and Accelerator Comparison

## Current model catalogue

The active suite contains eleven MLP models. The four-core partitioning study
uses the following five workloads; the other six MLP models remain available.
All five use float32, seed 42, SiLU hidden layers and a linear output layer.

All eleven active MLP models now use **batch size 32**. JSON inputs have shape
`[32, input_dim]`; binary inputs and references use sample-major layout. Model
weights and biases are unchanged. The current engine executes samples serially;
this does not add batch-axis data parallelism. Regenerate execution plans and
cost tables with the launcher before comparing current batch timings. The
measurements below remain a historical batch-1 snapshot.

| Model directory | Dimensions | Purpose |
|---|---|---|
| `mlp_512_512_512_20` | 512 -> 512 -> 512 -> 20 | Repeated wide layers |
| `mlp_1024_512_256_128_20` | 1024 -> 512 -> 256 -> 128 -> 20 | Existing shrinking-width baseline |
| `mlp_256_1024_256_20` | 256 -> 1024 -> 256 -> 20 | Expansion followed by contraction |
| `mlp_64_128_64_20` | 64 -> 128 -> 64 -> 20 | Small layers and communication overhead |
| `mlp_513_257_129_20` | 513 -> 257 -> 129 -> 20 | Uneven partitions and weight-tile tails |

See [RUN.md](../RUN.md) for the five-model profiling loop and result locations.
The launcher discovers all eleven MLP models automatically. The legacy
`run_suite.py` still benchmarks its original seven single-core workloads.

CNN, Attention, Transformer and QKV model directories are no longer included
in the active suite. Their generators and runners are retained under
`new_code/examples/`; regenerate their assets before using them. Historical
aggregate data remain separate from the current four-core profiling results.

## Historical single-core measurements

Timing note: the MLP table below is a historical fixed-latency snapshot.
Core now uses an 8-lane MAC schedule. Some per-model reports were rerun with
the new engine; rerun the suite before comparing all models under one schedule.

Fixed random float32 models, seed 42, batch size 1. Output layers are linear.

CPU: measured single-thread C++ inference, tensors resident in memory; no file I/O.
Accelerator: modeled time at an assumed 1 GHz, including DMA/DRAM and completion drain.
Array latency is fixed; physical capacity and tiling are not modeled.
CPU/modeled ratios are illustrative and are NOT validated hardware speedups.

| Dimensions | Hidden Activation | CPU (us) | Modeled Accelerator (us) | CPU / Modeled | Output Check |
|---|---|---:|---:|---:|---|
| 16 -> 32 -> 8 | silu | 0.192 | 0.185 | 1.04 | PASS |
| 128 -> 64 -> 10 | silu | 0.981 | 0.342 | 2.87 | PASS |
| 128 -> 64 -> 10 | none | 0.857 | 0.302 | 2.84 | PASS |
| 256 -> 128 -> 64 -> 10 | silu | 3.821 | 1.004 | 3.81 | PASS |
| 512 -> 512 -> 128 -> 20 | silu | 28.996 | 5.820 | 4.98 | PASS |
| 1024 -> 512 -> 256 -> 128 -> 20 | silu | 64.460 | 11.737 | 5.49 | PASS |
| 256 -> 256 -> 256 -> 256 -> 64 -> 10 | silu | 18.789 | 4.199 | 4.47 | PASS |

Each folder contains model.json, instructions.txt, raw float32 tensors,
reference results, output.bin, comparison.txt, comparison.json and run.log.
CPU batches and maximum numerical errors are in each comparison.json.
These are synthetic inference workloads, not trained models.

## Rerun

From the repository root in WSL:

```bash
python3 new_code/examples/mlp/run_suite.py
```

Run just one model:

```bash
./new_code/build/bin/run_mlp model/mlp_1024_512_256_128_20
```

Summary data are also available in comparison.csv and comparison.json.
