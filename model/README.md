# MLP CPU and Accelerator Comparison

Timing note: the MLP table below is a historical fixed-latency snapshot.
Core now uses an 8-lane MAC schedule. Some per-model reports were rerun with
the new engine; rerun the suite before comparing all models under one schedule.

[Complete 2-layer, 4-head Transformer example](full_transformer_2l_4h_32d/README.md)
runs embedding through vocabulary logits using the resident bank, with
148 reference tensor checks and causal attention validation.

The BOYU branch now includes a [resident weight architecture experiment](qkv_weight_reuse_32_96_8/comparison.md)
that modifies Core/ArrayUnit and MainCtrl. It compares repeated identical QKV
projection work with legacy weight fetch versus an explicit resident bank.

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

## CNN Example

[Conv2D 64x64x3 -> 64x64x16](cnn_64_64_3_conv3_16/README.md) runs a single
3x3 convolution with stride 1, zero padding 1 and bias through the existing
accelerator instructions. Its CPU and modeled timing are reported separately
from this MLP table, with software im2col preparation measured explicitly.

## Transformer Attention

[Single-query attention, 16 tokens, head dimension 32](transformer_attention_16_32/README.md)
executes QK -> Softmax -> SV. Its CPU and modeled timings are reported separately;
QKV projection and other Transformer block operations are outside this workload.

The [attention token sweep](attention_comparison.md) compares 16, 128, 512 and
2048 cached tokens with head dimension 32; all CPU and simulator stages passed.

## Transformer Block

[Single-head decode block, width 32, hidden 64, cache 16](transformer_block_32_64_16/README.md)
connects RMS, QKV, RoPE, cache update, attention, Wo, residuals and SwiGLU FFN.
It includes CPU comparison and stage/unit profiling as a baseline for architecture changes.
