# LLM playground
Let's have fun designing your own hardware by simulator !!!

## 專案來源與學習用途

本程式源自學長的加速器模擬器架構與基礎程式，原始架構的設計貢獻歸於學長。
我們以此專案作為學習用途，在既有架構上理解運作方式、進行實驗與功能驗證，
並加入 MLP 範例、指令產生及 CPU 比較等學習內容。

## Current Architecture
The current architecture is made during CBI project. This may be the basline of other projects !!!

For the gem5 CPU baseline, teammate setup, and running other models, see
[CPU.md](CPU.md).

MLP CPU inference supports gem5 with one or four physical cores. Use
`--cpu-cores 4` to distribute batch samples across four pthread workers. The
default desktop-haswell reference uses a 3.2 GHz CPU, private L1/L2, shared
6 MiB L3, and dual-channel DDR3-1600. It is not calibrated silicon. Use
`--cpu-clock-mode matched` for a same-clock control or `--cpu-platform legacy`
for the original CPU setup. Four-core SystemC MLP now shares one 25.6 GB/s
read/write bandwidth budget across all cores. In
`--backend both`, `--cores` independently selects accelerator cores. See
[CPU runner usage](tools/gem5_cpu/README.md) for commands and measurement scope.

## Unified MLP / Transformer launcher

Run `python run.py` at the repository root to select a model family, backend,
core count and execution mode. On Windows the launcher forwards execution to
the default WSL distribution; on Linux use `python3`. Both workloads share `new_code/Core`,
`new_code/DRAM_sim` and the same CMake build in `new_code/build`.

```bash
python3 run.py --workload mlp --model mlp_16_32_8 --batch-size 1 --backend accelerator --cores 4 --alpa off
python3 run.py --workload transformer --model transformer_prefill_4l_4h --backend accelerator --cores 4 --mode qkv --qkv-block 3
python3 run.py --workload transformer --model transformer_qkv_4l_4h_256d --backend accelerator --compare-cores
```

Transformer `qkv` mode splits one block's Q/K/V projections by attention head
across 1, 2 or 4 active cores. Direct DMA writes are the default; add
`--qkv-transfer legacy` to compare the original gather path. Results are saved
in a fresh `.runs/<model>/qkv_*/plan/` directory. The existing `baseline`,
`resident`, `fused` and block-placement modes remain available. See
[QKV guide](QKV_GUIDE.md) for the supported shapes and measurement scope.

The larger QKV preset has 4 layers, width 256, FFN width 512, 4 heads,
8 prompt tokens and 2,754,816 synthetic parameters. It streams projection
weights through the existing 16 KiB bank, enforces 4 KiB Array scratch limits,
and shares one 25.6 GB/s DRAM budget. `--compare-cores` measures the same model
with 1, 2 and 4 active QKV cores and saves a comparison JSON. Only the selected
block's QKV projection is parallelized; all other operations remain serial.

## Build MLP examples directly

The active SystemC simulator is in `new_code`. On Ubuntu / WSL, install a
C++17 compiler, CMake, Make, SystemC development headers, and Python 3:

```bash
sudo apt update
sudo apt install build-essential cmake libsystemc-dev python3
cd new_code
cmake -S . -B build
cmake --build build --target run_mlp -j2
./build/bin/run_mlp
./build/bin/run_mlp examples/mlp_1024_512_256_128_20
```

The examples include fixed float32 models, accelerator instructions, input and
weight tensors, and CPU reference timing. See [MLP documentation](new_code/examples/mlp/README.md)
for regeneration and comparison methodology. Simulator timings use placeholder
hardware latencies and do not establish real hardware speedup.

## Model Comparison Suite

Eleven synthetic float32 MLP models are available in the repository's `model/`
directory, covering different widths, depths, uneven shards, and a linear
activation control. See the [model catalogue](model/README.md) and
[four-core profiling workflow](RUN.md). Each model includes weights,
instructions and numerical reference results. The following command regenerates
and benchmarks the original seven-model, single-core suite from WSL:

All eleven active MLP models use batch size 32, processed serially with shared
weights and separate input samples. Reported forward times cover the complete
batch. The four-core launcher also reports average time per sample; batch-axis
data parallelism is not implemented. Historical tables below and in the model
catalogue must not be mixed with current batch-32 results.

```bash
python3 new_code/examples/mlp/run_suite.py
```

The suite reuses existing model weights and saves CSV/JSON summaries. The
CPU/model time ratio is not a validated hardware speedup measurement.

MLP is the current development focus. CNN, Attention, QKV weight-reuse and
Transformer model directories have been removed from the tracked model suite;
their generators and runners remain available. The examples below require
regenerating their model assets first. Existing aggregate timing files are
historical records, not measurements of the current bounded four-core path.

## CNN Example

A single Conv2D + bias example maps a 64x64x3 image to 64x64x16 using
3x3 kernels, stride 1 and zero padding 1. Software im2col prepares windows for
the existing Array/Vector/DMA/DRAM instruction flow. The CPU baseline computes
direct convolution from the original image; all output values are verified.

```bash
python3 new_code/examples/cnn/generate.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_cnn -j2
./new_code/build/bin/run_cnn
```


The generator recreates the CNN model assets when this example is needed again.

## Transformer Attention Example

A single-query attention segment exercises ARRAY QK, VECTOR SOFTMAX, and
ARRAY SV with 16 valid cached tokens and head dimension 32. CPU and simulator
scores, probabilities and context are checked against a Python reference.

```bash
python3 new_code/examples/attention/generate.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_attention -j2
./new_code/build/bin/run_attention
```

This segment uses precomputed Q/K/V and does not execute a full Transformer.

To compare 16, 128, 512 and 2048 cached tokens with head dimension 32:

```bash
python3 new_code/examples/attention/run_token_sweep.py
```

See [attention token comparison](model/attention_comparison.md). Single-command
examples are limited to 2048 tokens; larger sequences require tiling support.

## BOYU Resident Weight Architecture

Core/ArrayUnit now supports an explicit 16 KiB resident weight bank with
`ARRAY LOAD` and `ARRAY ... REUSE`. MainCtrl recognizes their different
DMA/DRAM dependencies. Existing fetch-and-compute commands remain compatible.

```bash
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_weight_reuse -j2
python3 new_code/examples/transformer/compare_weight_reuse.py
```

See the [Core architecture specification](new_code/Core/ArrayUnit/README.md).
This change is demonstrated with repeated QKV projections; full-block
generators still use legacy commands.

## Complete Transformer Example

The complete tiny decoder-only model includes embedding, two blocks with four
causal attention heads each, RoPE, standard RMSNorm, SwiGLU FFN, residuals,
final norm and vocabulary logits. Unlike the earlier isolated block, it uses
the resident weight architecture across multiple prompt tokens.

```bash
python3 new_code/examples/transformer/generate_full.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_full_transformer -j2
./new_code/build/bin/run_full_transformer resident
python3 new_code/examples/transformer/compare_full.py
```

See [CPU setup and model generation](CPU.md) for the retained Transformer workflow.
The earlier block generator remains a legacy baseline; this new model integrates
LOAD/REUSE, and RMS_NORM retains compatibility with old RMS commands.

## BOYU Finite MAC Engine

Core/ArrayUnit now executes an 8-lane MAC schedule across clock edges, with
output tiling, masked tail lanes and separate QK scaling. Matrix dimensions
determine compute cycles instead of the previous fixed 5-cycle wait.
The full-model report validates 87296 MACs and 11660 compute cycles.
See [Array scheduling assumptions](new_code/Core/ArrayUnit/README.md).

Earlier MLP/Attention plots and aggregate tables are historical measurements
from the fixed-latency version unless regenerated. Current per-model reports
may have been updated independently; do not mix the two timing models.

## BOYU Streaming RMS Engine

Softmax now also has a clocked max/exp/sum/normalization pipeline in VectorUnit.
Its four exponent lanes have an assumed eight-cycle latency; a 2048-float
scratch buffer costs 8 KiB. On the full sample, 33 calls take 805 cycles instead
of the old fixed 10329; resident modeled time changes from 39.322 to 29.798 us.
Larger vectors can be slower than the old placeholder (1045 cycles at dim 2048).
These are abstract schedule results, not measured silicon performance. Details
and trade-offs are in [VectorUnit README](new_code/Core/VectorUnit/README.md).

Core/VectorUnit now executes RMS and RMS_NORM with eight square/multiply lanes,
a pipelined reduction tree and a scalar normalization unit. The width-32 case
takes 26 cycles instead of the earlier fixed 951 cycles. Full-model history
records the RMS architecture and counters alongside its existing timing rows.
See [Vector pipeline assumptions](new_code/Core/VectorUnit/README.md).
