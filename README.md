# LLM playground
Let's have fun designing your own hardware by simulator !!!

## 專案來源與學習用途

本程式源自學長的加速器模擬器架構與基礎程式，原始架構的設計貢獻歸於學長。
我們以此專案作為學習用途，在既有架構上理解運作方式、進行實驗與功能驗證，
並加入 MLP 範例、指令產生及 CPU 比較等學習內容。

## Current Architecture
The current architecture is made during CBI project. This may be the basline of other projects !!!

## Build and Run MLP Examples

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

Seven synthetic float32 models are available in the repository's `model/`
directory, covering different widths, depths, and a linear activation control.
See [model comparison results](model/README.md) for measured CPU time and
modeled accelerator time. Each model includes weights, instructions and
numerical reference results. To regenerate exports and rerun all models from
the repository root in WSL:

```bash
python3 new_code/examples/mlp/run_suite.py
```

The suite reuses existing model weights and saves CSV/JSON summaries. The
CPU/model time ratio is not a validated hardware speedup measurement.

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

See [CNN model and timing details](model/cnn_64_64_3_conv3_16/README.md).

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

See [attention scope, timings and validation](model/transformer_attention_16_32/README.md).
This segment uses precomputed Q/K/V and does not execute a full Transformer.

To compare 16, 128, 512 and 2048 cached tokens with head dimension 32:

```bash
python3 new_code/examples/attention/run_token_sweep.py
```

See [attention token comparison](model/attention_comparison.md). Single-command
examples are limited to 2048 tokens; larger sequences require tiling support.
