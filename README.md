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
