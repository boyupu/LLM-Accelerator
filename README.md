# LLM playground
Let's have fun designing your own hardware by simulator !!!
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
