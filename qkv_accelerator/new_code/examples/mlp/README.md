# Tiny MLP simulator example

Fixed float32 inference model with dimensions 4 -> 8 -> 2:

```text
h = SiLU(x W1 + b1)
y = h W2 + b2
```

Weights are stored row-major as [input_dim, output_dim]. The model uses fixed
demonstration weights, not trained weights. No PyTorch or NumPy is required.

The eleven active models under the repository's `model/` directory now use
batch size 32. Their JSON inputs have shape `[32, input_dim]`; binary inputs,
references and outputs are flattened in sample-major order. The engine processes
samples serially, preserving the existing per-sample scratch limits. A CPU forward
also processes the complete batch, independently of benchmark repetitions.

To set an existing model's batch size while retaining weights and its first input:

```bash
python3 new_code/examples/mlp/generate.py --output model/mlp_16_32_8 --batch-size 32
```

This regenerates all batch inputs, references and single-core instructions.
Recompile four-core plans through `run.py` afterward; old batch-1 profiles do not
match the new model signature. The source example here remains a batch-1 fixture.

## Run in WSL / VS Code's WSL terminal

```bash
cd /mnt/c/Users/BOYU/Desktop/LLM-Accelerator-main/new_code
python3 examples/mlp/generate.py
cmake -S . -B build
cmake --build build --target run_mlp -j2
./build/bin/run_mlp
```

The executable defaults to the source example directory and resolves tensor
paths there. An optional argument selects another generated example directory:

```bash
./build/bin/run_mlp /absolute/path/to/example
```

## Files

- `model.json`: input vector, weights, biases, and activation configuration.
- `generate.py`: exports the tensors, instruction file, and reference output.
- `instructions.txt`: commands consumed by the real Core/MainCtrl decoder.
- `input.bin`, `weight1.bin`, `weight2.bin`, `bias1.bin`, `bias2.bin`: raw
  little-endian float32 tensors without headers.
- `expected.bin`, `reference.json`: independently calculated reference results.
- `cpu_model.txt`: exported layer shapes, activations, and tensor paths for the
  CPU baseline, generated from the same `model.json`.
- `comparison.txt`: most recent CPU timing and accelerator simulation report.
- `comparison.json`: timing, configuration, numerical errors and pass status.
- `output.bin`: result written by simulated DMA and DRAM; replaced on each run.
- `run_mlp.cpp`: runs Core, waits for instruction dispatch and execution to
  finish, and compares DRAM and CPU output with the reference (tolerance 1e-5).

## CPU comparison

The same `run_mlp` command also runs a single-thread float32 C++ CPU baseline.
It loads the same tensors, preallocates intermediates, then times 7 batches.
Warmup and repetitions adapt to dense MAC count (up to 1000 warmup and 100000
inferences per batch). The reported CPU value is the median
of the batch-average times; input, weights, and buffers are already in memory.
The timed loop includes an output sink to keep results observable. It uses
ordinary C++ loops, not optimized BLAS or a framework backend.

Three times are reported separately:

- CPU measured inference time: real wall-clock time on the current machine.
- Accelerator modeled time: SystemC time under the assumed 1 ns clock,
  including transfers and five idle observation cycles used to detect completion.
- Simulator host wall time: the software simulation's actual execution time,
  including instruction and tensor file I/O, excluding construction and CPU tests.

The CPU and accelerator results must both match the reference. The report is
saved as `comparison.txt`. It intentionally does not label a CPU/model time
ratio as hardware speedup: Array and DRAM latencies are placeholders, the model
is very small, and CPU file I/O is excluded while simulated transfers are included.
For a defensible speedup result, model realistic array throughput, capacity,
memory bandwidth and clock frequency, and compare equivalent input/output
boundaries against an optimized CPU baseline.

## Multiple Model Suite

From the repository root, run:

```bash
python3 new_code/examples/mlp/run_suite.py
```

This generates or reuses seven fixed-seed models under the repository's
`model/` directory and runs each once through the existing benchmark protocol.
The suite includes small, medium, wide and deep MLPs, plus matched SiLU and
linear networks with the same input and weights. Results are saved as
`model/README.md`, `model/comparison.csv` and `model/comparison.json`.
Use `--root /absolute/path` to choose another model directory.

## Larger models

Create a deterministic random model in a new directory:

```bash
python3 examples/mlp/generate.py --output examples/mlp_1024_512_256_128_20 --dims 1024 512 256 128 20 --seed 42
./build/bin/run_mlp examples/mlp_1024_512_256_128_20
```

If the directory already contains the model, regenerate exports without `--dims`:

```bash
python3 examples/mlp/generate.py --output examples/mlp_1024_512_256_128_20
```

Generated hidden layers use SiLU; the last layer is linear. Weights are uniform
with variance 1/input_dim, biases are uniform in [-0.05, 0.05], and inputs are
uniform in [-1, 1], all rounded to float32. These are demonstration weights.
The runner automatically extends the simulation timeout for larger weight
transfers. Large arrays are executed as whole matrices by the existing
functional simulator: physical buffer capacity and tiling are not modeled.

Edit `model.json` and rerun `generate.py` to change input or weights. The
generator supports dense layers with `silu` or `none` activations.

## Instruction format

```text
DRAM <is_read:0|1> <filepath> <offset_bytes> <size_bytes>
ARRAY <mode> <input_dim> <output_dim> <weight_filepath> <offset_bytes> <size_bytes>
DMA <src_module> <src_buffer> <src_id> <dst_module> <dst_buffer> <dst_id> <length> <index>
VECTOR <mode> <dim>
```

DMA lengths and indices count float elements; DRAM offsets and sizes count
bytes. ARRAY's weight address is a new optional suffix; the existing short
format remains decodable for scheduling tests, but Core execution needs actual
weight data. ARRAY issues its own weight read through DRAM port 1.

## Observed result

```text
output[0]: simulator=1.3581837 CPU=1.3581837 reference=1.3581836 error=0.0000001
output[1]: simulator=0.0065898 CPU=0.0065898 reference=0.0065898 error=0.0000000
Simulation time (1 ns clock): 163 ns
MLP PASS
```

The runner exercises MainCtrl, ArrayUnit, VectorUnit, DMA, and DRAMSim. NoC is
connected but unused for this single-core example. Simulation time uses the
existing placeholder latency models and is not a hardware performance claim.
