# Conv2D 64x64x3 -> 64x64x16

One float32 Conv2D + bias layer, kernel 3x3, stride 1, zero padding 1,
batch size 1, random seed 42. No activation, pooling, or training is included.
As in common neural-network Conv2D operators, the kernel is applied as
cross-correlation (not spatially flipped).

## Run

From the repository root in WSL:

```bash
python3 new_code/examples/cnn/generate.py
cmake -S new_code -B new_code/build
cmake --build new_code/build --target run_cnn -j2
./new_code/build/bin/run_cnn > model/cnn_64_64_3_conv3_16/run.log 2>&1
```

The runner defaults to this directory. Alternatively pass its absolute path
as the first argument. Each run overwrites output.bin and comparison reports.

## Mapping to the Existing Accelerator

```text
Image in NHWC layout
  -> software im2col with zero padding
  -> 4096 contiguous patches of 27 floats
  -> DRAM/DMA loads one patch
  -> ARRAY IS 27 16: patch times weight matrix
  -> DMA transfers the 16 results to VECTOR
  -> VECTOR ADD 16: bias
  -> DMA/DRAM writes that output pixel
```

The weight layout is [kernel_y, kernel_x, input_channel, output_channel],
flattened as a 27x16 row-major matrix. Output is NHWC, 65536 floats.
There are 448 parameters and 1769472 dense MACs. The instruction file contains
28674 commands. Bias is loaded once; Array rereads all 432 weights for each
pixel, totaling 7077888 weight-read bytes. Exported patches occupy 442368 bytes.
This initial implementation does not add new accelerator opcodes.

## Files and Validation

- model.json and config.txt: convolution dimensions and generation seed.
- input.bin, weight.bin, bias.bin: original image and parameters.
- patches.bin: software-generated image windows.
- expected.bin: Python float32 accumulation reference.
- instructions.txt: the program consumed by Core/MainCtrl.
- output.bin: full result written by simulated DMA and DRAM.
- comparison.txt and comparison.json: CPU timings, modeled timing and errors.
- run.log: optional redirected simulator output.

The CPU baseline computes direct convolution from input.bin, without using
patches.bin. All 65536 CPU and accelerator outputs are checked against the
reference (absolute tolerance 1e-5), including zero-padded borders. The runner
also checks its independently constructed CPU patches against patches.bin.

## Timing Boundaries

CPU direct convolution and CPU im2col preparation are benchmarked separately:
2 warmup iterations, 7 batches of 8 iterations, median batch-average time.
All tensors and output buffers are resident; file I/O and allocation are excluded.
This is a single-thread C++ baseline, not optimized framework convolution.

Accelerator time includes modeled patch reads, repeated weight reads, Array
and Vector operations, output writes and five idle completion observations.
It assumes a 1 GHz clock and excludes software im2col preparation, which is
reported separately. The software simulation's real host wall time is also
reported; it is not accelerator execution time.

Array latency remains a fixed placeholder, physical capacity and tiling are
not modeled, and im2col cost is not included in modeled hardware time. These
results do not establish a hardware speedup. Follow-up optimizations can add
weight reuse, streaming image windows, spatial tiling and calibrated latency.

## Observed Result

| Measurement | Time |
|---|---:|
| CPU direct convolution | 380.085 us |
| CPU im2col preparation only | 75.621 us |
| Accelerator modeled execution | 319.504 us |
| Software simulator host wall time | 62.558 s |

All 65536 outputs passed; CPU and simulator maximum absolute error were zero
in this run. Timings vary between runs. The software simulator wall time
includes many backing-file accesses and is not modeled hardware latency.
