# MLP 1024 -> 512 -> 256 -> 128 -> 20

Deterministic random float32 weights, seed 42, batch size 1.
Three hidden layers use SiLU; the output layer is linear. This is an inference
test model, not a trained classifier.

From `new_code` in the WSL terminal:

```bash
cmake --build build --target run_mlp -j2
./build/bin/run_mlp examples/mlp_1024_512_256_128_20
```

To regenerate binary tensors, instructions and reference after changing `model.json`:

```bash
python3 examples/mlp/generate.py --output examples/mlp_1024_512_256_128_20
```

`comparison.txt` contains measured CPU timing, modeled accelerator timing,
and numerical verification. `output.bin` contains 20 raw float32 outputs.
See `../mlp/README.md` for timing methodology and instruction format.

Array computation uses fixed placeholder latency and whole matrices without
physical buffer capacity checks or tiling. Timing is not a validated hardware
speedup measurement.
