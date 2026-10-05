"""Export the fixed MLP to raw float32 tensors and simulator instructions."""
import json
import argparse
import math
from pathlib import Path
import random
import struct


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def save_tensor(path, values):
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


def random_model(dims, seed=42, activation="silu"):
    rng = random.Random(seed)
    layers = []
    for number, (rows, cols) in enumerate(zip(dims, dims[1:])):
        scale = math.sqrt(3.0 / rows)
        layers.append({
            "weight": [[f32(rng.uniform(-scale, scale)) for _ in range(cols)] for _ in range(rows)],
            "bias": [f32(rng.uniform(-0.05, 0.05)) for _ in range(cols)],
            "activation": "none" if number == len(dims) - 2 else activation,
        })
    return {
        "name": "mlp_" + "_".join(map(str, dims)) + ("_linear" if activation == "none" else ""),
        "dtype": "float32", "seed": seed,
        "input": [f32(rng.uniform(-1, 1)) for _ in range(dims[0])], "layers": layers,
    }


def generate(folder):
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    values = [f32(v) for v in model["input"]]
    save_tensor(folder / "input.bin", values)
    instructions = [
        f"# Model: {model['name']}; activations are defined in model.json.",
        "# Paths are relative to this example directory; DMA lengths are elements.",
        f"DRAM 1 input.bin 0 {len(values) * 4}",
        f"DMA DRAM READ 0 ARRAY IN 0 {len(values)} 0",
    ]
    stages = {}
    cpu_layers = []
    for number, layer in enumerate(model["layers"], 1):
        weight = [[f32(w) for w in row] for row in layer["weight"]]
        bias = [f32(b) for b in layer["bias"]]
        rows, cols = len(values), len(bias)
        if len(weight) != rows or any(len(row) != cols for row in weight):
            raise ValueError("Weight shape must be [input_dim, output_dim]")
        if layer["activation"] not in ("silu", "none"):
            raise ValueError("Only silu and none are supported")
        save_tensor(folder / f"weight{number}.bin", [w for row in weight for w in row])
        save_tensor(folder / f"bias{number}.bin", bias)
        cpu_layers.append(f"{rows} {cols} {layer['activation']} weight{number}.bin bias{number}.bin")
        instructions += [
            f"# Linear layer {number}: {rows} -> {cols}",
            f"ARRAY IS {rows} {cols} weight{number}.bin 0 {rows * cols * 4}",
            f"DMA ARRAY OUT 0 VECTOR IN 0 {cols} 0",
            f"DRAM 1 bias{number}.bin 0 {cols * 4}",
            f"DMA DRAM READ 0 VECTOR WEIGHT 0 {cols} 0",
            f"VECTOR ADD {cols}",
        ]
        result = []
        for col in range(cols):
            acc = 0.0
            for row in range(rows):
                acc = f32(acc + f32(values[row] * weight[row][col]))
            result.append(f32(acc + bias[col]))
        if layer["activation"] == "silu":
            instructions += [
                f"DMA VECTOR OUT 0 VECTOR IN 0 {cols} 0",
                f"VECTOR SILU {cols}",
            ]
            result = [f32(v / (1.0 + math.exp(-v))) for v in result]
        values = result
        stages[f"layer{number}"] = result
        if number != len(model["layers"]):
            instructions.append(f"DMA VECTOR OUT 0 ARRAY IN 0 {cols} 0")
    instructions += [
        "# Store final output through DMA and DRAM.",
        f"DMA VECTOR OUT 0 DRAM WRITE 0 {len(values)} 0",
        f"DRAM 0 output.bin 0 {len(values) * 4}",
    ]
    (folder / "instructions.txt").write_text("\n".join(instructions) + "\n", encoding="ascii")
    save_tensor(folder / "expected.bin", values)
    (folder / "cpu_model.txt").write_text("\n".join(cpu_layers) + "\n", encoding="ascii")
    (folder / "reference.json").write_text(json.dumps(stages, indent=2) + "\n", encoding="ascii")
    print(f"Generated {model['name']}: {len(values)} output values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dims", type=int, nargs="+", help="Create a fixed random MLP with these dimensions")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--activation", choices=("silu", "none"), default="silu")
    args = parser.parse_args()
    if args.dims:
        if len(args.dims) < 2 or any(dim <= 0 for dim in args.dims):
            parser.error("Provide at least two positive dimensions")
        if (args.output / "model.json").exists():
            parser.error("Random model output must not contain an existing model.json")
        model = random_model(args.dims, args.seed, args.activation)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="ascii")
    generate(args.output.resolve())
