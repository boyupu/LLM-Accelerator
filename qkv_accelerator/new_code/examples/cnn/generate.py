"""Export a Conv2D + bias workload to existing simulator instructions."""
import argparse
import json
import math
from pathlib import Path
import random
import struct


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def save(path, values):
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[3] / "model/cnn_64_64_3_conv3_16")
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(height=64, width=64, in_channels=3, out_channels=16,
                  kernel=3, stride=1, padding=1, seed=42)
    manifest = folder / "model.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing model configuration differs; use another output directory")
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    h, w, cin, cout, kernel, stride, padding = [config[key] for key in
        ("height", "width", "in_channels", "out_channels", "kernel", "stride", "padding")]
    oh = (h + 2 * padding - kernel) // stride + 1
    ow = (w + 2 * padding - kernel) // stride + 1
    rows = kernel * kernel * cin
    rng = random.Random(config["seed"])
    image = [f32(rng.uniform(-1, 1)) for _ in range(h * w * cin)]
    scale = math.sqrt(3 / rows)
    weights = [f32(rng.uniform(-scale, scale)) for _ in range(rows * cout)]
    bias = [f32(rng.uniform(-0.05, 0.05)) for _ in range(cout)]
    patches, expected = [], []
    for y in range(oh):
        for x in range(ow):
            patch = []
            for ky in range(kernel):
                for kx in range(kernel):
                    iy, ix = y * stride + ky - padding, x * stride + kx - padding
                    for channel in range(cin):
                        patch.append(image[(iy * w + ix) * cin + channel]
                                     if 0 <= iy < h and 0 <= ix < w else 0.0)
            patches.extend(patch)
            for out_channel in range(cout):
                acc = 0.0
                for index, value in enumerate(patch):
                    acc = f32(acc + f32(value * weights[index * cout + out_channel]))
                expected.append(f32(acc + bias[out_channel]))
    for name, values in (("input", image), ("weight", weights), ("bias", bias),
                         ("patches", patches), ("expected", expected)):
        save(folder / f"{name}.bin", values)
    (folder / "config.txt").write_text(f"{h} {w} {cin} {cout} {kernel} {stride} {padding}\n", encoding="ascii")
    instructions = [
        "# NHWC Conv2D (cross-correlation) + bias; no activation or pooling.",
        "# Software im2col is exported in patches.bin; padding values are zero.",
        f"DRAM 1 bias.bin 0 {cout * 4}",
        f"DMA DRAM READ 0 VECTOR WEIGHT 0 {cout} 0",
    ]
    for pixel in range(oh * ow):
        instructions += [
            f"DRAM 1 patches.bin {pixel * rows * 4} {rows * 4}",
            f"DMA DRAM READ 0 ARRAY IN 0 {rows} 0",
            f"ARRAY IS {rows} {cout} weight.bin 0 {rows * cout * 4}",
            f"DMA ARRAY OUT 0 VECTOR IN 0 {cout} 0",
            f"VECTOR ADD {cout}",
            f"DMA VECTOR OUT 0 DRAM WRITE 0 {cout} 0",
            f"DRAM 0 output.bin {pixel * cout * 4} {cout * 4}",
        ]
    (folder / "instructions.txt").write_text("\n".join(instructions) + "\n", encoding="ascii")
    print(f"Exported {h}x{w}x{cin} -> {oh}x{ow}x{cout}; "
          f"{oh * ow} patches, {oh * ow * rows * cout} MACs")


if __name__ == "__main__":
    main()
