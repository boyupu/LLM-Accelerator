"""Generate a controlled resident-weight experiment for repeated QKV projection."""
from pathlib import Path
import random
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def save(path, values):
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


def main():
    root = Path(__file__).resolve().parents[3] / "model/qkv_weight_reuse_32_96_8"
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    inputs = [f32(rng.uniform(-1, 1)) for _ in range(8 * 32)]
    weight = [f32(rng.uniform(-0.2, 0.2)) for _ in range(32 * 96)]
    replacement = [f32(-value) for value in weight]
    expected = []
    for token in range(8):
        out = [0.0] * 96
        for row in range(32):
            for col in range(96):
                out[col] = f32(out[col] + f32(inputs[token * 32 + row] * weight[row * 96 + col]))
        expected.extend(out)
    save(root / "input.bin", inputs)
    save(root / "weight.bin", weight)
    save(root / "replacement.bin", replacement)
    save(root / "expected.bin", expected)
    save(root / "expected_replacement.bin", expected + [-value for value in expected[:96]])
    for mode in ("baseline", "resident", "replacement"):
        instructions = []
        if mode != "baseline": instructions.append("ARRAY LOAD 32 96 weight.bin 0 12288")
        for token in range(8):
            suffix = "weight.bin 0 12288" if mode == "baseline" else "REUSE"
            instructions += [f"DRAM 1 input.bin {token * 128} 128",
                             "DMA DRAM READ 0 ARRAY IN 0 32 0", f"ARRAY IS 32 96 {suffix}",
                             "DMA ARRAY OUT 0 DRAM WRITE 0 96 0",
                             f"DRAM 0 {mode}_output.bin {token * 384} 384"]
        if mode == "replacement":
            instructions += ["ARRAY LOAD 32 96 replacement.bin 0 12288", "DRAM 1 input.bin 0 128",
                             "DMA DRAM READ 0 ARRAY IN 0 32 0", "ARRAY IS 32 96 REUSE",
                             "DMA ARRAY OUT 0 DRAM WRITE 0 96 0", "DRAM 0 replacement_output.bin 3072 384"]
        (root / f"{mode}.txt").write_text("\n".join(instructions) + "\n", encoding="ascii")
    cases = {
        "missing": "ARRAY IS 32 96 REUSE\n",
        "shape": "ARRAY LOAD 32 96 weight.bin 0 12288\nARRAY IS 16 192 REUSE\n",
        "overflow": "ARRAY LOAD 65 64 weight.bin 0 16640\n",
        "invalidated": "ARRAY LOAD 32 96 weight.bin 0 12288\nDRAM 1 input.bin 0 128\n"
                       "DMA DRAM READ 0 ARRAY IN 0 32 0\nARRAY IS 32 96 weight.bin 0 12288\nARRAY IS 32 96 REUSE\n",
    }
    for name, instructions in cases.items():
        (root / f"{name}.txt").write_text(instructions, encoding="ascii")
    print(root)


if __name__ == "__main__":
    main()
