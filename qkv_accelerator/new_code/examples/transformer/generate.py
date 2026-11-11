"""Export a single-head pre-norm decode block with the existing RMS convention."""
import json
import math
from pathlib import Path
import random
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def save(path, values):
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


def main():
    root = Path(__file__).resolve().parents[3] / "model/transformer_block_32_64_16"
    root.mkdir(parents=True, exist_ok=True)
    d, hidden, tokens = 32, 64, 16
    rng = random.Random(42)
    tensors = {"input": [f32(rng.uniform(-1, 1)) for _ in range(d)],
               "gamma1": [1.0] * d, "gamma2": [1.0] * d}
    for name, rows, cols in (("wq", d, d), ("wk", d, d), ("wv", d, d), ("wo", d, d),
                             ("wgate", d, hidden), ("wup", d, hidden), ("wdown", hidden, d)):
        scale = math.sqrt(3 / rows)
        tensors[name] = [f32(rng.uniform(-scale, scale)) for _ in range(rows * cols)]
    tensors["k_initial"] = [f32(rng.uniform(-1, 1)) for _ in range(tokens * d)]
    tensors["v_initial"] = [f32(rng.uniform(-1, 1)) for _ in range(tokens * d)]
    tensors["rope"] = []
    for pair in range(d // 2):
        angle = (tokens - 1) / 10000 ** (2 * pair / d)
        tensors["rope"] += [f32(math.cos(angle)), f32(math.sin(angle))]

    def linear(x, name, cols):
        out = [0.0] * cols
        for row, value in enumerate(x):
            for col in range(cols):
                out[col] = f32(out[col] + f32(value * tensors[name][row * cols + col]))
        return out

    def rms(x, gamma):
        ss = 0.0
        for value in x:
            ss = f32(ss + f32(value * value))
        denominator = f32(f32(math.sqrt(f32(ss / len(x)))) + f32(1e-5))
        return [f32(f32(a * b) / denominator) for a, b in zip(x, tensors[gamma])]

    def rope(x):
        out = []
        for i in range(0, d, 2):
            a, b, c, s = x[i], x[i + 1], tensors["rope"][i], tensors["rope"][i + 1]
            out += [f32(f32(a * c) - f32(b * s)), f32(f32(a * s) + f32(b * c))]
        return out

    stages = {}
    stages["norm1"] = rms(tensors["input"], "gamma1")
    for name in ("qraw", "kraw", "v"):
        stages[name] = linear(stages["norm1"], {"qraw": "wq", "kraw": "wk", "v": "wv"}[name], d)
    stages["q"] = rope(stages["qraw"])
    stages["k"] = rope(stages["kraw"])
    keys = tensors["k_initial"][:]
    values = tensors["v_initial"][:]
    keys[-d:] = stages["k"]
    values[-d:] = stages["v"]
    scores = []
    for token in range(tokens):
        acc = 0.0
        for channel in range(d):
            acc = f32(acc + f32(stages["q"][channel] * keys[token * d + channel]))
        scores.append(f32(acc * f32(1 / math.sqrt(d))))
    stages["scores"] = scores
    exps = [f32(math.exp(f32(x - max(scores)))) for x in scores]
    denom = 0.0
    for value in exps:
        denom = f32(denom + value)
    stages["probs"] = [f32(value / denom) for value in exps]
    context = [0.0] * d
    for token in range(tokens):
        for channel in range(d):
            context[channel] = f32(context[channel] + f32(stages["probs"][token] * values[token * d + channel]))
    stages["context"] = context
    stages["projection"] = linear(context, "wo", d)
    stages["residual1"] = [f32(a + b) for a, b in zip(tensors["input"], stages["projection"])]
    stages["norm2"] = rms(stages["residual1"], "gamma2")
    stages["gate"] = linear(stages["norm2"], "wgate", hidden)
    stages["up"] = linear(stages["norm2"], "wup", hidden)
    stages["silu"] = [f32(x / (1 + math.exp(-x))) for x in stages["gate"]]
    stages["gated"] = [f32(a * b) for a, b in zip(stages["silu"], stages["up"])]
    stages["ffn"] = linear(stages["gated"], "wdown", d)
    stages["output"] = [f32(a + b) for a, b in zip(stages["residual1"], stages["ffn"])]
    for name, data in tensors.items():
        save(root / f"{name}.bin", data)
    for name, data in stages.items():
        save(root / f"expected_{name}.bin", data)
    save(root / "expected_kcache.bin", keys)
    save(root / "expected_vcache.bin", values)
    (root / "stages.txt").write_text("\n".join(f"{name} {len(data)}" for name, data in stages.items()) + "\n", encoding="ascii")
    instructions = []
    operations = []

    def load(file, length, dst="VECTOR IN"):
        instructions.extend([f"DRAM 1 {file}.bin 0 {length * 4}", f"DMA DRAM READ 0 {dst} 0 {length} 0"])

    def store(file, length, src="VECTOR OUT", offset=0):
        instructions.extend([f"DMA {src} 0 DRAM WRITE 0 {length} 0", f"DRAM 0 {file}.bin {offset} {length * 4}"])

    def vector(mode, src, weight, name, length):
        load(src, length)
        if weight:
            load(weight, length, "VECTOR WEIGHT")
        instructions.append(f"VECTOR {mode} {length}")
        operations.append(("Vector", name))
        store("state_" + name, length)

    def project(src, weight, name, rows, cols):
        load(src, rows, "ARRAY IN")
        instructions.append(f"ARRAY IS {rows} {cols} {weight}.bin 0 {rows * cols * 4}")
        operations.append(("Array", name))
        store("state_" + name, cols, "ARRAY OUT")

    vector("RMS", "input", "gamma1", "norm1", d)
    for name, weight in (("qraw", "wq"), ("kraw", "wk")):
        project("state_norm1", weight, name, d, d)
    vector("ROPE", "state_qraw", "rope", "q", d)
    vector("ROPE", "state_kraw", "rope", "k", d)
    # Re-use live RoPE K output to update the last cache slot.
    store("kcache", d, offset=(tokens - 1) * d * 4)
    project("state_norm1", "wv", "v", d, d)
    store("vcache", d, "ARRAY OUT", (tokens - 1) * d * 4)
    load("state_q", d, "ARRAY IN")
    instructions.append(f"ARRAY QK {d} {tokens} kcache.bin 0 {tokens * d * 4}")
    operations.append(("Array", "scores"))
    store("state_scores", tokens, "ARRAY OUT")
    vector("SOFTMAX", "state_scores", None, "probs", tokens)
    load("state_probs", tokens, "ARRAY IN")
    instructions.append(f"ARRAY SV {tokens} {d} vcache.bin 0 {tokens * d * 4}")
    operations.append(("Array", "context"))
    store("state_context", d, "ARRAY OUT")
    project("state_context", "wo", "projection", d, d)
    vector("ADD", "state_projection", "input", "residual1", d)
    vector("RMS", "state_residual1", "gamma2", "norm2", d)
    project("state_norm2", "wgate", "gate", d, hidden)
    project("state_norm2", "wup", "up", d, hidden)
    vector("SILU", "state_gate", None, "silu", hidden)
    vector("MUL", "state_silu", "state_up", "gated", hidden)
    project("state_gated", "wdown", "ffn", hidden, d)
    vector("ADD", "state_ffn", "state_residual1", "output", d)
    (root / "instructions.txt").write_text("# Complete single-head decode block; intermediates spill to DRAM.\n" +
                                          "\n".join(instructions) + "\n", encoding="ascii")
    read_bytes = write_bytes = 0
    for line in instructions:
        parts = line.split()
        if parts[0] == "DRAM":
            if parts[1] == "1": read_bytes += int(parts[-1])
            else: write_bytes += int(parts[-1])
        elif parts[0] == "ARRAY": read_bytes += int(parts[-1])
    config = {"width": d, "hidden": hidden, "tokens": tokens, "heads": 1, "seed": 42,
              "rms": "x * gamma / (sqrt(mean(x*x)) + 1e-5), existing simulator convention",
              "rope": "adjacent pairs at position 15", "instructions": len(instructions),
              "dram_read_bytes": read_bytes, "dram_write_bytes": write_bytes}
    (root / "model.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (root / "traffic.txt").write_text(f"{read_bytes} {write_bytes} {len(instructions)}\n", encoding="ascii")
    (root / "operations.txt").write_text("\n".join(f"{unit} {name}" for unit, name in operations) + "\n", encoding="ascii")
    print(f"Exported Transformer block with {len(stages)} stages and {len(instructions)} instructions")


if __name__ == "__main__":
    main()
