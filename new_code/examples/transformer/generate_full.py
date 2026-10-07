"""Compile a tiny complete decoder-only Transformer forward graph to Core instructions."""
import json
import math
from pathlib import Path
import random
import struct
import argparse


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_bits(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if bits & 0x7fffffff > 0x7f800000:
        return (bits >> 16) | 0x40
    upper, lower = bits >> 16, bits & 0xffff
    if lower > 0x8000 or (lower == 0x8000 and upper & 1):
        upper = (upper + 1) & 0xffff
    return upper


def bf16(x):
    return struct.unpack("<f", struct.pack("<I", bf16_bits(x) << 16))[0]


def save(path, values):
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


class Builder:
    def __init__(self, root, mixed_bf16=False):
        self.root = root
        self.mixed_bf16 = mixed_bf16
        self.constants, self.outputs, self.data = {}, {}, {}
        self.graph, self.instructions = [], []
        self.fusions = []
        self.elided = set()

    def constant(self, name, values):
        self.constants[name] = len(values)
        self.data[name] = values
        save(self.root / f"{name}.bin", values)

    def alloc(self, name, length):
        if name not in self.outputs:
            self.outputs[name] = length
            self.data[name] = [0.0] * length
        return name

    def path(self, name):
        return name if name in self.constants else "state_" + name

    def read(self, name, offset, length, dst):
        self.instructions += [f"DRAM 1 {self.path(name)}.bin {offset * 4} {length * 4}",
                              f"DMA DRAM READ 0 {dst} 0 {length} 0"]

    def write(self, name, offset, length, src):
        self.instructions += [f"DMA {src} 0 DRAM WRITE 0 {length} 0",
                              f"DRAM 0 {self.path(name)}.bin {offset * 4} {length * 4}"]

    def record(self, op, a, b, dst, *args):
        self.graph.append(" ".join(map(str, (op, a, b, dst, *args))))

    def copy(self, src, dst, src_offset, dst_offset, length):
        self.data[dst][dst_offset:dst_offset + length] = self.data[src][src_offset:src_offset + length]
        self.record("COPY", src, "-", dst, src_offset, dst_offset, length)
        self.read(src, src_offset, length, "DMA K_BUFFER")
        self.write(dst, dst_offset, length, "DMA K_BUFFER")

    def project_batch(self, src, weight, dst, rows, cols, seq):
        self.alloc(dst, seq * cols)
        low = self.mixed_bf16 and weight != "lm_head"
        weight_path = f"{weight}.bf16.bin" if low else f"{weight}.bin"
        if low:
            packed = [bf16_bits(value) for value in self.data[weight]]
            (self.root / weight_path).write_bytes(struct.pack("<" + "H" * len(packed), *packed))
        self.instructions.append(f"ARRAY {'LOAD_BF16' if low else 'LOAD'} {rows} {cols} {weight_path} 0 {rows * cols * (2 if low else 4)}")
        for token in range(seq):
            self.record("LINEAR_BF16" if low else "LINEAR", src, weight, dst, token * rows, token * cols, rows, cols)
            out = [0.0] * cols
            for row in range(rows):
                for col in range(cols):
                    x, w = self.data[src][token * rows + row], self.data[weight][row * cols + col]
                    if low: x, w = bf16(x), bf16(w)
                    out[col] = f32(out[col] + f32(x * w))
            self.data[dst][token * cols:(token + 1) * cols] = out
            self.read(src, token * rows, rows, "ARRAY IN")
            self.instructions.append(f"ARRAY {'IS_BF16' if low else 'IS'} {rows} {cols} REUSE")
            self.write(dst, token * cols, cols, "ARRAY OUT")

    def vector(self, op, a, b, dst, ao, bo, do, length):
        self.record(op, a, b or "-", dst, ao, bo, do, length)
        x = self.data[a][ao:ao + length]
        w = self.data[b][bo:bo + length] if b else None
        if op == "RMS_NORM":
            total = 0.0
            for value in x: total = f32(total + f32(value * value))
            denom = f32(math.sqrt(f32(f32(total / length) + f32(1e-5))))
            out = [f32(f32(value * scale) / denom) for value, scale in zip(x, w)]
        elif op == "ROPE":
            out = []
            for i in range(0, length, 2):
                out += [f32(f32(x[i] * w[i]) - f32(x[i + 1] * w[i + 1])),
                        f32(f32(x[i] * w[i + 1]) + f32(x[i + 1] * w[i]))]
        elif op == "SOFTMAX":
            maximum = max(x)
            exps = [f32(math.exp(f32(value - maximum))) for value in x]
            total = 0.0
            for value in exps: total = f32(total + value)
            out = [f32(value / total) for value in exps]
        elif op == "SILU":
            out = []
            for value in x:
                ex = f32(math.exp(-value if value >= 0 else value))
                sigmoid = f32(1 / f32(1 + ex)) if value >= 0 else f32(ex / f32(1 + ex))
                out.append(f32(value * sigmoid))
        elif op == "ADD": out = [f32(u + v) for u, v in zip(x, w)]
        elif op == "MUL": out = [f32(u * v) for u, v in zip(x, w)]
        else: raise ValueError(op)
        self.data[dst][do:do + length] = out
        self.read(a, ao, length, "VECTOR IN")
        if b: self.read(b, bo, length, "VECTOR WEIGHT")
        self.instructions.append(f"VECTOR {op} {length}")
        self.write(dst, do, length, "VECTOR OUT")

    def swiglu(self, gate, up, silu, gated, offset, length):
        start = len(self.instructions)
        # Keep the independent unfused graph/reference and original instruction modes.
        self.vector("SILU", gate, None, silu, offset, 0, offset, length)
        self.vector("MUL", silu, up, gated, offset, offset, offset, length)
        end = len(self.instructions)
        self.read(gate, offset, length, "VECTOR IN")
        self.read(up, offset, length, "VECTOR WEIGHT")
        self.instructions.append(f"VECTOR SILU_MUL {length}")
        self.write(gated, offset, length, "VECTOR OUT")
        replacement = self.instructions[end:]
        del self.instructions[end:]
        self.fusions.append((start, end, replacement))
        self.elided.add(silu)

    def attention(self, q, k, v, score, prob, ctx, token, head_dim):
        visible = token + 1
        for name in (score, prob): self.alloc(name, visible)
        self.alloc(ctx, head_dim)
        self.record("QK", q, k, score, token * head_dim, visible, head_dim)
        scale = f32(1 / math.sqrt(head_dim))
        for t in range(visible):
            acc = 0.0
            for c in range(head_dim): acc = f32(acc + f32(self.data[q][token * head_dim + c] * self.data[k][t * head_dim + c]))
            self.data[score][t] = f32(acc * scale)
        self.read(q, token * head_dim, head_dim, "ARRAY IN")
        self.instructions.append(f"ARRAY QK {head_dim} {visible} {self.path(k)}.bin 0 {visible * head_dim * 4}")
        self.write(score, 0, visible, "ARRAY OUT")
        self.vector("SOFTMAX", score, None, prob, 0, 0, 0, visible)
        self.record("SV", prob, v, ctx, visible, head_dim)
        for t in range(visible):
            for c in range(head_dim): self.data[ctx][c] = f32(self.data[ctx][c] + f32(self.data[prob][t] * self.data[v][t * head_dim + c]))
        self.read(prob, 0, visible, "ARRAY IN")
        self.instructions.append(f"ARRAY SV {visible} {head_dim} {self.path(v)}.bin 0 {visible * head_dim * 4}")
        self.write(ctx, 0, head_dim, "ARRAY OUT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", action="store_true", help="BF16 projections, FP32 accumulation; FP32 attention and LM head")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3] / ("model/full_transformer_2l_4h_32d_bf16" if args.bf16 else "model/full_transformer_2l_4h_32d")
    root.mkdir(parents=True, exist_ok=True)
    seq, width, hidden, heads, depth, vocab = 4, 32, 64, 4, 2, 32
    dim, token_ids = width // heads, [3, 7, 2, 11]
    rng = random.Random(42)
    b = Builder(root, args.bf16)
    b.constant("embedding", [f32(rng.uniform(-1, 1)) for _ in range(vocab * width)])
    b.constant("gamma", [1.0] * width)
    for token in range(seq):
        angles = [token / 10000 ** (2 * pair / dim) for pair in range(dim // 2)]
        b.constant(f"rope{token}", [f32(value) for angle in angles for value in (math.cos(angle), math.sin(angle))])
    b.alloc("embedding_out", seq * width)
    for position, token in enumerate(token_ids): b.copy("embedding", "embedding_out", token * width, position * width, width)
    current = "embedding_out"
    for layer in range(depth):
        prefix = f"l{layer}_"
        for suffix, rows, cols in (("wqkv", width, 3 * width), ("wo", width, width),
                                   ("wg", width, hidden), ("wu", width, hidden), ("wd", hidden, width)):
            scale = math.sqrt(3 / rows)
            b.constant(prefix + suffix, [f32(rng.uniform(-scale, scale)) for _ in range(rows * cols)])
        norm = b.alloc(prefix + "norm1", seq * width)
        for t in range(seq): b.vector("RMS_NORM", current, "gamma", norm, t * width, 0, t * width, width)
        qkv = prefix + "qkv"
        b.project_batch(norm, prefix + "wqkv", qkv, width, 3 * width, seq)
        concat = b.alloc(prefix + "concat", seq * width)
        for head in range(heads):
            q, k, v = (b.alloc(prefix + f"{name}h{head}", seq * dim) for name in ("q", "k", "v"))
            for t in range(seq):
                for part, dst in ((0, q), (1, k), (2, v)):
                    b.copy(qkv, dst, t * 3 * width + part * width + head * dim, t * dim, dim)
                    if part < 2: b.vector("ROPE", dst, f"rope{t}", dst, t * dim, 0, t * dim, dim)
            for t in range(seq):
                base = prefix + f"h{head}t{t}_"
                b.attention(q, k, v, base + "score", base + "prob", base + "context", t, dim)
                b.copy(base + "context", concat, 0, t * width + head * dim, dim)
        proj = prefix + "projection"
        b.project_batch(concat, prefix + "wo", proj, width, width, seq)
        residual = b.alloc(prefix + "residual", seq * width)
        norm2 = b.alloc(prefix + "norm2", seq * width)
        for t in range(seq):
            b.vector("ADD", proj, current, residual, t * width, t * width, t * width, width)
            b.vector("RMS_NORM", residual, "gamma", norm2, t * width, 0, t * width, width)
        gate, up = prefix + "gate", prefix + "up"
        b.project_batch(norm2, prefix + "wg", gate, width, hidden, seq)
        b.project_batch(norm2, prefix + "wu", up, width, hidden, seq)
        silu, gated = b.alloc(prefix + "silu", seq * hidden), b.alloc(prefix + "gated", seq * hidden)
        for t in range(seq):
            b.swiglu(gate, up, silu, gated, t * hidden, hidden)
        down = prefix + "down"
        b.project_batch(gated, prefix + "wd", down, hidden, width, seq)
        current = b.alloc(prefix + "output", seq * width)
        for t in range(seq): b.vector("ADD", down, residual, current, t * width, t * width, t * width, width)
    final = b.alloc("final_norm", seq * width)
    for t in range(seq): b.vector("RMS_NORM", current, "gamma", final, t * width, 0, t * width, width)
    b.constant("lm_head", [f32(rng.uniform(-math.sqrt(3 / width), math.sqrt(3 / width))) for _ in range(width * vocab)])
    b.project_batch(final, "lm_head", "logits", width, vocab, seq)
    b.alloc("next_probs", vocab)
    b.vector("SOFTMAX", "logits", None, "next_probs", (seq - 1) * vocab, 0, 0, vocab)
    for name in b.outputs: save(root / f"expected_{name}.bin", b.data[name])
    for filename, values in (("tensors.txt", b.constants), ("outputs.txt", b.outputs)):
        (root / filename).write_text("\n".join(f"{name} {length}" for name, length in values.items()) + "\n", encoding="ascii")
    (root / "graph.txt").write_text("\n".join(b.graph) + "\n", encoding="ascii")
    (root / "instructions.txt").write_text("# Complete 2-layer causal decoder forward pass.\n" + "\n".join(b.instructions) + "\n", encoding="ascii")
    baseline, bank = [], None
    for line in b.instructions:
        parts = line.split()
        if parts[0] == "ARRAY" and parts[1] in ("LOAD", "LOAD_BF16"):
            bank = parts[4:]
        elif parts[0] == "ARRAY" and parts[-1] == "REUSE":
            baseline.append(" ".join(parts[:-1] + bank))
        else:
            baseline.append(line)
    (root / "baseline.txt").write_text("\n".join(baseline) + "\n", encoding="ascii")
    fused = list(b.instructions)
    for start, end, replacement in reversed(b.fusions):
        fused[start:end] = replacement
    (root / "fused.txt").write_text("\n".join(fused) + "\n", encoding="ascii")
    (root / "fused_elided.txt").write_text("\n".join(sorted(b.elided)) + "\n", encoding="ascii")
    config = dict(layers=depth, heads=heads, width=width, hidden=hidden, vocab=vocab, tokens=token_ids,
                  seed=42, dtype="float32", rms_epsilon=1e-5, rope="adjacent pairs",
                  resident_bank_elements=4096, resident_bank_bytes=16384, mixed_bf16=args.bf16,
                  bf16_projections="QKV, attention output, FFN gate/up/down" if args.bf16 else "none",
                  trained=False, instructions=len(b.instructions),
                  graph_operations=len(b.graph), checked_tensors=len(b.outputs))
    config.update(fused_instructions=len(fused), silu_mul_fusions=len(b.fusions),
                  fused_checked_tensors=len(b.outputs) - len(b.elided))
    (root / "model.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    print(f"Exported full Transformer: {len(b.graph)} operations, {len(b.instructions)} instructions, {len(b.outputs)} checked tensors")


if __name__ == "__main__":
    main()
