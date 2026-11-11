"""Compile a complete decoder Transformer, with optional bounded projection tiling."""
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
    def __init__(self, root, mixed_bf16=False, tiled_projections=False):
        self.root = root
        self.mixed_bf16 = mixed_bf16
        self.tiled_projections = tiled_projections
        self.constants, self.outputs, self.data = {}, {}, {}
        self.graph, self.instructions = [], []
        self.fusions = []
        self.elided = set()
        self.runtime_inputs = set()

    def constant(self, name, values):
        self.constants[name] = len(values)
        self.data[name] = values
        save(self.root / f"{name}.bin", values)

    def alloc(self, name, length):
        if name not in self.outputs:
            self.outputs[name] = length
            self.data[name] = [0.0] * length
        elif length > self.outputs[name]:
            self.data[name].extend([0.0] * (length - self.outputs[name]))
            self.outputs[name] = length
        return name

    def path(self, name):
        return name if name in self.constants and name not in self.runtime_inputs else "state_" + name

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

    def project_batch(self, src, weight, dst, rows, cols, seq, start):
        self.alloc(dst, seq * cols)
        low = self.mixed_bf16 and weight != "lm_head"
        weight_path = f"{weight}.bf16.bin" if low else f"{weight}.bin"
        if low:
            packed = [bf16_bits(value) for value in self.data[weight]]
            (self.root / weight_path).write_bytes(struct.pack("<" + "H" * len(packed), *packed))
        if not self.tiled_projections:
            self.instructions.append(f"ARRAY {'LOAD_BF16' if low else 'LOAD'} {rows} {cols} {weight_path} 0 {rows * cols * (2 if low else 4)}")
        for token in range(start, seq):
            self.record("LINEAR_BF16" if low else "LINEAR", src, weight, dst, token * rows, token * cols, rows, cols)
            out = [0.0] * cols
            for row in range(rows):
                for col in range(cols):
                    x, w = self.data[src][token * rows + row], self.data[weight][row * cols + col]
                    if low: x, w = bf16(x), bf16(w)
                    out[col] = f32(out[col] + f32(x * w))
            self.data[dst][token * cols:(token + 1) * cols] = out
            self.read(src, token * rows, rows, "ARRAY IN")
            operand = f"{weight_path} 0 {rows * cols * 4}" if self.tiled_projections else "REUSE"
            self.instructions.append(f"ARRAY {'IS_BF16' if low else 'IS'} {rows} {cols} {operand}")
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


def emit_layers(b, start, seq, width, hidden, heads, depth, vocab, *, step_embeddings=False, output_softmax=True):
    dim = width // heads
    current = "embedding_out"
    for layer in range(depth):
        prefix = f"l{layer}_"
        if step_embeddings:
            stepped = b.alloc(prefix + "step_input", seq * width)
            for t in range(start, seq):
                b.vector("ADD", current, prefix + "step", stepped, t * width, 0, t * width, width)
            current = stepped
        norm = b.alloc(prefix + "norm1", seq * width)
        for t in range(start, seq): b.vector("RMS_NORM", current, prefix + "attn_gamma", norm, t * width, 0, t * width, width)
        qkv = prefix + "qkv"
        b.project_batch(norm, prefix + "wqkv", qkv, width, 3 * width, seq, start)
        concat = b.alloc(prefix + "concat", seq * width)
        for head in range(heads):
            q, k, v = (b.alloc(prefix + f"{name}h{head}", seq * dim) for name in ("q", "k", "v"))
            for t in range(start, seq):
                for part, dst in ((0, q), (1, k), (2, v)):
                    b.copy(qkv, dst, t * 3 * width + part * width + head * dim, t * dim, dim)
                    if part < 2: b.vector("ROPE", dst, f"rope{t}", dst, t * dim, 0, t * dim, dim)
            for t in range(start, seq):
                base = prefix + f"h{head}t{t}_"
                b.attention(q, k, v, base + "score", base + "prob", base + "context", t, dim)
                b.copy(base + "context", concat, 0, t * width + head * dim, dim)
        proj = prefix + "projection"
        b.project_batch(concat, prefix + "wo", proj, width, width, seq, start)
        residual = b.alloc(prefix + "residual", seq * width)
        norm2 = b.alloc(prefix + "norm2", seq * width)
        for t in range(start, seq):
            b.vector("ADD", proj, current, residual, t * width, t * width, t * width, width)
            b.vector("RMS_NORM", residual, prefix + "ffn_gamma", norm2, t * width, 0, t * width, width)
        gate, up = prefix + "gate", prefix + "up"
        b.project_batch(norm2, prefix + "wg", gate, width, hidden, seq, start)
        b.project_batch(norm2, prefix + "wu", up, width, hidden, seq, start)
        silu, gated = b.alloc(prefix + "silu", seq * hidden), b.alloc(prefix + "gated", seq * hidden)
        for t in range(start, seq):
            b.swiglu(gate, up, silu, gated, t * hidden, hidden)
        down = prefix + "down"
        b.project_batch(gated, prefix + "wd", down, hidden, width, seq, start)
        current = b.alloc(prefix + "output", seq * width)
        for t in range(start, seq): b.vector("ADD", down, residual, current, t * width, t * width, t * width, width)
    final = b.alloc("final_norm", seq * width)
    for t in range(start, seq): b.vector("RMS_NORM", current, "final_gamma", final, t * width, 0, t * width, width)
    b.project_batch(final, "lm_head", "logits", width, vocab, seq, start)
    if output_softmax:
        b.alloc("next_probs", vocab)
        b.vector("SOFTMAX", "logits", None, "next_probs", (seq - 1) * vocab, 0, 0, vocab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", action="store_true", help="BF16 projections, FP32 accumulation; FP32 attention and LM head")
    parser.add_argument("--tiled-projections", action="store_true", help="FP32 QKV runner: stream projection rows through the bounded 16 KiB bank")
    parser.add_argument("--output", type=Path, help="New directory for the compiled model")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64, help="SwiGLU intermediate width")
    parser.add_argument("--vocab", type=int, default=32)
    parser.add_argument("--tokens", type=int, nargs="+", default=[3, 7, 2, 11])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generate", type=int, help="Number of greedy output tokens (FP32 baseline)")
    parser.add_argument("--weights-dir", type=Path, help="Directory of row-major little-endian FP32 parameter tensors")
    args = parser.parse_args()
    width, hidden, heads, depth, vocab = args.width, args.hidden, args.heads, args.layers, args.vocab
    token_ids = args.tokens
    seq = len(token_ids)
    if args.generate is not None and (args.generate < 1 or args.bf16):
        parser.error("--generate requires a positive count and FP32")
    if min(width, hidden, heads, depth, vocab) <= 0:
        parser.error("Model dimensions must be positive")
    if width % heads or (width // heads) % 2:
        parser.error("Width must divide evenly into heads with an even head dimension for RoPE")
    if any(t < 0 or t >= vocab for t in token_ids):
        parser.error("Token IDs must be within the vocabulary")
    total_positions = seq + (args.generate or 1) - 1
    if max(total_positions, width, hidden, vocab) > 2048:
        parser.error("A vector operation would exceed the 2048-element limit")
    projection_bytes = 2 if args.bf16 else 4
    if args.tiled_projections and (args.bf16 or args.generate):
        parser.error("--tiled-projections supports FP32 prefill only")
    if args.tiled_projections and (max(3 * width, hidden, vocab, seq) > 1024 or seq * (width // heads) > 4096):
        parser.error("Tiled models require 4 KiB Array scratch and attention matrices within 16 KiB")
    if not args.tiled_projections and max(width * max(3 * width, hidden) * projection_bytes, width * vocab * 4) > 16384:
        parser.error("A projection exceeds the 16 KiB weight bank; this compiler does not tile weights")
    dim = width // heads
    default = (width, hidden, heads, depth, vocab, token_ids, args.seed) == (32, 64, 4, 2, 32, [3, 7, 2, 11], 42)
    if (not default or args.generate or args.weights_dir or args.tiled_projections) and args.output is None:
        parser.error("Use --output for a custom model or generation bundle")
    root = args.output or Path(__file__).resolve().parents[3] / ("model/full_transformer_2l_4h_32d_bf16" if args.bf16 else "model/full_transformer_2l_4h_32d")
    root.mkdir(parents=True, exist_ok=args.output is None)
    rng = random.Random(args.seed)
    b = Builder(root, args.bf16, args.tiled_projections)
    if args.tiled_projections:
        (root / "tiled_projections.txt").write_text("16 KiB bank; 4 KiB input/output scratch; FP32 prefill\n")
    def parameter(name, defaults):
        values = defaults
        if args.weights_dir:
            raw = (args.weights_dir / f"{name}.bin").read_bytes()
            if len(raw) != len(defaults) * 4:
                raise ValueError(f"{name}: expected {len(defaults)} FP32 values")
            values = struct.unpack(f"<{len(defaults)}f", raw)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{name}: nonfinite parameter")
        b.constant(name, values)

    parameter("embedding", [f32(rng.uniform(-1, 1)) for _ in range(vocab * width)])
    for token in range(total_positions):
        angles = [token / 10000 ** (2 * pair / dim) for pair in range(dim // 2)]
        b.constant(f"rope{token}", [f32(value) for angle in angles for value in (math.cos(angle), math.sin(angle))])
    for layer in range(depth):
        prefix = f"l{layer}_"
        parameter(prefix + "attn_gamma", [1.0] * width)
        parameter(prefix + "ffn_gamma", [1.0] * width)
        for suffix, rows, cols in (("wqkv", width, 3 * width), ("wo", width, width),
                                   ("wg", width, hidden), ("wu", width, hidden), ("wd", hidden, width)):
            scale = math.sqrt(3 / rows)
            parameter(prefix + suffix, [f32(rng.uniform(-scale, scale)) for _ in range(rows * cols)])
    parameter("final_gamma", [1.0] * width)
    parameter("lm_head", [f32(rng.uniform(-math.sqrt(3 / width), math.sqrt(3 / width))) for _ in range(width * vocab)])
    phase_ends = []
    reference_tokens = []
    for step in range(args.generate or 1):
        start = 0 if step == 0 else len(token_ids) + step - 1
        end = len(token_ids) + step
        b.alloc("embedding_out", end * width)
        if step == 0:
            for position, token in enumerate(token_ids):
                b.copy("embedding", "embedding_out", token * width, position * width, width)
        else:
            token = reference_tokens[-1]
            source = f"decode_input_{step}"
            b.constant(source, b.data["embedding"][token * width:(token + 1) * width])
            b.runtime_inputs.add(source)
            b.copy(source, "embedding_out", 0, start * width, width)
        emit_layers(b, start, end, width, hidden, heads, depth, vocab)
        logits = b.data["logits"][(end - 1) * vocab:end * vocab]
        reference_tokens.append(max(range(vocab), key=logits.__getitem__))
        phase_ends.append(len(b.instructions))
    for name in b.outputs: save(root / f"expected_{name}.bin", b.data[name])
    for filename, values in (("tensors.txt", b.constants), ("outputs.txt", b.outputs)):
        (root / filename).write_text("\n".join(f"{name} {length}" for name, length in values.items()) + "\n", encoding="ascii")
    (root / "graph.txt").write_text("\n".join(b.graph) + "\n", encoding="ascii")
    (root / "instructions.txt").write_text(f"# Complete {depth}-layer causal decoder forward pass.\n" + "\n".join(b.instructions) + "\n", encoding="ascii")
    baseline, begin = [], 0
    for step, end in enumerate(phase_ends):
        phase, bank = [], None
        for line in b.instructions[begin:end]:
            parts = line.split()
            if parts[0] == "ARRAY" and parts[1] in ("LOAD", "LOAD_BF16"):
                bank = parts[4:]
            elif parts[0] == "ARRAY" and parts[-1] == "REUSE":
                phase.append(" ".join(parts[:-1] + bank))
            else:
                phase.append(line)
        baseline.extend(phase)
        if args.generate:
            (root / f"baseline_phase_{step}.txt").write_text("\n".join(phase) + "\n", encoding="ascii")
        begin = end
    if args.generate:
        (root / "generation.txt").write_text(f"{args.generate}\n", encoding="ascii")
    (root / "baseline.txt").write_text("\n".join(baseline) + "\n", encoding="ascii")
    fused = list(b.instructions)
    for start, end, replacement in reversed(b.fusions):
        fused[start:end] = replacement
    (root / "fused.txt").write_text("\n".join(fused) + "\n", encoding="ascii")
    (root / "fused_elided.txt").write_text("\n".join(sorted(b.elided)) + "\n", encoding="ascii")
    config = dict(layers=depth, heads=heads, width=width, hidden=hidden, vocab=vocab, tokens=token_ids,
                  tiled_projections=args.tiled_projections,
                  parameter_count=depth * (4 * width * width + 3 * width * hidden + 2 * width) + 2 * width * vocab + width,
                  seed=args.seed, dtype="float32", rms_epsilon=1e-5, rope="adjacent pairs",
                  resident_bank_elements=4096, resident_bank_bytes=16384, mixed_bf16=args.bf16,
                  bf16_projections="QKV, attention output, FFN gate/up/down" if args.bf16 else "none",
                  weight_source="external_fp32" if args.weights_dir else "synthetic",
                  trained=None if args.weights_dir else False, instructions=len(b.instructions),
                  graph_operations=len(b.graph), checked_tensors=len(b.outputs))
    if args.generate:
        config.update(generated_token_count=args.generate, reference_generated_tokens=reference_tokens)
    config.update(fused_instructions=len(fused), silu_mul_fusions=len(b.fusions),
                  fused_checked_tensors=len(b.outputs) - len(b.elided))
    (root / "model.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    print(f"Exported full Transformer: {len(b.graph)} operations, {len(b.instructions)} instructions, {len(b.outputs)} checked tensors")


if __name__ == "__main__":
    main()
