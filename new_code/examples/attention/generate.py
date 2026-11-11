"""Export single-query scaled dot-product attention for the Core simulator."""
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
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 2048 or not 1 <= args.head_dim <= 2048:
        parser.error("Tokens and head dimension must be in [1,2048]; larger workloads need tiling support")
    folder = (args.output or (Path(__file__).resolve().parents[3]
              / f"model/transformer_attention_{args.tokens}_{args.head_dim}")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {"queries": 1, "heads": 1, "tokens": args.tokens, "head_dim": args.head_dim, "seed": 42,
              "mask": "none_all_cached_tokens_valid", "dtype": "float32"}
    manifest = folder / "model.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing attention configuration differs; choose another directory")
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    tokens, dim = config["tokens"], config["head_dim"]
    rng = random.Random(config["seed"])
    q = [f32(rng.uniform(-1, 1)) for _ in range(dim)]
    k = [f32(rng.uniform(-1, 1)) for _ in range(tokens * dim)]
    v = [f32(rng.uniform(-1, 1)) for _ in range(tokens * dim)]
    scores = []
    scale = f32(1 / math.sqrt(dim))
    for token in range(tokens):
        acc = 0.0
        for channel in range(dim):
            acc = f32(acc + f32(q[channel] * k[token * dim + channel]))
        scores.append(f32(acc * scale))
    maximum = max(scores)
    exps = [f32(math.exp(f32(score - maximum))) for score in scores]
    denom = 0.0
    for value in exps:
        denom = f32(denom + value)
    probs = [f32(value / denom) for value in exps]
    context = [0.0] * dim
    for token in range(tokens):
        for channel in range(dim):
            context[channel] = f32(context[channel] + f32(probs[token] * v[token * dim + channel]))
    for name, values in (("q", q), ("k", k), ("v", v), ("expected_scores", scores),
                         ("expected_probs", probs), ("expected", context)):
        save(folder / f"{name}.bin", values)
    (folder / "config.txt").write_text(f"{tokens} {dim}\n", encoding="ascii")
    instructions = [
        f"# One query attending to {tokens} valid cached tokens, head dimension {dim}.",
        "# QKV projections, RoPE, residual, normalization and MLP are outside this workload.",
        f"DRAM 1 q.bin 0 {dim * 4}",
        f"DMA DRAM READ 0 ARRAY IN 0 {dim} 0",
        f"ARRAY QK {dim} {tokens} k.bin 0 {tokens * dim * 4}",
        f"DMA ARRAY OUT 0 VECTOR IN 0 {tokens} 0",
        f"VECTOR SOFTMAX {tokens}",
        f"DMA VECTOR OUT 0 ARRAY IN 0 {tokens} 0",
        f"ARRAY SV {tokens} {dim} v.bin 0 {tokens * dim * 4}",
        f"DMA ARRAY OUT 0 DRAM WRITE 0 {dim} 0",
        f"DRAM 0 output.bin 0 {dim * 4}",
    ]
    (folder / "instructions.txt").write_text("\n".join(instructions) + "\n", encoding="ascii")
    print(f"Generated attention: Q[1,{dim}], K/V[{tokens},{dim}], context[1,{dim}]")


if __name__ == "__main__":
    main()
