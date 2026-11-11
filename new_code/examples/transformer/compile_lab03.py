"""Compile a trained Lab03 StoryTransformerLM to single-core FP32 prefill."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from generate_full import Builder, emit_layers, save


class Lab03Builder(Builder):
    def __init__(self, root):
        super().__init__(root)
        self.weights = {}
        self.aliases = {}

    def project_batch(self, src, weight, dst, rows, cols, seq, start):
        # Keep all input rows in each tile; splitting output columns requires
        # concatenation only and preserves the original accumulation order.
        canonical = self.aliases.get(weight, weight)
        matrix = self.weights[canonical]
        self.alloc(dst, seq * cols)
        tile_width = 4096 // rows
        for first in range(0, cols, tile_width):
            size = min(tile_width, cols - first)
            tile = f"{canonical}_tile{first}"
            if tile not in self.constants:
                self.constant(tile, matrix[:, first:first + size].reshape(-1).tolist())
            partial = f"{dst}_tile{first}"
            super().project_batch(src, tile, partial, rows, size, seq, start)
            for t in range(start, seq):
                if weight == "lm_head" and "output_bias" in self.constants:
                    self.vector("ADD", partial, "output_bias", dst,
                                t * size, first, t * cols + first, size)
                else:
                    self.copy(partial, dst, t * size, t * cols + first, size)


def compile_model(root, model, config, tokens, checkpoint):
    import torch

    b = Lab03Builder(root)
    width, heads, depth = (config[key] for key in ("d_model", "n_heads", "n_layers"))
    hidden, vocab = config["d_ff"], config["vocab_size"]
    seq, dim = len(tokens), width // heads
    if max(width, hidden, seq) > 2048:
        raise ValueError("Lab03 prefill vectors exceed the simulator limit")

    embedding = model.vocabulary_weight().contiguous()
    b.constant("embedding", embedding.reshape(-1).tolist())
    b.weights["lm_head"] = embedding.T
    if model.output_bias is not None:
        b.constant("output_bias", model.output_bias.tolist())
    b.constant("final_gamma", model.final_norm.weight.tolist())
    for t in range(seq):
        attention = model.blocks[0].attn
        b.constant(f"rope{t}", torch.stack((attention.rope_cos[t, ::2],
                                          attention.rope_sin[t, ::2]), dim=1).flatten().tolist())
    for i, block in enumerate(model.blocks):
        for name, linear in (("wqkv", block.attn.qkv), ("wo", block.attn.out_proj),
                             ("wg", block.ffn.gate), ("wu", block.ffn.up), ("wd", block.ffn.down)):
            b.weights[f"block{i}_{name}"] = linear.weight.T
    for i in range(depth):
        physical = i % len(model.blocks)
        block = model.blocks[physical]
        for name in ("wqkv", "wo", "wg", "wu", "wd"):
            b.aliases[f"l{i}_{name}"] = f"block{physical}_{name}"
        b.constant(f"l{i}_attn_gamma", block.attn_norm.weight.tolist())
        b.constant(f"l{i}_ffn_gamma", block.ffn_norm.weight.tolist())
        if model.step_embedding is not None:
            b.constant(f"l{i}_step", model.step_embedding[i].tolist())
    b.alloc("embedding_out", seq * width)
    for position, token in enumerate(tokens):
        b.copy("embedding", "embedding_out", token * width, position * width, width)
    emit_layers(b, 0, seq, width, hidden, heads, depth, vocab,
                step_embeddings=model.step_embedding is not None, output_softmax=False)

    # Baseline uses explicit fetch-and-compute instructions. LOAD/REUSE is
    # used only as an intermediate representation by the common emitter.
    program, bank = [], None
    for line in b.instructions:
        fields = line.split()
        if fields[:2] == ["ARRAY", "LOAD"]:
            bank = fields[4:]
        elif fields[0] == "ARRAY" and fields[-1] == "REUSE":
            program.append(" ".join(fields[:-1] + bank))
        else:
            program.append(line)
    (root / "baseline.txt").write_text("\n".join(program) + "\n", encoding="ascii")
    (root / "graph.txt").write_text("\n".join(b.graph) + "\n", encoding="ascii")
    for filename, entries in (("tensors.txt", b.constants), ("outputs.txt", b.outputs)):
        (root / filename).write_text("".join(f"{k} {n}\n" for k, n in entries.items()), encoding="ascii")
    for name in b.outputs:
        save(root / f"expected_{name}.bin", b.data[name])

    # Hooks fire in forward execution order, including shared block calls.
    blocks = []
    hooks = [block.register_forward_hook(lambda _m, _i, output: blocks.append(output))
             for block in model.blocks]
    try:
        logits = model(torch.tensor([tokens]))
    finally:
        for hook in hooks:
            hook.remove()
    references = {f"l{i}_output": value for i, value in enumerate(blocks)}
    references["logits"] = logits
    for name, value in references.items():
        save(root / f"pytorch_{name}.bin", value.flatten().tolist())
    (root / "lab03_reference.txt").write_text("\n".join(references) + "\n", encoding="ascii")
    (root / "model.json").write_text(json.dumps({
        "architecture": "lab03_story_transformer", "tokens": tokens, "layers": depth,
        "unique_blocks": len(model.blocks), "heads": heads, "head_dim": dim,
        "width": width, "hidden": hidden, "vocab": vocab,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="ascii")
    print(f"Compiled Lab03: {depth} steps, {len(model.blocks)} unique blocks, {len(program)} instructions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[17, 42])
    args = parser.parse_args()
    import torch

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.lab_model_dir.resolve()))
    from transformer import build_model

    checkpoint = args.lab_model_dir / "final_model.pth"
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = data["config"]
    if (config.get("position_type", "rope"), config.get("norm_type", "rmsnorm"),
            config.get("ffn_type", "swiglu")) != ("rope", "rmsnorm", "swiglu"):
        parser.error("This adapter requires RoPE, RMSNorm and SwiGLU")
    if len(args.tokens) > config["max_len"] or any(
        t == config["pad_id"] or not 0 <= t < config["vocab_size"] for t in args.tokens
    ):
        parser.error("Use valid non-padding token IDs within the checkpoint's context length")
    torch.set_num_threads(1)
    model = build_model(config).float().eval()
    model.load_state_dict(data["model_state_dict"], strict=True)
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lab03-", dir=args.output.parent) as temp:
        root = Path(temp) / args.output.name
        root.mkdir()
        with torch.inference_mode():
            compile_model(root, model, config, args.tokens, checkpoint)
        root.rename(args.output)


if __name__ == "__main__":
    main()
