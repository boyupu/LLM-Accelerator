"""Compare fused FP32 versus packed BF16 projections with independent references."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys


def load(path):
    data = path.read_bytes()
    if not data or len(data) % 4:
        raise ValueError(f"Invalid FP32 tensor: {path}")
    values = struct.unpack("<" + "f" * (len(data) // 4), data)
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Nonfinite tensor: {path}")
    return values


def error(a, b):
    if len(a) != len(b):
        raise ValueError("Tensor shape mismatch")
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    repo = source.parents[2]
    fp32_root = repo / "model/full_transformer_2l_4h_32d"
    bf16_root = repo / "model/full_transformer_2l_4h_32d_bf16"
    runner = repo / "new_code/build/bin/run_full_transformer"
    if not args.summarize_only:
        for options in ([], ["--bf16"]):
            subprocess.run([sys.executable, str(source / "generate_full.py"), *options], check=True)
        for mode, root in (("fused", fp32_root), ("bf16", bf16_root)):
            run = subprocess.run([str(runner), mode, str(root)], capture_output=True, text=True, timeout=120)
            (root / f"{mode}_run.log").write_text(run.stdout + run.stderr, encoding="utf-8")
            if run.returncode:
                raise RuntimeError(f"{mode} failed; see {root / (mode + '_run.log')}")
    records = {"fp32": json.loads((fp32_root / "fused_comparison.json").read_text()),
               "bf16": json.loads((bf16_root / "bf16_comparison.json").read_text())}
    if not all(record["pass"] for record in records.values()):
        raise RuntimeError("Implementation/reference check failed")
    elided = set((bf16_root / "fused_elided.txt").read_text().split())
    deviations, reference_deviations = {}, {}
    for line in (bf16_root / "outputs.txt").read_text().splitlines():
        name, _ = line.split()
        reference_deviations[name] = error(load(bf16_root / f"expected_{name}.bin"), load(fp32_root / f"expected_{name}.bin"))
        if name not in elided:
            deviations[name] = error(load(bf16_root / f"state_{name}.bin"), load(fp32_root / f"state_{name}.bin"))
    a = load(fp32_root / "fused_logits.bin")
    b = load(bf16_root / "bf16_logits.bin")
    squared_error = sum((x - y) ** 2 for x, y in zip(a, b))
    norm_a, norm_b = sum(x * x for x in a), sum(x * x for x in b)
    p, q = load(fp32_root / "state_next_probs.bin"), load(bf16_root / "state_next_probs.bin")
    if min(p) <= 0 or min(q) <= 0:
        raise ValueError("KL metric requires positive probabilities")
    last_a, last_b = a[-32:], b[-32:]
    sorted_a, sorted_b = sorted(last_a, reverse=True), sorted(last_b, reverse=True)
    quantization = {
        "max_tensor_abs_deviation_vs_fp32": max(deviations.values()),
        "worst_tensor": max(deviations, key=deviations.get),
        "per_tensor_max_abs_deviation": deviations,
        "reference_max_tensor_abs_deviation": max(reference_deviations.values()),
        "logits_max_abs_deviation": error(a, b),
        "logits_rmse": math.sqrt(squared_error / len(a)),
        "logits_relative_l2_error": math.sqrt(squared_error / norm_a),
        "logits_cosine_similarity": sum(x * y for x, y in zip(a, b)) / math.sqrt(norm_a * norm_b),
        "probabilities_max_abs_deviation": error(p, q),
        "probabilities_kl_fp32_to_bf16": sum(x * math.log(x / y) for x, y in zip(p, q)),
        "same_greedy_token": records["fp32"]["predicted_token"] == records["bf16"]["predicted_token"],
        "fp32_last_token_top1_top2_margin": sorted_a[0] - sorted_a[1],
        "bf16_last_token_top1_top2_margin": sorted_b[0] - sorted_b[1],
    }
    records["precision_comparison"] = quantization
    records["weight_read_bytes_reduction_percent"] = 100 * (1 - records["bf16"]["weight_read_bytes"] / records["fp32"]["weight_read_bytes"])
    records["modeled_latency_reduction_percent"] = 100 * (1 - records["bf16"]["modeled_ns"] / records["fp32"]["modeled_ns"])
    (bf16_root / "precision_comparison.json").write_text(json.dumps(records, indent=2) + "\n", encoding="ascii")
    lines = ["# Mixed BF16 Projection Experiment", "",
             "BF16 inputs/weights with FP32 accumulation: QKV, attention output and FFN gate/up/down.",
             "Attention QK/SV, LM head, residual, RMSNorm, Softmax and fused SiLU/MUL remain FP32.",
             "Both architectures use resident weights and SiLU/MUL fusion.", "",
             "| Mode | Modeled time (us) | Array weight read bytes | Compute cycles | Conversion cycles |",
             "|---|---:|---:|---:|---:|"]
    for mode in ("fp32", "bf16"):
        m = records[mode]
        lines.append(f"| {mode} | {m['modeled_ns'] / 1000:.3f} | {m['weight_read_bytes']} | {m['compute_cycles']} | {m['bf16_convert_cycles']} |")
    lines += ["", f"Array weight payload reduction: {records['weight_read_bytes_reduction_percent']:.2f}%.",
              f"Modeled latency reduction: {records['modeled_latency_reduction_percent']:.2f}%.",
              f"BF16 implementation max absolute error against independent BF16 reference: {records['bf16']['max_abs_error']:.9g}.",
              f"Logits max absolute deviation from FP32: {quantization['logits_max_abs_deviation']:.9g}.",
              f"Logits RMSE: {quantization['logits_rmse']:.9g}; relative L2 error: {quantization['logits_relative_l2_error']:.6%}.",
              f"Logits cosine similarity: {quantization['logits_cosine_similarity']:.9f}.",
              f"Probability max absolute deviation: {quantization['probabilities_max_abs_deviation']:.9g}; KL(FP32 || BF16): {quantization['probabilities_kl_fp32_to_bf16']:.9g}.",
              f"Greedy token: FP32={records['fp32']['predicted_token']}, BF16={records['bf16']['predicted_token']}; agreement={quantization['same_greedy_token']}.",
              f"Max tensor deviation: {quantization['max_tensor_abs_deviation_vs_fp32']:.9g} ({quantization['worst_tensor']}).", "",
              "Implementation correctness and quantization deviation are separate measurements; token agreement is not a quality guarantee.",
              "Reference graph operations are independent of Core; mixed reference and original FP32 references are kept separately.",
              "Weights are real little-endian 16-bit files, packets and resident storage. The 16 KiB bank fits 8192 BF16 or 4096 FP32 elements.",
              "Activation DRAM/DMA remains FP32; Core converts eight inputs/cycle into BF16 scratch before each projection.",
              "Conversion cycles are included; no extra MAC lanes or assumed 2x arithmetic throughput.",
              "Array compute-cycle counters exclude conversion cycles; total modeled time includes them.",
              "CPU mixed-reference timing includes software conversions and is not a native BF16 CPU benchmark.",
              "Timing assumes 1 GHz, not the 100 MHz planning target; no silicon area or timing validation.",
              "Random untrained weights, one tiny prompt. No trained-model accuracy or perplexity claim.", ""]
    (bf16_root / "precision_comparison.md").write_text("\n".join(lines), encoding="ascii")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
