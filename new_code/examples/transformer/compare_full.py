"""Compare the full Transformer using baseline or resident Array weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    repo = source.parents[2]
    root = repo / "model/full_transformer_2l_4h_32d"
    runner = repo / "new_code/build/bin/run_full_transformer"
    if not args.summarize_only:
        subprocess.run([sys.executable, str(source / "generate_full.py")], check=True)
        for mode in ("baseline", "resident"):
            run = subprocess.run([str(runner), mode], capture_output=True, text=True, timeout=120)
            (root / f"{mode}_run.log").write_text(run.stdout + run.stderr, encoding="utf-8")
            if run.returncode: raise RuntimeError(f"{mode} failed; see {root / (mode + '_run.log')}")
    records = {mode: json.loads((root / f"{mode}_comparison.json").read_text()) for mode in ("baseline", "resident")}
    if not all(record["pass"] for record in records.values()): raise RuntimeError("Model comparison failed")
    if (root / "baseline_logits.bin").read_bytes() != (root / "resident_logits.bin").read_bytes():
        raise RuntimeError("Baseline/resident logits differ")
    b, r = records["baseline"], records["resident"]
    records["weight_traffic_reduction_percent"] = 100 * (1 - r["weight_read_bytes"] / b["weight_read_bytes"])
    records["modeled_latency_reduction_percent"] = 100 * (1 - r["modeled_ns"] / b["modeled_ns"])
    (root / "comparison.json").write_text(json.dumps(records, indent=2) + "\n", encoding="ascii")
    lines = ["# Complete Transformer Comparison", "",
             "Two decoder blocks, 4 heads, width 32, SwiGLU hidden 64, vocabulary 32, prompt [3,7,2,11].", "",
             "| Architecture | CPU Graph Time (us) | Modeled Time (us) | Weight Read Bytes | Resident Computes |",
             "|---|---:|---:|---:|---:|"]
    for mode in ("baseline", "resident"):
        record = records[mode]
        lines.append(f"| {mode} | {record['cpu_ns'] / 1000:.3f} | {record['modeled_ns'] / 1000:.3f} | "
                     f"{record['weight_read_bytes']} | {record['reuse_computations']} |")
    lines += ["", f"Weight traffic reduction: {records['weight_traffic_reduction_percent']:.1f}%.",
              f"Modeled latency reduction: {records['modeled_latency_reduction_percent']:.1f}%.",
              f"Greedy next token ID: {r['predicted_token']}; checked tensors: {r['checked_tensors']}.", "",
              "CPU and simulator agree with an independent float32 reference; baseline/resident logits are bit-identical.",
              "CPU is an unoptimized C++ graph executor, not framework/BLAS inference. It excludes file I/O.",
              f"Array uses {r['mac_lanes']} MAC lanes; compute cycles={r['compute_cycles']}, MACs={r['mac_operations']}.",
              f"RMS pipeline uses {r['rms_lanes']} lanes; calls={r['rms_calls']}, cycles={r['rms_cycles']}.",
              f"Softmax uses {r['softmax_exp_lanes']} exponential lanes; calls={r['softmax_calls']}, cycles={r['softmax_cycles']}.",
              "Modeled time assumes 1 GHz; finite-lane compute and memory models are not hardware-calibrated.",
              "Random weights have no trained language capability. Greedy selection is host postprocessing.", ""]
    (root / "comparison.md").write_text("\n".join(lines), encoding="ascii")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
