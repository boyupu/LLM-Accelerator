"""Compare resident-weight Transformer execution with and without SiLU/MUL fusion."""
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
        for mode in ("resident", "fused"):
            run = subprocess.run([str(runner), mode], capture_output=True, text=True, timeout=120)
            (root / f"{mode}_run.log").write_text(run.stdout + run.stderr, encoding="utf-8")
            if run.returncode:
                raise RuntimeError(f"{mode} failed; see {root / (mode + '_run.log')}")
    records = {mode: json.loads((root / f"{mode}_comparison.json").read_text()) for mode in ("resident", "fused")}
    if not all(r["pass"] for r in records.values()):
        raise RuntimeError("Fusion reference checks failed")
    if (root / "resident_logits.bin").read_bytes() != (root / "fused_logits.bin").read_bytes():
        raise RuntimeError("Resident/fused logits differ")
    r, f = records["resident"], records["fused"]
    reduction = 100 * (1 - f["modeled_ns"] / r["modeled_ns"])
    records["modeled_latency_reduction_percent"] = reduction
    (root / "fusion_comparison.json").write_text(json.dumps(records, indent=2) + "\n", encoding="ascii")
    lines = ["# SiLU / MUL Fusion Comparison", "",
             "Both modes use resident weights and the same MAC, RMSNorm and Softmax engines.", "",
             "| Mode | Modeled time (us) | Fused calls | Fused cycles | Checked tensors |",
             "|---|---:|---:|---:|---:|"]
    for mode in ("resident", "fused"):
        m = records[mode]
        lines.append(f"| {mode} | {m['modeled_ns'] / 1000:.3f} | {m['silu_mul_calls']} | "
                     f"{m['silu_mul_cycles']} | {m['checked_tensors']} |")
    lines += ["", f"Modeled latency reduction: {reduction:.2f}%.",
              f"Intermediate DRAM payload avoided: {f['intermediate_dram_bytes_avoided']} bytes (read + write).",
              "This payload is derived from fused element counters; it is not an aggregate DRAM bus counter.",
              "Logits are bit-identical; both modes pass the independent unfused float32 graph reference.",
              "Fused mode checks all remaining tensors and confirms the two SiLU intermediate tensors stay unwritten.",
              "The CPU graph stays unfused for comparison; CPU timing is an unoptimized host measurement.",
              "Accelerator timing assumes 1 GHz and pipelined exp/sigmoid resources; no silicon timing/area calibration.", ""]
    (root / "fusion_comparison.md").write_text("\n".join(lines), encoding="ascii")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
