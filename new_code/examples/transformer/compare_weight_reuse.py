"""Run baseline/resident projections and focused resident-buffer checks."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    source = Path(__file__).resolve().parent
    repo = source.parents[2]
    root = repo / "model/qkv_weight_reuse_32_96_8"
    runner = repo / "new_code/build/bin/run_weight_reuse"
    subprocess.run([sys.executable, str(source / "generate_weight_reuse.py")], check=True)
    records = {}
    for mode in ("baseline", "resident", "replacement", "missing", "shape", "overflow", "invalidated"):
        run = subprocess.run([str(runner), mode], capture_output=True, text=True, timeout=60)
        (root / f"{mode}_run.log").write_text(run.stdout + run.stderr, encoding="utf-8")
        if run.returncode:
            raise RuntimeError(f"{mode} failed: {run.stdout} {run.stderr}")
        print(run.stdout.strip(), flush=True)
        if mode in ("baseline", "resident"):
            records[mode] = json.loads((root / f"{mode}_comparison.json").read_text())
    if (root / "baseline_output.bin").read_bytes() != (root / "resident_output.bin").read_bytes():
        raise RuntimeError("Baseline and resident outputs differ")
    b, r = records["baseline"], records["resident"]
    records["weight_read_reduction_percent"] = (1 - r["weight_read_bytes"] / b["weight_read_bytes"]) * 100
    records["modeled_latency_reduction_percent"] = (1 - r["modeled_ns"] / b["modeled_ns"]) * 100
    records["checks"] = "replacement, missing bank, shape mismatch, capacity, legacy invalidation PASS"
    (root / "comparison.json").write_text(json.dumps(records, indent=2) + "\n", encoding="ascii")
    lines = ["# Resident Weight Buffer Architecture Comparison", "",
             "8 inputs, each with 32 elements; one shared 32x96 QKV projection matrix.",
             "Both paths do identical mathematical work; all outputs match bit-for-bit.", "",
             "| Architecture | Weight Read Requests | Weight Read Bytes | Modeled Time (ns) |",
             "|---|---:|---:|---:|",
             f"| Legacy fetch + compute | {b['weight_read_requests']} | {b['weight_read_bytes']} | {b['modeled_ns']:.0f} |",
             f"| Resident LOAD + REUSE | {r['weight_read_requests']} | {r['weight_read_bytes']} | {r['modeled_ns']:.0f} |", "",
             f"Weight traffic reduction: {records['weight_read_reduction_percent']:.1f}%.",
             f"Modeled latency reduction: {records['modeled_latency_reduction_percent']:.1f}%.", "",
             "Timing includes all input reads, output writes, explicit bank load, compute, and completion drain.",
             "The clock is assumed to be 1 GHz. Array compute follows the finite MAC-lane schedule.",
             "This demonstrates modeled data-reuse savings, not measured real hardware speedup.",
             "The bank holds 4096 float32 elements (16 KiB); this matrix uses 3072 (12 KiB).", "",
             "Checks passed: replacement with different weights, REUSE before LOAD, incompatible shape,",
             "capacity overflow, and invalidation after legacy fetch-and-compute.", "",
             "## Rerun", "", "From repository root in WSL:", "", "```bash",
             "python3 new_code/examples/transformer/compare_weight_reuse.py", "```", "",
             "See [Core architecture specification](../../new_code/Core/ArrayUnit/README.md).", ""]
    (root / "comparison.md").write_text("\n".join(lines), encoding="ascii")
    print(root / "comparison.md", flush=True)


if __name__ == "__main__":
    main()
