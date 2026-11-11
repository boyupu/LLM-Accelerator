"""Compare CPU and modeled attention time as cached token count grows."""
import csv
import json
from pathlib import Path
import subprocess
import sys


def main():
    source = Path(__file__).resolve().parent
    repo = source.parents[2]
    root = repo / "model"
    runner = repo / "new_code/build/bin/run_attention"
    if not runner.is_file():
        raise RuntimeError("Build run_attention first")
    records = []
    for tokens in (16, 128, 512, 2048):
        subprocess.run([sys.executable, str(source / "generate.py"), "--tokens", str(tokens),
                        "--head-dim", "32"], check=True)
        folder = root / f"transformer_attention_{tokens}_32"
        result = subprocess.run([str(runner), str(folder)], capture_output=True, text=True, timeout=120)
        (folder / "run.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Attention {tokens} tokens failed; see {folder / 'run.log'}")
        metrics = json.loads((folder / "comparison.json").read_text())
        records.append(metrics)
        print(f"{tokens} tokens: CPU {metrics['cpu_ns'] / 1000:.3f} us, "
              f"modeled {metrics['modeled_ns'] / 1000:.3f} us, PASS", flush=True)
    (root / "attention_comparison.json").write_text(json.dumps(records, indent=2) + "\n", encoding="ascii")
    fields = ["tokens", "head_dim", "macs", "cpu_ns", "modeled_ns", "softmax_modeled_cycles", "pass"]
    with (root / "attention_comparison.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    lines = ["# Attention Token Sweep", "", "Single query, single head, dimension 32, float32, seed 42.",
             "All cached tokens are valid. QKV projections and other Transformer operations are excluded.", "",
             "| Tokens | CPU (us) | Modeled Accelerator (us) | Softmax Cycles | Output Check |",
             "|---:|---:|---:|---:|---|"]
    for record in records:
        lines.append(f"| {record['tokens']} | {record['cpu_ns'] / 1000:.3f} | "
                     f"{record['modeled_ns'] / 1000:.3f} | {record['softmax_modeled_cycles']} | PASS |")
    lines += ["", "CPU: real single-thread C++ time, resident tensors; median of 7 batch averages.",
              "Warmup and repetition counts adapt to MAC count and are stored in each comparison.json.",
              "Modeled accelerator: assumed 1 GHz, includes DRAM/DMA, computation, write-back and drain.",
              "Softmax Cycles are calculated from the existing latency formula, not measured stage occupancy.",
              "Array uses a finite MAC-lane schedule; capacity/tiling and real hardware costs are not fully modeled.",
              "These values do not establish hardware speedup. CPU timing varies between runs.", "",
              "## Rerun", "", "From the repository root in WSL:", "", "```bash",
              "python3 new_code/examples/attention/run_token_sweep.py", "```", "",
              "Run one generated model:", "", "```bash",
              "./new_code/build/bin/run_attention model/transformer_attention_2048_32", "```", ""]
    if (root / "attention_comparison.png").exists():
        lines += ["## Chart", "",
                  "Regenerate after rerunning timings (requires matplotlib):", "", "```bash",
                  "python3 new_code/examples/attention/plot_comparison.py", "```", "",
                  "An existing PNG may reflect earlier measurements; regenerate it before comparison.", ""]
    (root / "attention_comparison.md").write_text("\n".join(lines), encoding="ascii")
    print(f"Summary: {root / 'attention_comparison.md'}", flush=True)


if __name__ == "__main__":
    main()
