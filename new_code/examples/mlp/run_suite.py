"""Generate and benchmark several MLP workloads using the current Core simulator."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess

from generate import generate, random_model
from mlp_batch import input_samples, with_batch_size


SPECS = [
    ([16, 32, 8], "silu"),
    ([128, 64, 10], "silu"),
    ([128, 64, 10], "none"),
    ([256, 128, 64, 10], "silu"),
    ([512, 512, 128, 20], "silu"),
    ([1024, 512, 256, 128, 20], "silu"),
    ([256, 256, 256, 256, 64, 10], "silu"),
]


def write_summary(root, records):
    (root / "comparison.json").write_text(json.dumps({
        "measured_at": datetime.now().astimezone().isoformat(),
        "platform": platform.platform(),
        "note": "CPU wall time versus placeholder accelerator modeled time, not validated hardware speedup",
        "models": records,
    }, indent=2) + "\n", encoding="utf-8")
    fields = ["name", "dimensions", "batch_size", "activation", "parameters", "macs", "cpu_ns",
              "modeled_ns", "cpu_over_modeled_ratio", "simulator_host_ms", "pass"]
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "# MLP CPU and Accelerator Comparison", "",
        "Fixed random float32 models, seed 42. Batch sizes are recorded per model; times are per complete batch. Output layers are linear.", "",
        "CPU: measured single-thread C++ inference, tensors resident in memory; no file I/O.",
        "Accelerator: modeled time at an assumed 1 GHz, including DMA/DRAM and completion drain.",
        "Array uses a finite MAC-lane schedule; physical capacity and spatial tiling are not fully modeled.",
        "CPU/modeled ratios are illustrative and are NOT validated hardware speedups.", "",
        "| Dimensions | Hidden Activation | CPU (us) | Modeled Accelerator (us) | CPU / Modeled | Output Check |",
        "|---|---|---:|---:|---:|---|",
    ]
    for record in records:
        lines.append(f"| {record['dimensions']} | {record['activation']} | "
                     f"{record['cpu_ns'] / 1000:.3f} | {record['modeled_ns'] / 1000:.3f} | "
                     f"{record['cpu_over_modeled_ratio']:.2f} | {'PASS' if record['pass'] else 'FAIL'} |")
    lines += ["", "Each folder contains model.json, instructions.txt, raw float32 tensors,",
              "reference results, output.bin, comparison.txt, comparison.json and run.log.",
              "CPU batches and maximum numerical errors are in each comparison.json.",
              "These are synthetic inference workloads, not trained models.", "",
              "## Rerun", "", "From the repository root in WSL:", "", "```bash",
              "python3 new_code/examples/mlp/run_suite.py",
              "```", "", "Run just one model:", "", "```bash",
              "./new_code/build/bin/run_mlp model/mlp_1024_512_256_128_20",
              "```", "", "Summary data are also available in comparison.csv and comparison.json.", ""]
    if (root / "cnn_64_64_3_conv3_16/README.md").exists():
        lines += ["## CNN Example", "",
                  "[Conv2D 64x64x3 -> 64x64x16](cnn_64_64_3_conv3_16/README.md)",
                  "has separate direct-CPU, software-im2col and modeled accelerator timings.", ""]
    if (root / "transformer_attention_16_32/README.md").exists():
        lines += ["## Transformer Attention", "",
                  "[Single-query attention, 16 tokens, head dimension 32](transformer_attention_16_32/README.md)",
                  "executes QK -> Softmax -> SV with separate CPU and modeled timing reports.", ""]
    if (root / "attention_comparison.md").exists():
        lines += ["[Attention token sweep](attention_comparison.md) compares 16 to 2048 cached tokens.", ""]
    if (root / "transformer_block_32_64_16/README.md").exists():
        lines += ["## Transformer Block", "",
                  "[Single-head decode block](transformer_block_32_64_16/README.md) includes full-block stage checks and profiling.", ""]
    if (root / "qkv_weight_reuse_32_96_8/comparison.md").exists():
        lines += ["## BOYU Resident Weight Architecture", "",
                  "[Core weight-reuse experiment](qkv_weight_reuse_32_96_8/comparison.md) compares old and new Array behavior.", ""]
    if (root / "full_transformer_2l_4h_32d/README.md").exists():
        lines += ["## Complete Transformer", "",
                  "[Full 2-layer, 4-head decoder](full_transformer_2l_4h_32d/README.md) uses resident weights and checks embedding through logits.", ""]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3] / "model")
    parser.add_argument("--runner", type=Path,
                        default=Path(__file__).resolve().parents[2] / "build/bin/run_mlp")
    args = parser.parse_args()
    root, runner = args.root.resolve(), args.runner.resolve()
    if not runner.is_file():
        parser.error("Build the run_mlp target before running the suite")
    root.mkdir(parents=True, exist_ok=True)
    records = []
    failed = False
    for dims, activation in SPECS:
        name = "mlp_" + "_".join(map(str, dims)) + ("_linear" if activation == "none" else "")
        folder = root / name
        folder.mkdir(exist_ok=True)
        model_path = folder / "model.json"
        if not model_path.exists():
            model_path.write_text(json.dumps(with_batch_size(random_model(dims, 42, activation), 32), indent=2) + "\n",
                                  encoding="ascii")
        else:
            existing = json.loads(model_path.read_text(encoding="utf-8"))
            actual_dims = [len(input_samples(existing)[0])] + [len(layer["bias"]) for layer in existing["layers"]]
            activations = [layer["activation"] for layer in existing["layers"]]
            if actual_dims != dims or activations != [activation] * (len(dims) - 2) + ["none"] or existing.get("seed") != 42:
                raise ValueError(f"Existing model does not match suite configuration: {model_path}")
        generate(folder)
        result = subprocess.run([str(runner), str(folder)], capture_output=True, text=True, timeout=120)
        (folder / "run.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            failed = True
            print(f"FAIL: {name}; inspect {folder / 'run.log'}", flush=True)
            continue
        metrics = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
        metrics.update(name=name, activation=activation,
                       cpu_over_modeled_ratio=metrics["cpu_ns"] / metrics["modeled_ns"])
        records.append(metrics)
        print(f"{name}: CPU {metrics['cpu_ns'] / 1000:.3f} us, modeled "
              f"{metrics['modeled_ns'] / 1000:.3f} us, outputs PASS", flush=True)
    write_summary(root, records)
    print(f"Summary: {root / 'README.md'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
