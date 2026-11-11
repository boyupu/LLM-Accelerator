"""Plot measured CPU and modeled accelerator times from the token sweep CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parents[3]
                        / "model/attention_comparison.csv")
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["tokens"]))
    if not rows:
        raise ValueError("Comparison CSV contains no results")
    if any(row["pass"].lower() != "true" for row in rows):
        raise ValueError("Plot requires passing output comparisons")
    cpu = [float(row["cpu_ns"]) / 1000 for row in rows]
    modeled = [float(row["modeled_ns"]) / 1000 for row in rows]
    positions = list(range(len(rows)))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, ax = plt.subplots(figsize=(12, 7), dpi=180)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.22, top=0.78)
    fig.text(0.09, 0.94, "Attention Execution Time", fontsize=23, weight="bold", color="#202828")
    fig.text(0.09, 0.885, "Single query | One head | Head dimension 32 | Lower is better",
             fontsize=12, color="#596362")
    width = 0.32
    left = ax.bar([x - 0.18 for x in positions], cpu, width, color="#24745F",
                  label="CPU (measured)", zorder=3)
    right = ax.bar([x + 0.18 for x in positions], modeled, width, color="#C66536",
                   label="Accelerator (modeled, 1 GHz)", zorder=3)
    for bars in (left, right):
        ax.bar_label(bars, labels=[f"{bar.get_height():.3f}" for bar in bars],
                     padding=5, fontsize=11, color="#202828")
    ax.set_xticks(positions, [f"{int(row['tokens']):,}" for row in rows])
    ax.set_xlabel("Cached tokens", labelpad=12)
    ax.set_ylabel("Time per attention execution (us)", labelpad=12)
    ax.set_ylim(0, max(cpu + modeled) * 1.18)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E7E6", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A7B0AD")
    ax.tick_params(length=0, pad=9)
    ax.legend(loc="upper left", frameon=False)
    fig.text(0.09, 0.095, "CPU: resident tensors, single-thread C++; median batch-average time.",
             fontsize=10, color="#596362")
    fig.text(0.09, 0.065, "Modeled accelerator includes DRAM/DMA; uncalibrated Array timing. Not a validated hardware speedup.",
             fontsize=10, color="#596362")
    target = args.csv.parent / "attention_comparison"
    fig.savefig(target.with_suffix(".png"), facecolor="white")
    fig.savefig(target.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    print(target.with_suffix(".png"))


if __name__ == "__main__":
    main()
