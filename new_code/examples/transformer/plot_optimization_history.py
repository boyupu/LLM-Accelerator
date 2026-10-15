"""Export the current, latency-restored Transformer optimization timeline."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGES = [
    ("8-lane FP32 基準", "8-lane FP32\n基準", "model/full_transformer_2l_4h_32d/baseline_comparison.json"),
    ("常駐權重 LOAD/REUSE", "常駐權重\nLOAD / REUSE", "model/full_transformer_2l_4h_32d/resident_comparison.json"),
    ("SiLU / MUL 算子融合", "SiLU / MUL\n算子融合", "model/full_transformer_2l_4h_32d/fused_comparison.json"),
    ("混合 BF16 投影", "混合 BF16\n投影", "model/full_transformer_2l_4h_32d_bf16/bf16_comparison.json"),
]


def main():
    repo = Path(__file__).resolve().parents[3]
    output = repo / "model/optimization_history"
    output.mkdir(parents=True, exist_ok=True)

    records = []
    for stage, label, source in STAGES:
        data = json.loads((repo / source).read_text(encoding="utf-8"))
        if not data["pass"]:
            raise ValueError(f"The source run did not pass: {source}")
        cycles = round(data["modeled_ns"])
        if abs(data["modeled_ns"] - cycles) > 1e-6:
            raise ValueError(f"Expected integer cycles at the shared 1 GHz clock: {source}")
        if data["rms_cycles"] != 19020 or data["softmax_cycles"] != 10329:
            raise ValueError(f"Source uses the previous pipeline-only Vector timing: {source}")
        previous = records[-1]["cycles"] if records else cycles
        initial = records[0]["cycles"] if records else cycles
        records.append({
            "stage": stage,
            "label": label,
            "mode": data["mode"],
            "source": source,
            "cycles": cycles,
            "modeled_us": cycles / 1000,
            "saved_us_from_previous": (previous - cycles) / 1000,
            "latency_reduction_percent": 100 * (1 - cycles / previous),
            "speedup_vs_previous": previous / cycles,
            "speedup_vs_initial": initial / cycles,
            "weight_read_bytes": data["weight_read_bytes"],
        })

    fields = [key for key in records[0] if key != "label"]
    with (output / "optimization_history.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: record[key] for key in fields} for record in records)
    (output / "optimization_history.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    plt.rcParams.update({
        "font.family": "Microsoft JhengHei",
        "font.size": 12,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(12.5, 7), dpi=180)
    fig.subplots_adjust(left=0.11, right=0.95, bottom=0.28, top=0.78)
    teal, orange, ink, muted = "#167A75", "#CF6D27", "#183336", "#53676B"
    times = [record["modeled_us"] for record in records]
    x = list(range(len(records)))
    fig.text(0.11, 0.92, "Transformer 加速器優化歷程", fontsize=22, weight="bold", color=ink)
    fig.text(0.11, 0.865, "補回原始 Vector 指令延遲後 · 同一模型與 1 GHz 模擬時脈", color=muted)
    fig.text(
        0.95, 0.805,
        f"累計省下 {(records[0]['cycles']-records[-1]['cycles'])/1000:.3f} µs  ·  "
        f"延遲降低 {100*(1-records[-1]['cycles']/records[0]['cycles']):.2f}%",
        ha="right", fontsize=12, weight="bold", color=ink,
    )
    ax.plot(x[:3], times[:3], color=teal, linewidth=2.7, marker="o", markersize=9, zorder=3)
    ax.plot(x[2:], times[2:], color=orange, linewidth=2.7, zorder=3)
    ax.scatter([x[-1]], [times[-1]], color=orange, marker="D", s=85, zorder=4)
    for i, value in enumerate(times):
        ax.annotate(f"{value:.3f} µs", (i, value), xytext=(0, 16),
                    textcoords="offset points", ha="center", weight="bold",
                    color=orange if i == len(times) - 1 else ink)
    labels = [record["label"] + (f"\n較前一步 -{record['latency_reduction_percent']:.2f}%" if i else "")
              for i, record in enumerate(records)]
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, pad=13)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(56.8, 59.2)
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylabel("完整 forward 模擬時間 (µs)", labelpad=10)
    ax.grid(axis="y", color="#DCE6E5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B0C2C0")
    fig.text(0.11, 0.115, "縱軸從 56.8 µs 起；數值以完整模擬 cycle 換算。BF16 僅部分投影降精度。",
             color=muted, fontsize=10.5)
    fig.text(0.11, 0.07, "RMS / Softmax 管線仍在，但須滿足原始完整指令延遲，故不另列加速步驟。",
             color=muted, fontsize=10.5)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"optimization_history.{suffix}", facecolor="white")
    plt.close(fig)
    svg_path = output / "optimization_history.svg"
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines())
                        + "\n", encoding="utf-8")

    lines = [
        "# 加速器優化歷程（補回硬體延遲）", "",
        "本圖依四次**已通過輸出檢查**的完整 Transformer 模擬結果製作。"
        "四個模式使用相同的 1 GHz 時脈（1 cycle = 1 ns），並已補回原始 Vector 完整指令延遲。", "",
        "| 修改階段 | 模擬週期 | 時間 (µs) | 較前一步縮短 | 累計加速 | Array 讀取量 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, record in enumerate(records):
        reduction = f"{record['latency_reduction_percent']:.2f}%" if i else "—"
        lines.append(
            f"| {record['stage']} | {record['cycles']:,} | {record['modeled_us']:.3f} | "
            f"{reduction} | {record['speedup_vs_initial']:.3f}× | {record['weight_read_bytes']:,} B |"
        )
    lines += [
        "", "基準版到 BF16 版共縮短 "
        f"{records[0]['cycles']-records[-1]['cycles']:,} cycles（"
        f"{100*(1-records[-1]['cycles']/records[0]['cycles']):.2f}%）。"
        "圖的縱軸從 56.8 µs 起，便於看出較小的差異；請以表中絕對週期解讀效果。", "",
        "Array 讀取量包含動態 Attention K/V 資料，不全是模型權重。", "",
        "RMS 與 Softmax 的管線仍保留，但完成時間至少為學長原程式的完整指令延遲："
        "此模型中 RMSNorm 951 cycles、短 Softmax 313 cycles。"
        "因此，先前把 RMS／Softmax 管線各算成一次大幅加速的六階段歷程已不適用。"
        "SiLU/MUL 融合採舊版兩條指令延遲之和作為下界。", "",
        "各階段來源：", "",
    ]
    lines += [f"- {record['stage']}：`{record['source']}`" for record in records]
    lines += [
        "", "`history.txt` 保留舊模擬紀錄，其中 29–30 µs 和由此得到的 CPU 加速比"
        "不適用於目前的延遲模型。CPU 與加速器的記憶體系統不同，這些時間也不是晶片實測。",
        "", "重新產生圖表：`py new_code/examples/transformer/plot_optimization_history.py`。", "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(output / "optimization_history.png")
    for record in records:
        print(f"{record['stage']}: {record['cycles']} cycles")


if __name__ == "__main__":
    main()
