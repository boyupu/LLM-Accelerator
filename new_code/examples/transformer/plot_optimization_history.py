"""Export one full-Transformer optimization timeline from existing history, without rerunning simulation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    repo = Path(__file__).resolve().parents[3]
    output = repo / "model/optimization_history"
    output.mkdir(parents=True, exist_ok=True)
    rows, columns, metadata = [], None, {}
    for line in (repo / "history.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#"):
            tokens = [token.split("=", 1) for token in line[1:].split() if "=" in token]
            if tokens:
                metadata = dict(tokens)
            continue
        if not line.strip():
            continue
        if columns is None:
            columns = line.split("\t")
            continue
        row = dict(zip(columns, line.split("\t")))
        if row["status"] == "PASS":
            row["architecture"] = metadata.copy()
            rows.append(row)
    stages = [
        ("8-lane FP32 基準", "8-lane FP32\n起始基準", lambda r, a: r["mode"] == "baseline" and "rms_engine" not in a),
        ("常駐權重 LOAD/REUSE", "常駐權重\nLOAD / REUSE", lambda r, a: r["mode"] == "resident" and "rms_engine" not in a),
        ("串流 RMS / RMSNorm", "串流 RMS\nRMSNorm", lambda r, a: r["mode"] == "resident" and "rms_engine" in a and "softmax_engine" not in a),
        ("串流 Softmax", "串流\nSoftmax", lambda r, a: r["mode"] == "resident" and "softmax_engine" in a and a.get("silu_mul_calls", "0") == "0"),
        ("SiLU / MUL 算子融合", "SiLU / MUL\n算子融合", lambda r, a: r["mode"] == "fused" and a.get("projection_precision", "FP32") == "FP32"),
        ("混合 BF16 投影", "混合 BF16\n投影", lambda r, a: r["mode"] == "bf16" and a.get("projection_precision") == "BF16"),
    ]
    records = []
    for name, label, predicate in stages:
        matches = [row for row in rows if predicate(row, row["architecture"])]
        if not matches:
            raise ValueError(f"Missing passing history stage: {name}")
        values = {row["modeled_us"] for row in matches}
        if len(values) != 1:
            raise ValueError(f"Ambiguous stage timings: {name}: {values}")
        row = matches[0]
        time = float(row["modeled_us"])
        previous = records[-1]["modeled_us"] if records else time
        initial = records[0]["modeled_us"] if records else time
        records.append(dict(stage=name, label=label, timestamp_taipei=row["timestamp_taipei"],
                            mode=row["mode"], modeled_us=time,
                            saved_us_from_previous=previous - time,
                            latency_reduction_percent=100 * (1 - time / previous),
                            speedup_vs_previous=previous / time,
                            speedup_vs_initial=initial / time,
                            weight_read_bytes=int(row["weight_bytes"])))
    fields = [key for key in records[0] if key != "label"]
    with (output / "optimization_history.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: record[key] for key in fields} for record in records)
    (output / "optimization_history.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "Microsoft JhengHei", "font.size": 12, "axes.unicode_minus": False,
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(13, 7.7), dpi=180)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.32, top=0.79)
    color, accent, ink, secondary = "#167A75", "#CF6D27", "#183336", "#53676B"
    initial, latest = records[0]["modeled_us"], records[-1]["modeled_us"]
    fig.text(0.10, 0.93, "完整 Transformer：架構修改與模擬時間", fontsize=23, weight="bold", color=ink)
    fig.text(0.10, 0.873, "2 層 · 4 heads · 寬度 32 · FFN 64 · 4 tokens  |  相同模型配置，時間越低越好",
             fontsize=12, color=secondary)
    fig.text(0.96, 0.81, f"累計 {initial/latest:.2f}×  ／  時間減少 {100*(1-latest/initial):.2f}%",
             ha="right", fontsize=13, weight="bold", color=ink)
    times = [record["modeled_us"] for record in records]
    x = list(range(len(records)))
    ax.plot(x[:5], times[:5], color=color, linewidth=2.8, marker="o", markersize=8, zorder=3, label="FP32 階段")
    ax.plot(x[4:], times[4:], color=accent, linewidth=2.8, zorder=3)
    ax.scatter([5], [times[5]], color=accent, marker="D", s=78, zorder=4, label="混合 BF16 階段")
    offsets = [(0, 15), (0, -28), (0, 15), (0, 15), (0, -28), (0, 15)]
    for i, (time, offset) in enumerate(zip(times, offsets)):
        ax.annotate(f"{time:.3f} μs", (i, time), xytext=offset, textcoords="offset points",
                    ha="center", fontsize=12, weight="bold", color=accent if i == 5 else ink)
    labels = [r["label"] + (f"\n省 {r['latency_reduction_percent']:.2f}%" if i else "\n—") for i, r in enumerate(records)]
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, pad=14, labelsize=12)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_ylim(0, max(times) * 1.12)
    ax.set_xlim(-0.28, 5.28)
    ax.set_ylabel("完整 forward 模擬時間（μs，假設 1 GHz）", labelpad=13)
    ax.set_xlabel("累積修改階段 · 各百分比表示相對前一步的時間減少", labelpad=15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE6E5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B0C2C0")
    ax.legend(loc="lower left", frameon=False, fontsize=11)
    fig.text(0.10, 0.12, "資料：history.txt 的 PASS 紀錄；相同階段重跑合併。起始點已包含 8-lane MAC，沒有其改動前的完整模型紀錄。",
             color=secondary, fontsize=10.5)
    fig.text(0.10, 0.08, "BF16 點包含精度取捨：logits 相對 L2 誤差約 0.535%，本例 token 仍為 26。CPU Time 不作為這條曲線的基準。",
             color=secondary, fontsize=10.5)
    fig.text(0.10, 0.04, "這是模型化效能，非實體晶片量測；100 MHz 面積規劃尚未經時序驗證。", color=secondary, fontsize=10.5)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"optimization_history.{suffix}", facecolor="white")
    plt.close(fig)

    lines = ["# 目前架構修改與效能紀錄", "",
             "沿用學長架構供學習；下列修改是目前專案的延伸。資料來自 history.txt，未重新執行模型。", "",
             "固定案例：完整 tiny decoder Transformer，2 層、4 heads、寬度 32、FFN 64、4 tokens，隨機未訓練權重。", "",
             "| 累積修改階段 | 模擬時間 (μs) | 比前一步省下 (μs) | 時間減少 | 單步加速倍率 | 累計倍率 |",
             "|---|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(records):
        lines.append(f"| {r['stage']} | {r['modeled_us']:.3f} | " +
                     (f"{r['saved_us_from_previous']:.3f} | {r['latency_reduction_percent']:.2f}% | {r['speedup_vs_previous']:.3f}×" if i else "— | — | —") +
                     f" | {r['speedup_vs_initial']:.3f}× |")
    lines += ["", "時間減少 = (前一步時間 − 本步時間) / 前一步時間；倍率 = 前一步時間 / 本步時間。各百分比不能直接相加。", "",
              "## 修改內容、原理與取捨", "",
              "1. **有限資源 Array MAC**：八條 MAC lanes 跨 clock 處理 output tiles，尾端遮罩；較接近有限運算資源，但單 cycle FP32 MAC／SRAM 埠仍是假設。沒有同一完整模型在此改動之前的紀錄，不能給出單獨加速倍率。", "",
              "2. **常駐權重 LOAD/REUSE**：16 KiB bank 載入一次後跨 token 重用；增加 SRAM／控制。初期完整案例權重讀取從 349184 降至 91136 bytes（約 73.90%），時間改善 1.43%。", "",
              "3. **RMS / RMSNorm 管線**：八 lane 平方、加法樹與 normalization；20 次呼叫共 520 cycles。增加運算／管線資源，改變部分 FP32 捨入。RMS_NORM 也新增標準 epsilon 慣例與解碼。", "",
              "4. **Softmax 管線**：max tree、四 lane exp、sum tree 與 reciprocal scaling；33 次呼叫共 805 cycles，scratch 8 KiB。exp 仍以 host math 模擬，硬體實作與精度未校準。", "",
              "5. **SiLU/MUL 融合**：新增 VECTOR SILU_MUL 與四 lane 管線；八組融合避開 4096 bytes 中間讀寫。指令從 2040 降至 2000，增加管線暫存與控制。", "",
              "6. **混合 BF16 投影**：QKV、輸出投影、FFN 使用 BF16 輸入／權重與 FP32 累加；權重檔案、DRAM packet 與 resident bank 是 packed 16-bit。其餘運算含 LM head／Attention 維持 FP32。增加 converter／scratch／格式控制，40 次投影含 192 個轉換 cycles；權重讀取 91136→50176 bytes（44.94% 減少）。", "",
              "7. **MainCtrl 配套**：LOAD/REUSE 資源依賴、delta-cycle busy 傳遞與解碼擴充，支援上述架構；沒有獨立效能紀錄，不另列加速倍率。", "",
              "8. **模型與量測工具**：完整 Transformer 圖與獨立參考、fused/BF16 對照模式、history 追加、面積預算與比較報告。這些屬於支援／量測工作，不等於獨立硬體加速。", "",
              "## 解讀限制", "",
              "起始 baseline 使用當時的八 lane Core 與舊 RMS/Softmax；並非最原始 Core。後續是累積修改。", "",
              "最新 FP32 階段累計倍率約 1.996×；含 BF16 的最新階段約 2.005×。BF16 改變數值精度，應另看 precision_comparison.md。", "",
              "BF16 logits 相對 L2 誤差約 0.535%，最大絕對差約 0.0161，這個案例 greedy token 相同；不能推論真實模型品質不變。", "",
              "CPU Time 是每次實測、會波動；BF16 CPU reference 含軟體轉換，不拿它當本圖的架構加速基準。", "",
              "所有時間假設 1 GHz；若排程週期不变，在 100 MHz 時均乘十且倍率不变，但排程與時序尚未驗證。", "",
              "未實作：通用 tiling／partial sums、多 token GEMM、完整 double buffering、online attention、RTL 與實際 area/timing synthesis。", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(output / "optimization_history.png")
    for r in records:
        print(f"{r['stage']}: {r['modeled_us']:.3f} us, -{r['latency_reduction_percent']:.2f}%, {r['speedup_vs_previous']:.3f}x")


if __name__ == "__main__":
    main()
