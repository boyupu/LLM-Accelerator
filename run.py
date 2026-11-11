#!/usr/bin/env python3
"""Interactive entry point for the repository's CPU and accelerator models."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "model"
BUILD = ROOT / "new_code" / "build"
GEM5_TOOLS = ROOT / "tools" / "gem5_cpu"
RUNS = ROOT / ".runs"
TRANSFORMER_PRESET_ROOT = RUNS / "transformer_presets"
TRANSFORMER_COMPILER = ROOT / "new_code" / "examples" / "transformer" / "generate_full.py"
# name: (layers, heads, width, FFN width, vocab, prompt, output token count)
TRANSFORMER_PRESETS = {
    "transformer_qkv_4l_4h_256d": (4, 4, 256, 512, 256, (3, 7, 2, 11, 3, 5, 9, 4), 0),
    "transformer_smoke_1l_2h": (1, 2, 8, 16, 16, (3, 7), 0),
    "transformer_prefill_2l_4h": (2, 4, 32, 64, 32, (3, 7, 2, 11), 0),
    "transformer_prefill_4l_4h": (4, 4, 16, 24, 20, (3, 7, 3), 0),
    "transformer_prefill_8tokens": (2, 4, 24, 48, 32, (3, 7, 2, 11, 3, 5, 9, 4), 0),
    "transformer_decode_4tokens": (2, 4, 16, 24, 20, (3, 7, 3), 4),
}


def prepare_transformer_preset(name):
    layers, heads, width, hidden, vocab, tokens, count = TRANSFORMER_PRESETS[name]
    args = ["--layers", str(layers), "--heads", str(heads), "--width", str(width),
            "--hidden", str(hidden), "--vocab", str(vocab), "--tokens", *map(str, tokens)]
    if count:
        args.extend(["--generate", str(count)])
    if name == "transformer_qkv_4l_4h_256d":
        args.append("--tiled-projections")
    key = hashlib.sha256(TRANSFORMER_COMPILER.read_bytes() + json.dumps(args).encode()).hexdigest()[:16]
    parent = TRANSFORMER_PRESET_ROOT / key
    model = parent / name
    if model.is_dir():
        return model
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="compile-", dir=parent) as temporary:
        output = Path(temporary) / name
        run([sys.executable, TRANSFORMER_COMPILER, "--output", output, *args])
        # Publish only after all generated instructions and tensors are present.
        try:
            output.rename(model)
        except OSError:
            if not model.is_dir():
                raise
    return model


def clock_period_ps():
    header = (ROOT / "new_code" / "utils" / "simulation_clock.h").read_text()
    match = re.search(r"kClockPeriodPs\s*=\s*(\d+)\s*;", header)
    if not match or int(match.group(1)) <= 0:
        raise RuntimeError("Invalid shared clock in simulation_clock.h")
    return int(match.group(1))


def models():
    """List built-in presets and discover locally generated models."""
    families = {name: [] for name in (
        "full_transformer", "mlp", "cnn", "attention",
        "transformer_block", "weight_reuse",
    )}
    families["full_transformer"].extend(TRANSFORMER_PRESET_ROOT / name for name in TRANSFORMER_PRESETS)
    for folder in sorted(MODEL_ROOT.iterdir()) if MODEL_ROOT.is_dir() else ():
        if not folder.is_dir():
            continue
        files = {path.name for path in folder.iterdir() if path.is_file()}
        family = identify_model(files)
        if family:
            families[family].append(folder)
    return {name: paths for name, paths in families.items() if paths}


def identify_model(files):
    """Return the existing runner that understands this directory layout."""
    if {"graph.txt", "tensors.txt", "outputs.txt", "baseline.txt", "lab03_reference.txt"} <= files:
        return "full_transformer"
    if {"graph.txt", "tensors.txt", "outputs.txt", "instructions.txt", "fused.txt", "baseline.txt"} <= files:
        return "full_transformer"
    if {"cpu_model.txt", "input.bin", "expected.bin", "instructions.txt"} <= files:
        return "mlp"
    if {"config.txt", "q.bin", "k.bin", "v.bin", "expected.bin", "instructions.txt"} <= files:
        return "attention"
    if {"config.txt", "input.bin", "patches.bin", "weight.bin", "bias.bin", "expected.bin", "instructions.txt"} <= files:
        return "cnn"
    if {"operations.txt", "stages.txt", "expected_output.bin", "instructions.txt"} <= files:
        return "transformer_block"
    if {"baseline.txt", "resident.txt", "replacement.txt", "expected.bin", "expected_replacement.bin"} <= files:
        return "weight_reuse"
    return None


def is_bf16_transformer(model):
    return bool(re.search(r"\bLINEAR_BF16\b", (model / "graph.txt").read_text()))


def choose(label, values):
    print(f"\n{label}")
    for number, (text, _) in enumerate(values, 1):
        print(f"  {number}. {text}")
    while True:
        try:
            answer = input("選擇編號 [1]: ").strip() or "1"
        except EOFError as error:
            raise RuntimeError("互動輸入已結束；請指定尚未選擇的參數，例如 --model/--backend/--cores/--alpa") from error
        if answer.isdigit() and 1 <= int(answer) <= len(values):
            return values[int(answer) - 1][1]
        print("請輸入清單中的編號。")


def resolve_model(value, families):
    if not value:
        family = next(iter(families)) if len(families) == 1 else choose(
            "選擇模型種類：", [("transformer" if key == "full_transformer" else key, key) for key in families])
        path = choose("選擇模型：", [(item.name, item) for item in families[family]])
        if path.parent == TRANSFORMER_PRESET_ROOT:
            path = prepare_transformer_preset(path.name)
        return family, path
    if value in TRANSFORMER_PRESETS:
        return "full_transformer", prepare_transformer_preset(value)
    requested = Path(value)
    if not requested.is_dir():
        requested = MODEL_ROOT / value
    requested = requested.resolve()
    if not requested.is_dir():
        raise RuntimeError(f"模型資料夾不存在：{value}")
    for family, paths in families.items():
        if requested in (path.resolve() for path in paths):
            return family, requested
    if identify_model({path.name for path in requested.iterdir() if path.is_file()}) == "full_transformer":
        return "full_transformer", requested
    raise RuntimeError("此模型資料夾目前沒有對應的執行器；請用 --list 查看支援模型")


def positive_batch_size(value):
    try:
        batch = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("batch size 必須是正整數") from error
    if batch <= 0:
        raise argparse.ArgumentTypeError("batch size 必須是正整數")
    return batch


def select_batch_size(value, family, model):
    if family != "mlp":
        if value is not None:
            raise RuntimeError("--batch-size 目前只適用於 MLP")
        return None
    source = model / "model.json"
    if not source.is_file():
        raise RuntimeError("設定 MLP batch size 需要 model.json")
    if value is not None:
        return value
    sys.path.insert(0, str(ROOT / "new_code" / "examples"))
    from mlp_batch import input_samples
    default = len(input_samples(json.loads(source.read_text(encoding="utf-8"))))
    print("\n設定本次 MLP 的 batch size：")
    while True:
        try:
            answer = input(f"輸入正整數 [{default}]: ").strip()
        except EOFError as error:
            raise RuntimeError("互動輸入已結束；請使用 --batch-size 指定本次批次大小") from error
        try:
            return positive_batch_size(answer or str(default))
        except argparse.ArgumentTypeError as error:
            print(error)


def prepare_batch_model(model, batch_size, export_tensors):
    """Materialize a run-specific input batch without changing source models."""
    sys.path.insert(0, str(ROOT / "new_code" / "examples"))
    from mlp_batch import with_batch_size
    source = json.loads((model / "model.json").read_text(encoding="utf-8"))
    prepared = RUNS / "batch_inputs" / f"{model.name}_batch{batch_size}"
    prepared.mkdir(parents=True, exist_ok=True)
    batched = with_batch_size(source, batch_size)
    (prepared / "model.json").write_text(json.dumps(batched, indent=2) + "\n", encoding="ascii")
    if export_tensors:
        run([sys.executable, ROOT / "new_code" / "examples" / "mlp" / "generate.py",
             "--output", prepared])
    return prepared


def select_partition_mode(args, family, backend, cores):
    if family == "full_transformer" and backend != "cpu" and args.alpa == "off":
        return "legacy", False
    eligible = family == "mlp" and backend != "cpu" and cores == 4
    explicit = any(value is not None for value in
                   (args.partition, args.layer_strategies, args.partition_plan, args.alpa))
    if explicit and not eligible:
        raise RuntimeError("Alpa／切分計畫選項只適用於 --cores 4 的 MLP 加速器")
    if not eligible:
        return "legacy", False
    if args.partition is not None or args.layer_strategies is not None or args.partition_plan is not None:
        return args.partition or "legacy", False
    selection = args.alpa
    if selection is None:
        enabled = choose("是否啟用 Alpa 風格自動切分？", [
            ("是", True), ("否，使用原有四核輸出切分", False),
        ])
        if not enabled:
            return "legacy", False
        selection = choose("選擇 Alpa 執行方式：", [
            ("直接執行最佳計畫（依成本估計選擇，不先試跑全部候選）", "best"),
            ("每層所有可行切分各試跑一次、量測 cost，再執行最佳計畫", "profile"),
        ])
    return ("legacy" if selection == "off" else "auto"), selection == "profile"


def run(command, cwd=ROOT):
    print("\n$ " + " ".join(str(part) for part in command), flush=True)
    command = [str(part) for part in command]
    is_cpu_simulation = any(Path(part).name in ("run_mlp.sh", "run_transformer.sh") for part in command)
    if not is_cpu_simulation:
        subprocess.run(command, cwd=cwd, check=True)
        return
    print("[CPU] gem5 詳細模擬可能需要數分鐘；以下等待提示不是完成百分比。", flush=True)
    started = time.monotonic()
    with subprocess.Popen(command, cwd=cwd) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = int(time.monotonic() - started)
                    print(f"[CPU] 等待 gem5 模擬結果，已經 {elapsed} 秒。", flush=True)
        except BaseException:
            process.kill()
            process.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def build(target):
    run(["cmake", "-S", ROOT / "new_code", "-B", BUILD])
    run(["cmake", "--build", BUILD, "--target", target, "-j", "4"])


def accelerator_qkv(model, cores, block, transfer, build_runner=True):
    # Keep each compiled plan and its results together without changing source models.
    sys.path.insert(0, str(TRANSFORMER_COMPILER.parent))
    try:
        from qkv_experiment import compile_plan
    finally:
        sys.path.pop(0)
    parent = RUNS / model.name
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"qkv_b{block}_{cores}core_{transfer}_", dir=parent))
    folder = run_dir / "plan"
    compile_plan(model, folder, block, cores, transfer)
    if build_runner:
        build("run_qkv")
    run([BUILD / "bin" / "run_qkv", folder])
    return folder / "qkv_comparison.json"


def compare_qkv_cores(model, block, transfer, period_ps):
    build("run_qkv")
    reports = []
    for cores in (1, 2, 4):
        path = accelerator_qkv(model, cores, block, transfer, build_runner=False)
        show_summary(None, path, period_ps)
        reports.append(dict(json.loads(path.read_text()), report_path=str(path)))
    for report in reports:
        report["full_model_speedup"] = reports[0]["modeled_ns"] / report["modeled_ns"]
        print(f"QKV {report['qkv_cores']} core：完整模型 {report['modeled_ns']:,.0f} ns，"
              f"相對單核 {report['full_model_speedup']:.4f}x")
    parent = RUNS / model.name
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="qkv_comparison_", suffix=".json",
                                     dir=parent, delete=False) as output:
        json.dump(reports, output, indent=2)
        output.write("\n")
        print(f"比較報表：{output.name}")


def accelerator(family, model, cores, mode, partition="legacy", layer_strategies=None, partition_plan=None,
                alpa_profile=False, block_split=None, qkv_block=None, qkv_transfer="direct"):
    if family == "full_transformer" and mode == "qkv":
        return accelerator_qkv(model, cores, qkv_block, qkv_transfer)
    already_built = False
    if family == "mlp" and cores == 4:
        if not (model / "model.json").is_file():
            raise RuntimeError("4-core MLP 需要 model.json")
        compiled_plan = partition != "legacy" or layer_strategies is not None or partition_plan is not None
        folder = RUNS / model.name / ("4core_profiled_plan" if alpa_profile else "4core_plan" if compiled_plan else "4core_noc")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model / "model.json", folder / "model.json")
        example = ROOT / "new_code" / "examples" / "mlp_4core_noc"
        profile_costs = None
        if alpa_profile:
            build("run_mlp_4core_noc")
            already_built = True
            profile_folder = RUNS / model.name / "4core_profile"
            run([sys.executable, example / "profile_partitions.py", "--model", model,
                 "--output", profile_folder, "--runner", BUILD / "bin" / "run_mlp_4core_noc"])
            profile_costs = profile_folder / "profiled_costs.json"
        if compiled_plan:
            command = [sys.executable, example / "compile_plan.py", "--model", model, "--output", folder]
            if layer_strategies is not None:
                command += ["--layer-strategies", layer_strategies]
            elif partition_plan is not None:
                command += ["--plan", Path(partition_plan).resolve()]
            else:
                command += ["--strategy", partition]
            if profile_costs is not None:
                command += ["--profile-costs", profile_costs]
            run(command)
        else:
            run([sys.executable, example / "generate_4core_noc.py", "--output", folder])
        target = "run_mlp_4core_noc"
        args = [folder]
        report = folder / "comparison_4core.json"
    else:
        targets = {
            "full_transformer": "run_full_transformer",
            "mlp": "run_mlp",
            "cnn": "run_cnn",
            "attention": "run_attention",
            "transformer_block": "run_transformer_block",
            "weight_reuse": "run_weight_reuse",
        }
        target = targets[family]
        args = [mode, model] if family in ("full_transformer", "weight_reuse") else [model]
        if family == "full_transformer":
            args.extend(["--no-history", "--cores", cores])
        report = model / (f"{mode}_comparison.json" if family in
                          ("full_transformer", "weight_reuse") else "comparison.json")
        if family == "full_transformer" and cores > 1:
            report = model / f"{mode}_{cores}core_comparison.json"
        if block_split:
            args.extend(["--block-split", ",".join(map(str, block_split))])
            suffix = "_".join(map(str, block_split))
            report = model / f"{mode}_{cores}core_blocks_{suffix}_comparison.json"
        if family == "mlp":
            report = RUNS / model.name / "bounded_1core" / "comparison.json"
            args = [model, "--bounded", report.parent]
    if not already_built:
        build(target)
    run([BUILD / "bin" / target, *args])
    return report


def cpu(family, model, cpu_type, profile, l2_size=None, cpu_cores=1, platform="desktop-haswell",
        clock_mode=None):
    clock_mode = clock_mode or ("base" if platform == "desktop-haswell" else "matched")
    if family == "full_transformer":
        precision = "bf16" if is_bf16_transformer(model) else "fp32"
        run(["bash", GEM5_TOOLS / "run_transformer.sh", precision, cpu_type, model, platform, clock_mode])
        outdir = GEM5_TOOLS / f"m5out-transformer-{precision}"
        if platform != "legacy":
            outdir = outdir.with_name(f"{outdir.name}-{platform}-{clock_mode}")
    elif family == "mlp":
        l2_size = l2_size or ("auto" if platform != "legacy" else "2MiB" if profile == "steady" else "none")
        run(["bash", GEM5_TOOLS / "run_mlp.sh", model, cpu_type, profile, l2_size, cpu_cores, platform, clock_mode])
        outdir = GEM5_TOOLS / f"m5out-mlp-{model.name}-{cpu_type}-{profile}-l2-{l2_size}"
        if platform != "legacy":
            outdir = GEM5_TOOLS / f"m5out-mlp-{model.name}-{cpu_type}-{profile}-{platform}-{clock_mode}"
        if cpu_cores != 1:
            outdir = outdir.with_name(f"{outdir.name}-cores-{cpu_cores}")
    else:
        raise RuntimeError("此模型尚無 gem5 CPU 工作負載")
    return outdir / "run_metadata.json"


def show_summary(cpu_report, accelerator_report, period_ps):
    print("\n=== 本次結果 ===")
    cpu_data = json.loads(cpu_report.read_text()) if cpu_report else None
    accelerator_data = json.loads(accelerator_report.read_text()) if accelerator_report else None
    batch_size = (accelerator_data or cpu_data or {}).get("batch_size", 1)
    print(f"Batch size：{batch_size}；以下 forward 時間代表整批。")
    if cpu_data:
        cpu_cycles = cpu_data.get("cycles_per_iteration") or cpu_data["roi_cycles"]
        cpu_us = cpu_data.get("time_per_iteration_us") or cpu_data["roi_time_us"]
        print(f"gem5 CPU ({cpu_data['cpu_model']}, {cpu_data.get('cores', 1)} core, "
              f"{cpu_data.get('threads', 1)} thread): "
              f"{cpu_cycles:,.1f} cycles / {cpu_us:.3f} us per forward")
        print(f"CPU 平台：{cpu_data.get('platform', 'legacy')}；"
              f"CPU 時脈：{cpu_data['clock_hz'] / 1e9:g} GHz")
        if cpu_data.get("platform") == "desktop-haswell":
            print("每核私有 L2 256 KiB，共享 L3 6 MiB；雙通道 DDR3-1600。")
        if cpu_data.get("batch_execution") == "parallel_samples":
            print(f"CPU 沿 batch 分工，各執行緒樣本數：{cpu_data['worker_sample_counts']}；"
                  "cycles 為整批經過時間，不是各核週期加總。")
        if cpu_data.get("roi_iterations", 1) > 1:
            print(f"CPU profile: {cpu_data['benchmark_profile']}; "
                  f"{cpu_data['warmup_iterations']} warmup, "
                  f"{cpu_data['roi_iterations']} measured forwards")
        print(f"CPU 資料：{cpu_report}")
    if accelerator_data:
        if "qkv_cores" in accelerator_data:
            print(f"QKV：Block {accelerator_data['block']}，{accelerator_data['qkv_cores']} 個參與核心，"
                  f"{accelerator_data['transfer_mode']} 搬移；其餘運算由 Core 0 執行。")
            phases = accelerator_data["phases"][1:3]
            print(f"QKV＋gather：{sum(p['ns'] for p in phases):,.0f} ns；"
                  f"DRAM {sum(p['dram_bytes'] for p in phases):,} bytes／"
                  f"{sum(p['dram_requests'] for p in phases):,} requests")
            print(f"張量驗證：{accelerator_data['checked_tensors']} 個，"
                  f"最大絕對誤差 {accelerator_data['max_abs_error']:.3g}")
        ns = accelerator_data.get("modeled_ns")
        if ns is not None:
            print(f"加速器 ({accelerator_data.get('physical_cores', 1)} core): "
                  f"{ns * 1000 / period_ps:,.0f} cycles / {ns / 1000:.3f} us")
            if batch_size > 1:
                print(f"平均每筆：{ns / batch_size / 1000:.3f} us；batch 內依序執行。")
        if accelerator_data.get("stages"):
            print("Transformer blocks：" + " → ".join(
                f"Core {stage['core']}：{stage['blocks']} blocks" for stage in accelerator_data["stages"]))
        if accelerator_data.get("strategies"):
            print("切分計畫：" + " → ".join(accelerator_data["strategies"]))
            plan_path = accelerator_report.parent / "partition_plan.json"
            plan = json.loads(plan_path.read_text())
            source = "逐層與層間轉換實測" if plan.get("selection_cost_source") == "systemc_profile" else "解析式成本估計"
            if plan.get("profile_measurement_batch_size", batch_size) < batch_size:
                source += f"（單筆實測成本 × {batch_size}，啟動成本計一次）"
            print(f"選擇依據：{source}；計畫成本 {plan.get('selection_cost_cycles', plan['estimated_cycles']):,.0f} cycles")
        if accelerator_data.get("memory_profile") in ("bounded-array-v2", "bounded-transformer-v1"):
            print("每核 Array：16 KiB 權重 bank、4 KiB 輸入／輸出 scratch；權重分塊載入。")
        if accelerator_data.get("dram_profile") == "shared-bandwidth-v1" and "dram_queue_wait_cycles" in accelerator_data:
            print(f"四核 DRAM：共享 25.6 GB/s 總頻寬；"
                  f"讀寫排隊等待合計 {accelerator_data['dram_queue_wait_cycles']:,} request-cycles。")
        print(f"加速器資料：{accelerator_report}")
    if cpu_data and accelerator_data and accelerator_data.get("modeled_ns"):
        if cpu_data.get("batch_size", 1) != accelerator_data.get("batch_size", 1):
            print("CPU 與加速器 batch size 不同，不顯示時間比。")
            return
        if cpu_data.get("platform") == "desktop-haswell":
            print("CPU 與加速器的時脈分別列於報表，記憶體模型仍不同；請比較上述時間，"
                  "不作同資源／同記憶體條件的加速比解讀。")
            return
        if accelerator_data.get("dram_profile") == "shared-bandwidth-v1":
            print("四核加速器已共用總 DRAM 頻寬；與 CPU 的快取及記憶體控制器模型仍不同，不顯示同資源加速比。")
            return
        if ("active_cores" not in accelerator_data and accelerator_data.get("physical_cores", 1) == 4
                and cpu_data.get("benchmark_profile") == "steady"):
            print("4-core MLP bounds Array capacity, but still has independent legacy DRAM timing; no matched-memory ratio shown.")
            return
        if accelerator_data.get("profile") == "bounded-mlp-steady":
            if cpu_data.get("benchmark_profile") != "steady":
                print("CPU cold profile and accelerator steady profile differ; no ratio shown.")
                return
            if (cpu_data.get("memory_latency") != accelerator_data.get("memory_latency") or
                    cpu_data.get("memory_bandwidth") != accelerator_data.get("memory_bandwidth")):
                print("CPU and accelerator external-memory settings differ; no ratio shown.")
                return
            print(f"Memory matched: {cpu_data['memory_latency']}, "
                  f"{cpu_data['memory_bandwidth']}; CPU L2={cpu_data['l2']}; "
                  "accelerator weight bank=16KiB.")
        cpu_ns = (cpu_data.get("time_per_iteration_us") or cpu_data["roi_time_us"]) * 1000
        print(f"模型估計時間比 CPU/加速器：{cpu_ns / accelerator_data['modeled_ns']:.3f}x")
        print("這是 gem5 CPU 與未校準 SystemC 加速器的模型比較，不能當成晶片實測加速比。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="列出可用模型後離開")
    parser.add_argument("--workload", choices=("mlp", "transformer"), help="選擇 MLP 或 Transformer")
    parser.add_argument("--model", help="模型資料夾名稱；省略時使用互動選單")
    parser.add_argument("--batch-size", type=positive_batch_size,
                        help="本次 MLP 批次大小；省略時詢問，不修改原始模型")
    parser.add_argument("--backend", choices=("cpu", "accelerator", "both"))
    parser.add_argument("--cores", type=int, choices=(1, 2, 4),
                        help="加速器核心數；--backend cpu 時亦可作為 CPU 核心數")
    parser.add_argument("--cpu-cores", type=int, choices=(1, 4),
                        help="gem5 CPU 核心數；MLP 支援 1／4 核，命令列預設 1")
    partition_options = parser.add_mutually_exclusive_group()
    partition_options.add_argument("--alpa", choices=("off", "best", "profile"),
                                   help="4-core MLP: skip prompts with off, estimated best, or profile-all then best")
    partition_options.add_argument("--partition", choices=("legacy", "auto", "single", "output2", "output4", "input2", "input4"),
                                   help="4-core MLP: explicit legacy/automatic/manual strategy; omit to ask in the menu")
    partition_options.add_argument("--layer-strategies", help="4-core MLP: one strategy per layer, e.g. output4,input4")
    partition_options.add_argument("--partition-plan", help="4-core MLP: JSON plan with per-layer strategy and core count")
    parser.add_argument("--mode", choices=("baseline", "resident", "fused", "bf16", "replacement", "qkv"))
    parser.add_argument("--qkv-block", type=int, help="QKV 切分的 block（從 0 起算，預設最後一層）；啟用 qkv 模式")
    parser.add_argument("--qkv-transfer", choices=("direct", "legacy"), help="QKV 搬移方式，預設 direct；啟用 qkv 模式")
    parser.add_argument("--compare-cores", action="store_true", help="同一 Transformer QKV 模型比較 1／2／4 核")
    parser.add_argument("--block-split", help="Transformer prefill: consecutive block counts per core, e.g. 3,3")
    parser.add_argument("--cpu", choices=("o3", "minor"), default="o3")
    parser.add_argument("--cpu-platform", choices=("desktop-haswell", "legacy"), default="desktop-haswell",
                        help="CPU 平台：預設 Haswell 桌機參考配置；legacy 保留原同時脈基準")
    parser.add_argument("--cpu-clock-mode", choices=("matched", "base"),
                        help="桌機預設 base（3.2GHz）；matched 對齊加速器時脈作控制實驗")
    parser.add_argument("--cpu-profile", choices=("steady", "cold"), default="steady",
                        help="MLP gem5 workload: warmed repeated forward or single cold forward")
    parser.add_argument("--cpu-l2", choices=("none", "2MiB", "4MiB"),
                        help="legacy MLP CPU L2；桌機配置固定為每核 256KiB")
    args = parser.parse_args()
    args.cpu_clock_mode = args.cpu_clock_mode or ("base" if args.cpu_platform == "desktop-haswell" else "matched")
    families = models()
    if args.workload:
        requested_family = "full_transformer" if args.workload == "transformer" else "mlp"
        families = {key: paths for key, paths in families.items() if key == requested_family}
    if args.list:
        for family, paths in families.items():
            print(f"{family}: {', '.join(path.name for path in paths)}")
        return
    if not families:
        raise RuntimeError("model/ 目前沒有符合現有執行器格式的模型")
    family, model = resolve_model(args.model, families)
    if args.workload and family != requested_family:
        raise RuntimeError("--model 與 --workload 的模型種類不同")
    if args.qkv_block is not None or args.qkv_transfer is not None or args.compare_cores:
        if args.mode not in (None, "qkv"):
            raise RuntimeError("--qkv-block／--qkv-transfer 只能搭配 --mode qkv")
        args.mode = "qkv"
    batch_size = select_batch_size(args.batch_size, family, model)
    if args.cpu_l2 and family != "mlp":
        raise RuntimeError("--cpu-l2 applies to MLP models only")
    generation = family == "full_transformer" and (model / "generation.txt").is_file()
    lab03 = family == "full_transformer" and (model / "lab03_reference.txt").is_file()
    supports_gem5 = family in ("full_transformer", "mlp") and not (generation or lab03)
    backend = args.backend or choose("選擇執行方式：", [
        ("CPU (gem5；MLP 可選 1／4 核心)", "cpu"),
        ("加速器 (SystemC)", "accelerator"),
        ("兩者都跑並比較", "both"),
    ] if supports_gem5 else [("加速器 (SystemC；程式會輸出主機 CPU 參考結果)", "accelerator")])
    if backend != "accelerator" and not supports_gem5:
        raise RuntimeError(f"{family} 尚無 gem5 CPU 工作負載")
    if backend in ("cpu", "both") and args.cpu_platform == "desktop-haswell":
        if args.cpu != "o3" or args.cpu_l2 is not None:
            raise RuntimeError("desktop-haswell 使用 o3 與固定私有 L2；minor／--cpu-l2 請搭配 --cpu-platform legacy")
    if backend in ("cpu", "both") and args.cpu_platform == "legacy" and args.cpu_clock_mode != "matched":
        raise RuntimeError("legacy 只支援 --cpu-clock-mode matched")
    cpu_cores = args.cpu_cores or 1
    if backend == "accelerator" and args.cpu_cores is not None:
        raise RuntimeError("--cpu-cores 需要 --backend cpu 或 both")
    if backend == "cpu" and args.cores is not None:
        if args.cores == 2:
            raise RuntimeError("gem5 CPU 核心數只支援 1 或 4")
        if args.cpu_cores is not None and args.cpu_cores != args.cores:
            raise RuntimeError("CPU 模式的 --cores 與 --cpu-cores 不可不同")
        cpu_cores = args.cores
    elif backend in ("cpu", "both") and family == "mlp" and args.cpu_cores is None and args.backend is None:
        cpu_cores = choose("選擇 gem5 CPU 核心數：", [("1 core / 1 thread", 1),
                                                       ("4 core / 4 threads，沿 batch 分工", 4)])
    if backend in ("cpu", "both") and family != "mlp" and cpu_cores != 1:
        raise RuntimeError("四核 CPU 平行工作負載目前只支援 MLP；Transformer 仍為單核")
    cores = 1
    if args.compare_cores:
        if backend != "accelerator" or args.cores is not None:
            raise RuntimeError("--compare-cores 請搭配 --backend accelerator，且不另指定 --cores")
        args.cores = 4
    if backend != "cpu":
        if family == "mlp":
            if args.cores == 2:
                raise RuntimeError("MLP 加速器目前只支援 1 或 4 核")
            four_core = (model / "model.json").is_file()
            if args.cores == 4 and not four_core:
                raise RuntimeError("此 MLP 缺少 model.json，無法產生 4-core 指令")
            choices = [("1 core", 1)] + ([("4 core + NoC", 4)] if four_core else [])
            cores = args.cores or choose("選擇加速器核心數：", choices)
        elif family == "full_transformer":
            cores = args.cores or (1 if args.backend else choose("選擇 Transformer 加速器核心數：", [
                ("1 core", 1), ("2 cores（可選 QKV 切分）", 2), ("4 cores（可選 QKV 切分）", 4),
            ]))
        elif args.cores not in (None, 1):
            raise RuntimeError("此加速器模型只支援單核")
    mode = args.mode
    block_split = None
    if args.block_split is not None:
        if family != "full_transformer" or backend == "cpu" or generation or is_bf16_transformer(model):
            raise RuntimeError("--block-split 只適用於 FP32 Transformer 加速器 prefill")
        if cores not in (2, 4):
            raise RuntimeError("--block-split 請搭配 --cores 2 或 --cores 4")
        parts = args.block_split.split(",")
        if len(parts) != cores or any(not part.isascii() or not part.isdecimal() or int(part) < 1 for part in parts):
            raise RuntimeError("--block-split 每核需要一個正整數")
        block_split = [int(part) for part in parts]
        if mode not in (None, "baseline"):
            raise RuntimeError("--block-split 需要 baseline 模式")
        mode = "baseline"
    partition, alpa_profile = select_partition_mode(args, family, backend, cores)
    if family == "full_transformer":
        bf16 = is_bf16_transformer(model)
        tiled = (model / "tiled_projections.txt").is_file()
        if tiled:
            valid = ("baseline",) if backend == "cpu" else ("qkv",)
            mode = mode or ("baseline" if backend == "cpu" else "qkv")
        elif generation or lab03:
            valid = ("baseline",)
        elif bf16:
            valid = ("bf16",)
        else:
            valid = ("baseline", "resident", "fused", "qkv")
        if generation or lab03:
            mode = mode or "baseline"
        if mode is None and backend != "cpu":
            mode = choose("選擇加速器模式：", [(item, item) for item in valid])
        mode = mode or ("bf16" if bf16 else "resident")
        if mode not in valid:
            raise RuntimeError(f"此模型只支援模式：{', '.join(valid)}")
    elif family == "weight_reuse":
        if mode is None:
            mode = choose("選擇權重重用模式：", [(item, item) for item in
                                                  ("baseline", "resident", "replacement")])
        if mode not in ("baseline", "resident", "replacement"):
            raise RuntimeError("權重重用只支援 baseline、resident、replacement")
    elif mode is not None:
        raise RuntimeError("此模型沒有 --mode 選項")

    period_ps = clock_period_ps()
    qkv_block = None
    if mode == "qkv":
        if backend == "cpu":
            raise RuntimeError("QKV 切分需要 --backend accelerator 或 both")
        if period_ps != 1000:
            raise RuntimeError("QKV 執行器目前固定 1 ns clock，請設定 kClockPeriodPs=1000")
        config = json.loads((model / "model.json").read_text())
        qkv_block = args.qkv_block if args.qkv_block is not None else config["layers"] - 1
        if not 0 <= qkv_block < config["layers"]:
            raise RuntimeError("--qkv-block 超出模型層數")
        if config["heads"] % cores:
            raise RuntimeError("QKV 核心數必須整除 attention heads")
    if backend != "cpu" and family != "full_transformer" and period_ps != 1000:
        raise RuntimeError("這些加速器範例目前固定 1 ns clock；請設回 1000 ps 才能同時脈比較")
    print(f"\n模型：{model.name}")
    if batch_size is not None:
        print(f"本次 batch size：{batch_size}")
    if backend in ("cpu", "both"):
        cpu_ghz = 3.2 if args.cpu_clock_mode == "base" else 1e3 / period_ps
        print(f"CPU：gem5 {args.cpu}，{cpu_cores} core / {cpu_cores} thread，"
              f"{args.cpu_platform}，{cpu_ghz:g} GHz")
    if backend in ("accelerator", "both"):
        detail = (f"；Block {qkv_block} QKV 切分（固定四個實體 core）" if mode == "qkv" else
                  "；依序執行 block stages，透過 DRAM 交接" if block_split else
                  " + NoC" if family == "mlp" and cores == 4 else
                  "；只使用 Core 0，未切分" if family == "full_transformer" and cores > 1 else "")
        print(f"加速器：{cores} core，{1e3 / period_ps:g} GHz" + detail)
        if family == "mlp" and cores == 4:
            selection_label = ("手動逐層切分" if args.layer_strategies is not None else
                               "指定 JSON 切分計畫" if args.partition_plan is not None else
                               "Alpa 全候選實測後執行最佳計畫" if alpa_profile else
                               "Alpa 依估計成本直接執行最佳計畫" if partition == "auto" else partition)
            print("切分模式：" + selection_label)
    if batch_size is not None:
        model = prepare_batch_model(model, batch_size,
                                    export_tensors=backend != "accelerator" or cores == 1)
    if args.compare_cores:
        compare_qkv_cores(model, qkv_block, args.qkv_transfer or "direct", period_ps)
        return
    cpu_report = cpu(family, model, args.cpu, args.cpu_profile, args.cpu_l2, cpu_cores,
                     args.cpu_platform, args.cpu_clock_mode) if backend in ("cpu", "both") else None
    accelerator_report = accelerator(family, model, cores, mode, partition,
                                     args.layer_strategies, args.partition_plan,
                                     alpa_profile, block_split, qkv_block,
                                     args.qkv_transfer or "direct") if backend in ("accelerator", "both") else None
    show_summary(cpu_report, accelerator_report, period_ps)


if __name__ == "__main__":
    try:
        # SystemC/gem5 use Linux. Keep the same entry point in PowerShell and WSL.
        if sys.platform == "win32" and not any(arg in sys.argv[1:] for arg in ("--help", "-h", "--list")):
            linux_script = subprocess.check_output(
                ["wsl", "-d", "Ubuntu-24.04", "--exec", "wslpath", "-a", Path(__file__).resolve().as_posix()],
                text=True, encoding="utf-8").strip()
            raise SystemExit(subprocess.call(["wsl", "-d", "Ubuntu-24.04", "--exec", "python3", linux_script, *sys.argv[1:]]))
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
        print(f"\n執行失敗：{error}", file=sys.stderr)
        sys.exit(1)
