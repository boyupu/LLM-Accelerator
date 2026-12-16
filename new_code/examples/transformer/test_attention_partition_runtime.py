"""Run the Attention partition regression with a built run_qkv executable."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from attention_partition import STRATEGIES, compile_plan


def check_case(root, runner, width, tokens, tiled, heads=4):
    model = root / "model"
    subprocess.run([sys.executable, str(Path(__file__).with_name("generate_full.py")), "--output", str(model),
                    "--layers", "2", "--width", str(width), "--heads", str(heads), "--hidden", str(width * 2),
                    "--tokens", *map(str, range(tokens)), *(["--tiled-projections"] if tiled else [])],
                   check=True, stdout=subprocess.DEVNULL)
    for count in (1, 2, 4):
        reports = {}
        for strategy in STRATEGIES if heads % count == 0 else ("queries",):
            plan = root / f"{strategy}_{count}core"
            compile_plan(model, plan, 0, count, strategy)
            result = subprocess.run([str(runner), "."], cwd=plan, text=True, capture_output=True)
            if result.returncode:
                raise AssertionError(result.stdout[-4000:] + result.stderr[-4000:])
            report = json.loads((plan / "qkv_comparison.json").read_text())
            reports[strategy] = report
            assert report["pass"] and report["max_abs_error"] <= 1e-5
            assert report["attention_partition"] == strategy
            qkv_cores = min(heads, count)
            assert report["qkv_cores"] == qkv_cores
            assert report["attention_cores"] == (1 if strategy == "qkv-only" else count)
            assert report["qkv_macs_per_core"] == [tokens * width * (3 * width // qkv_cores)] * qkv_cores + [0] * (4 - qkv_cores)
            layout = json.loads((plan / "context_layout.json").read_text())
            slices = layout["slices_by_producer_core"]
            assert len(slices) == count
            assert layout["shape"] == [tokens, heads, width // heads]
            offsets = sorted(item["offset_bytes"] for core in slices for item in core)
            assert offsets == list(range(0, tokens * width * 4, layout["slice_length_bytes"]))
            for core, items in enumerate(slices):
                for item in items:
                    token, head = item["token"], item["head"]
                    assert item["offset_bytes"] == (token * width + head * (width // heads)) * 4
                    if strategy in ("heads", "heads-direct"):
                        assert core == head // (heads // count)
                    if strategy == "qkv-only":
                        assert core == 0
            if strategy == "queries":
                for token in range(tokens):
                    assert sum(any(item["token"] == token for item in core) for core in slices) == 1
            allocated_macs = [sum(2 * (width // heads) * (item["token"] + 1) for item in items) for items in slices]
            assert report["attention_macs_per_core"] == allocated_macs + [0] * (4 - count)
            if tiled:
                for core in report["core_memory"]:
                    assert core["peak_weight_bank_bytes"] <= 16384
                    assert core["peak_input_scratch_bytes"] <= 4096
                    assert core["peak_output_scratch_bytes"] <= 4096
        if "heads" in reports:
            staged, direct = (sum(p["dram_bytes"] for p in reports[mode]["phases"][1:-1])
                              for mode in ("heads", "heads-direct"))
            assert staged - direct == 8 * tokens * width * 4
        assert len({r["checked_tensors"] for r in reports.values()}) == 1
    print(f"width={width}, tokens={tokens}, heads={heads}: tensors, ownership, per-core MACs and traffic PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    runner = parser.parse_args().runner.resolve()
    with tempfile.TemporaryDirectory(prefix="attention_partition_") as folder:
        root = Path(folder)
        check_case(root / "tiny", runner, 8, 1, False)
        check_case(root / "tiled", runner, 64, 5, True)
        check_case(root / "two_heads", runner, 16, 7, False, heads=2)


if __name__ == "__main__":
    main()
