"""Focused SystemC capacity checks: tiling, overflow rejection and profiling.

Run after building run_mlp_4core_noc. Uses temporary models, never source data.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile

from compile_plan import compile_model
from generate_4core_noc import random_model
from profile_partitions import profile_model


def execute(runner, folder, expected_error=None):
    result = subprocess.run([str(runner), str(folder)], capture_output=True, text=True, timeout=120)
    if expected_error:
        if result.returncode == 0 or expected_error not in result.stdout + result.stderr:
            raise AssertionError(result.stdout[-2000:] + result.stderr[-2000:])
        if (folder / "comparison_4core.json").exists():
            raise AssertionError("A failed run left stale successful metrics")
        return None
    if result.returncode:
        raise AssertionError(result.stdout[-2000:] + result.stderr[-2000:])
    metrics = json.loads((folder / "comparison_4core.json").read_text())
    assert metrics["pass"] and metrics["memory_profile"] == "bounded-array-v2"
    for core in metrics["core_memory"]:
        assert core["peak_weight_bank_bytes"] <= 16384
        assert core["peak_input_scratch_bytes"] <= 4096
        assert core["peak_output_scratch_bytes"] <= 4096
    return metrics


def verify(runner):
    runner = Path(runner).resolve()
    with tempfile.TemporaryDirectory(prefix="mlp-bounded-") as directory:
        root = Path(directory)
        model = random_model([1024, 513, 129, 20])
        source = root / "model.json"
        source.write_text(json.dumps(model))
        folder = root / "mixed"
        with contextlib.redirect_stdout(io.StringIO()):
            plan = compile_model(source, folder, layer_strategies="output4,input4,input2")
        result = execute(runner, folder)
        expected_bytes = sum(len(layer["weight"]) * len(layer["bias"]) * 4 for layer in model["layers"])
        assert sum(core["weight_read_bytes"] for core in result["core_memory"]) == expected_bytes
        assert max(core["peak_weight_bank_bytes"] for core in result["core_memory"]) == 16384
        assert max(core["peak_input_scratch_bytes"] for core in result["core_memory"]) == 4096
        assert sum(core["weight_read_requests"] for core in result["core_memory"]) > 4 * len(model["layers"])
        assert plan["layers"][0]["shards"][0]["weight_tiles"] == 34  # 31 rows/tile plus a one-row tail.
        print(f"Mixed/uneven 1024->513->129->20 PASS: {result['modeled_ns']:g} cycles; "
              f"peak bank=16384 B, input=4096 B, weight reads={sum(c['weight_read_requests'] for c in result['core_memory'])}")

        input_file = folder / plan["phases"][0]["instructions"]["0"]
        original = input_file.read_text()
        assert "ARRAY IN 0 1024 0" in original
        try:
            input_file.write_text(original.replace("ARRAY IN 0 1024 0", "ARRAY IN 0 1025 0", 1))
            execute(runner, folder, "DMA: Array transfer exceeds 4 KiB MLP scratch capacity")
        finally:
            input_file.write_text(original)
        compute = next(item for item in plan["phases"] if item["kind"] == "compute")
        program = folder / compute["instructions"]["0"]
        original = program.read_text()
        assert "ARRAY IS 1024 129 " in original
        try:
            lines = original.splitlines()
            words = lines[0].split()
            words[3], words[6] = "1025", str(1024 * 1025 * 4)
            lines[0] = " ".join(words)
            program.write_text("\n".join(lines) + "\n")
            execute(runner, folder, "MLP input/output exceeds 4 KiB scratch capacity")
        finally:
            program.write_text(original)
        manifest = folder / "execution_plan.txt"
        original = manifest.read_text()
        try:
            rows = original.splitlines()
            rows[0] = rows[0].replace("MLP_PLAN 2", "MLP_PLAN 1")
            del rows[1]
            manifest.write_text("\n".join(rows) + "\n")
            execute(runner, folder, "Legacy unbounded MLP plan")
        finally:
            manifest.write_text(original)
        print("Oversized DMA, oversized Array output and legacy-plan rejection PASS")

        small = root / "small.json"
        small.write_text(json.dumps(random_model([17, 33, 9])))
        with contextlib.redirect_stdout(io.StringIO()):
            costs = profile_model(small, root / "profile", runner)
            selected = compile_model(small, root / "selected", profile_path=costs)
        measured = execute(runner, root / "selected")
        assert abs(measured["modeled_ns"] - selected["selection_cost_cycles"]) < 1e-6
        print(f"Bounded profile + selected full model PASS: {measured['modeled_ns']:g} cycles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    verify(parser.parse_args().runner)
