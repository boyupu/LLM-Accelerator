"""Minimal batch-32 integration check for serial MLP instruction schedules."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile

from compile_plan import compile_model
from generate_4core_noc import random_model
from mlp_batch import with_batch_size
from partition import CostModel, path_cost, select_strategies, validate_model
from profile_partitions import profile_model


def execute(runner, folder, *args):
    result = subprocess.run([str(runner), str(folder), *map(str, args)],
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise AssertionError(result.stdout[-3000:] + result.stderr[-3000:])


def verify(single, multi):
    with tempfile.TemporaryDirectory(prefix="mlp_batch32_") as temporary:
        root = Path(temporary)
        source = root / "model.json"
        model = with_batch_size(random_model([17, 33, 9, 5]), 32)
        validate_model(model)
        source.write_text(json.dumps(model))
        # Different real inputs catch accidental repetition of sample zero.
        assert len({tuple(row) for row in model["input"]}) == 32
        cost = CostModel.load()
        chosen, _ = select_strategies(model, cost)
        single_model = dict(model, batch_size=1, input=model["input"][0])
        assert path_cost(model, chosen, cost) == 32 * path_cost(single_model, chosen, cost)
        folder = root / "manual"
        with contextlib.redirect_stdout(io.StringIO()):
            compile_model(source, folder, layer_strategies="output4,input4,input2")
        execute(multi, folder)
        metrics = json.loads((folder / "comparison_4core.json").read_text())
        assert metrics["pass"] and metrics["batch_size"] == 32
        assert len((folder / "output_4core.bin").read_bytes()) == 32 * 5 * 4
        assert {p["sample"] for p in metrics["phase_timings"]} == set(range(32))
        for memory in metrics["core_memory"]:
            assert memory["peak_weight_bank_bytes"] <= 16384
            assert memory["peak_input_scratch_bytes"] <= 4096
            assert memory["peak_output_scratch_bytes"] <= 4096
        execute(single, folder, "--bounded", root / "single_report")
        single_metrics = json.loads((root / "single_report/comparison.json").read_text())
        assert single_metrics["pass"] and single_metrics["batch_size"] == 32
        print("32 distinct samples, mixed sharding, all outputs and bounded single-core PASS")
        with contextlib.redirect_stdout(io.StringIO()):
            profile = profile_model(source, root / "profile", multi)
            plan = compile_model(source, root / "selected", profile_path=profile)
        execute(multi, root / "selected")
        selected = json.loads((root / "selected/comparison_4core.json").read_text())
        assert selected["pass"] and selected["batch_size"] == 32
        assert abs(selected["modeled_ns"] - plan["selection_cost_cycles"]) < 1e-6
        print(f"Batch-32 profiling composition + full replay PASS: {selected['modeled_ns']:g} cycles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--multi", type=Path, required=True)
    args = parser.parse_args()
    verify(args.single.resolve(), args.multi.resolve())
