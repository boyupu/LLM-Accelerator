#!/usr/bin/env python3
"""Compile single/output/input sharding plans for the existing four-core MLP.

Example: python3 compile_plan.py --model model/mlp_16_32_8 --output .runs/mlp_plan
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

from partition import CostModel, lower_plan, parse_strategy, select_strategies, validate_model, validate_profile
from prepare_topology_run import remap_directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlp"))
from generate import generate


def compile_model(model_path, folder, strategy="auto", layer_strategies=None, plan_path=None, cost_path=None,
                  profile_path=None, transport="broadcast", topology="2x2"):
    model_path = Path(model_path).resolve()
    if model_path.is_dir():
        model_path /= "model.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    validate_model(model)
    cost = CostModel.load(json.loads(Path(cost_path).read_text(encoding="utf-8")) if cost_path else None)
    measured = json.loads(Path(profile_path).read_text(encoding="utf-8")) if profile_path else None
    if measured is not None:
        validate_profile(model, cost, measured)
    requested = None
    if plan_path:
        config = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        entries = config["layers"]
        requested = []
        for entry in entries:
            axis = entry["strategy"]
            cores = entry.get("cores", 1 if axis == "single" else 4)
            if axis == "single" and cores != 1:
                raise ValueError("single strategy must use one core")
            requested.append(parse_strategy("single" if axis == "single" else f"{axis}{cores}"))
    elif layer_strategies:
        requested = [parse_strategy(item.strip()) for item in layer_strategies.split(",")]
    elif strategy != "auto":
        requested = [parse_strategy(strategy)] * len(model["layers"])
    strategies, audit = select_strategies(model, cost, requested, measured)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # Invalidate the previous executable before updating its tensors/programs.
    (folder / "execution_plan.txt").unlink(missing_ok=True)
    if model_path != folder / "model.json":
        shutil.copy2(model_path, folder / "model.json")
    # Reuse the complete-model, unsharded FP32 reference and tensor exporter.
    generate(folder)
    (folder / "partition_plan.json").write_text('{"status": "compiling"}\n', encoding="ascii")
    if measured is not None:
        (folder / "profiled_costs.json").write_text(json.dumps(measured, indent=2) + "\n", encoding="ascii")
    plan = lower_plan(folder, model, strategies, cost, audit if requested is None else [], measured, transport)
    # Plans are generated with logical core IDs.  Store physical node IDs so a
    # default runner invocation uses the compact 2x2 placement consistently.
    remap_directory(folder, topology)
    print("\nPartition plan: " + " -> ".join(item.name for item in strategies))
    print(f"Estimated cycles: {plan['estimated_cycles']}; NoC payload: {plan['noc_payload_bytes']} bytes")
    print(f"Selection cost: {plan['selection_cost_cycles']} cycles ({plan['selection_cost_source']})")
    print(f"Plan: {folder / 'partition_plan.json'}")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Source model directory or model.json")
    parser.add_argument("--output", type=Path, required=True, help="Generated execution directory")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--strategy", choices=("auto", "single", "output2", "output4", "input2", "input4"), default="auto")
    options.add_argument("--layer-strategies", help="One comma-separated strategy per layer, e.g. output4,input4")
    options.add_argument("--plan", type=Path, help="JSON with layers containing strategy and cores")
    parser.add_argument("--cost-model", type=Path, help="JSON overrides for analytical cost and capacity parameters")
    parser.add_argument("--profile-costs", type=Path, help="Complete measured per-layer and reshard cost table")
    parser.add_argument("--transport", choices=("unicast", "broadcast"), default="broadcast",
                        help="Use one NoC multicast packet for complete-vector fan-out boundaries")
    parser.add_argument("--topology", choices=("1x4", "2x2"), default="2x2",
                        help="Physical mesh placement written into generated NoC instructions (default: 2x2)")
    args = parser.parse_args()
    compile_model(args.model, args.output, args.strategy, args.layer_strategies, args.plan, args.cost_model,
                  args.profile_costs, args.transport, args.topology)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Partition compilation failed: {error}", file=sys.stderr)
        sys.exit(1)
