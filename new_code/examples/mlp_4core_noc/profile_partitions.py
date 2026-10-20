#!/usr/bin/env python3
"""Measure each feasible layer strategy once, plus all boundary conversions.

Independent probes use reference activations to isolate costs. After profiling,
compile and run the selected full model separately for end-to-end verification.
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys

from generate_4core_noc import generate
from partition import (CANDIDATES, CostModel, boundary_phases, dma, feasible,
                       lower_plan, model_signature, phase, ranges, save_floats,
                       select_strategies, shape, validate_model, validate_profile)
from mlp_batch import input_samples, sample_model


class ProfileSchedule:
    def __init__(self, folder, model, cost):
        self.folder = folder
        self.cost = cost
        self.rows = [f"MLP_PLAN 2 4 {len(model['layers'])}",
                     f"MEMORY {cost.weight_bank_bytes} {cost.input_scratch_bytes} {cost.output_scratch_bytes}"]
        for index in range(len(model["layers"])):
            rows, cols = shape(model, index)
            # A profiling layer contains all candidates, not one inference plan.
            # Nominal labels satisfy the runtime format; profile_index is the
            # authoritative mapping from phase indices to measured strategies.
            self.rows.append(f"LAYER {index + 1} {rows} {cols} single")
        self.phases = []

    def add(self, item, tensor_prefix=None):
        index = len(self.phases)
        files = {}
        programs = {}
        for core, lines in item["programs"].items():
            program = []
            for line in lines:
                words = line.split()
                if tensor_prefix:
                    if words[0] == "DRAM":
                        words[2] = f"{tensor_prefix}/{words[2]}"
                    elif words[0] == "ARRAY":
                        words[4] = f"{tensor_prefix}/{words[4]}"
                program.append(" ".join(words))
            filename = f"profile_p{index:05d}_c{core}.txt"
            (self.folder / filename).write_text("\n".join(program) + "\n", encoding="ascii")
            files[str(core)] = filename
            programs[core] = program
        timed = dict(item, programs=programs)
        timeout = max(10000, self.cost.phase(timed) * 16 + 1000)
        self.rows.append(f"PHASE {item['layer']} {item['kind']} {timeout} {len(files)} " +
                         " ".join(f"{core} {file}" for core, file in files.items()))
        self.phases.append({"layer": item["layer"], "kind": item["kind"], "instructions": files})
        return index

    def publish(self, index):
        (self.folder / "profile_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="ascii")
        (self.folder / "plan_idle.txt").write_text("# Profiling starts with idle controllers.\n", encoding="ascii")
        (self.folder / "partition_plan.json").write_text(json.dumps({
            "mode": "cost_profiling", "note": "Independent probes; aggregate runtime is not inference latency. Nominal layer labels do not describe candidate choices; use profile_index.json.",
            "profile_index": "profile_index.json", "phases": self.phases,
        }, indent=2) + "\n", encoding="ascii")
        (self.folder / "execution_plan.txt").write_text("\n".join(self.rows) + "\n", encoding="ascii")


def seed_layout(folder, number, values, strategy):
    """Materialize a layout before timing a boundary; preparation is excluded."""
    slices = ranges(len(values), strategy.cores) if strategy.axis == "output" else [(0, len(values))]
    programs = {}
    seed_folder = folder / "seeds"
    seed_folder.mkdir(exist_ok=True)
    for core, (start, end) in enumerate(slices):
        if start == end:
            continue
        count = end - start
        name = f"seeds/l{number}_{strategy.name}_c{core}"
        save_floats(folder / f"{name}.bin", values[start:end])
        save_floats(folder / f"{name}_zero.bin", [0.0] * count)
        programs[core] = [f"DRAM 1 {name}.bin 0 {count * 4}",
                          dma("DRAM READ 0", "VECTOR IN 0", count),
                          f"DRAM 1 {name}_zero.bin 0 {count * 4}",
                          dma("DRAM READ 0", "VECTOR WEIGHT 0", count), f"VECTOR ADD {count}"]
    return phase(number, "input", programs)


def prepare_profile(model_path, folder, cost):
    model_path = Path(model_path).resolve()
    if model_path.is_dir():
        model_path /= "model.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    validate_model(model)
    select_strategies(model, cost)  # Reject a model with no feasible candidates before writing.
    folder.mkdir(parents=True, exist_ok=True)
    if model_path != folder / "model.json":
        shutil.copy2(model_path, folder / "model.json")
    generate(folder)
    reference = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    schedule = ProfileSchedule(folder, model, cost)
    index_data = {"layers": [], "boundaries": []}
    for index, layer in enumerate(model["layers"]):
        number = index + 1
        values = model["input"] if index == 0 else reference[f"layer{index}"]
        candidates = [item for item in CANDIDATES if feasible(model, index, item, cost)]
        entry = {"layer": number, "candidates": {},
                 "skipped": [item.name for item in CANDIDATES if item not in candidates]}
        for strategy in candidates:
            relative = f"probes/l{number:03d}/{strategy.name}"
            probe_folder = folder / relative
            probe_folder.mkdir(parents=True, exist_ok=True)
            probe = {"name": f"profile_l{number}_{strategy.name}", "dtype": "float32",
                     "input": values, "layers": [layer]}
            save_floats(probe_folder / "bias1.bin", layer["bias"])
            lowered = lower_plan(probe_folder, probe, [strategy], cost, [])
            groups = {"input": [], "local": [], "terminal": []}
            for probe_phase in lowered["phases"]:
                programs = {int(core): (probe_folder / file).read_text(encoding="ascii").splitlines()
                            for core, file in probe_phase["instructions"].items()}
                phase_index = schedule.add(phase(number, probe_phase["kind"], programs,
                                                 probe_phase["noc_bytes"]), relative)
                kind = probe_phase["kind"]
                groups["input" if kind == "input" else "terminal" if kind in ("gather", "export") else "local"].append(phase_index)
            entry["candidates"][strategy.name] = dict(groups, output_file=f"{relative}/output_4core.bin")
        index_data["layers"].append(entry)
        if index < len(model["layers"]) - 1:
            next_candidates = [item for item in CANDIDATES if feasible(model, index + 1, item, cost)]
            boundary = {"after_layer": number, "transitions": {}}
            length = len(layer["bias"])
            next_cols = shape(model, index + 1)[1]
            for previous in candidates:
                for following in next_candidates:
                    schedule.add(seed_layout(folder, number, reference[f"layer{number}"], previous))
                    indices = [schedule.add(item) for item in boundary_phases(index, length, previous, following, next_cols)]
                    boundary["transitions"][f"{previous.name}->{following.name}"] = indices
            index_data["boundaries"].append(boundary)
    # Leave a complete final output where the existing runner expects it. All
    # probe outputs are checked separately below; this phase is not a cost sample.
    final_length = len(model["layers"][-1]["bias"])
    schedule.add(phase(len(model["layers"]), "export", {0: [
        dma("DMA K_BUFFER 0", "DRAM WRITE 0", final_length),
        f"DRAM 0 output_4core.bin 0 {final_length * 4}"]}))
    schedule.publish(index_data)
    return model, reference, index_data


def collect_costs(folder, model, reference, index_data, cost):
    result = json.loads((folder / "comparison_4core.json").read_text(encoding="utf-8"))
    if not result.get("pass"):
        raise RuntimeError("Profiling harness failed numerical verification")
    if result.get("dram_profile") != "shared-bandwidth-v1":
        raise RuntimeError("Profiling requires the shared-bandwidth DRAM runner; rebuild it first")
    timings = result["phase_timings"]

    def cycles(indices):
        return int(round(sum(timings[index]["ns"] for index in indices)))  # Runner clock: 1 ns/cycle.

    measured = {"version": 1, "units": "cycles", "clock_period_ps": 1000,
                "dram_profile": "shared-bandwidth-v1",
                "startup_cycles": int(round(result["modeled_ns"] - sum(item["ns"] for item in timings))),
                "model_signature": model_signature(model), "cost_model": asdict(cost),
                "profile_directory": str(folder),
                "method": "One isolated compute probe per feasible layer strategy; every feasible adjacent-strategy conversion measured separately. Probe setup and intermediate exports excluded from selection cost.",
                "layers": [], "boundaries": []}
    print("\n=== Alpa 逐層實測成本（SystemC cycles） ===")
    print(f"{'Layer':>5} {'Strategy':>10} {'Input':>8} {'Compute+Reduce':>15} {'Local cost':>11} {'Final export':>13}")
    for index, entry in enumerate(index_data["layers"]):
        candidates = {}
        expected = reference[f"layer{index + 1}"]
        for name, groups in entry["candidates"].items():
            raw = (folder / groups["output_file"]).read_bytes()
            if len(raw) != len(expected) * 4:
                raise RuntimeError(f"Profiling output size mismatch: layer {index + 1}, {name}")
            actual = struct.unpack(f"<{len(expected)}f", raw)
            errors = [abs(got - target) for got, target in zip(actual, expected)]
            if any(not math.isfinite(value) for value in actual) or max(errors) > 1e-5:
                raise RuntimeError(f"Profiling output mismatch: layer {index + 1}, {name}")
            input_cycles = cycles(groups["input"])
            execution_cycles = cycles(groups["local"])
            terminal_cycles = cycles(groups["terminal"]) if index == len(model["layers"]) - 1 else 0
            local_cycles = execution_cycles + (input_cycles if index == 0 else 0)
            candidates[name] = {"input_cycles": input_cycles, "execution_cycles": execution_cycles,
                                "local_cycles": local_cycles, "terminal_cycles": terminal_cycles,
                                "max_abs_error": max(errors), "pass": True}
            print(f"{index + 1:>5} {name:>10} {input_cycles:>8} {execution_cycles:>15} {local_cycles:>11} {terminal_cycles:>13}")
        measured["layers"].append({"layer": index + 1, "candidates": candidates, "skipped": entry["skipped"]})
        if entry["skipped"]:
            print(f"Layer {index + 1} 容量不符而略過：{', '.join(entry['skipped'])}")
    for boundary in index_data["boundaries"]:
        measured["boundaries"].append({"after_layer": boundary["after_layer"], "transitions": {
            key: {"cycles": cycles(indices)} for key, indices in boundary["transitions"].items()}})
    validate_profile(model, cost, measured)
    target = folder / "profiled_costs.json"
    target.write_text(json.dumps(measured, indent=2) + "\n", encoding="ascii")
    print(f"\n成本表：{target}")
    return target


def profile_model(model_path, folder, runner):
    folder = Path(folder).resolve()
    runner = Path(runner).resolve()
    cost = CostModel.load()
    # Invalidate previous measurements before starting a new profiling run.
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "profiled_costs.json").unlink(missing_ok=True)
    source = Path(model_path).resolve()
    if source.is_dir():
        source /= "model.json"
    batched = json.loads(source.read_text(encoding="utf-8"))
    validate_model(batched)
    batch = len(input_samples(batched))
    if batch > 1:
        # All current operations have data-independent cycle counts. Measure
        # one sample, then compose B serial samples with one startup, exactly
        # as the batch manifest does. Full execution still checks every sample.
        probe = folder / "serial_sample_probe"
        probe.mkdir(exist_ok=True)
        probe_source = probe / "model.json"
        probe_source.write_text(json.dumps(sample_model(batched)) + "\n", encoding="ascii")
        measured = json.loads(profile_model(probe_source, probe, runner).read_text(encoding="utf-8"))
        for layer in measured["layers"]:
            for candidate in layer["candidates"].values():
                for key in ("input_cycles", "execution_cycles", "local_cycles", "terminal_cycles"):
                    candidate[key] *= batch
        for boundary in measured["boundaries"]:
            for transition in boundary["transitions"].values():
                transition["cycles"] *= batch
        measured.update(model_signature=model_signature(batched), batch_size=batch,
                        measurement_batch_size=1, batch_execution="serial_samples",
                        profile_directory=str(folder),
                        method="One sample measured per layer candidate and boundary; data-independent cycle costs multiplied by batch_size for serial execution. Startup charged once. All batch outputs checked by the selected full-model run.")
        validate_profile(batched, cost, measured)
        target = folder / "profiled_costs.json"
        target.write_text(json.dumps(measured, indent=2) + "\n", encoding="ascii")
        print(f"Serial batch {batch}: composed measured costs saved to {target}")
        return target
    print("\n[Alpa] 正在建立逐層候選與層間轉換的量測排程…", flush=True)
    model, reference, index_data = prepare_profile(model_path, folder, cost)
    probes = sum(len(entry["candidates"]) for entry in index_data["layers"])
    edges = sum(len(entry["transitions"]) for entry in index_data["boundaries"])
    print(f"\n[Alpa] 試跑 {probes} 個逐層切分候選、{edges} 個層間轉換；詳細輸出存入 profiling.log。", flush=True)
    log_path = folder / "profiling.log"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run([str(runner), str(folder)], stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"SystemC profiling failed; see {log_path}")
    return collect_costs(folder, model, reference, index_data, cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args()
    profile_model(args.model, args.output, args.runner)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as error:
        print(f"Partition profiling failed: {error}", file=sys.stderr)
        sys.exit(1)
