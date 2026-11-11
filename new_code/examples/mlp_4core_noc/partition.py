"""Static intra-op planner for the existing four-core, FP32 MLP simulator.

The cost model ranks generated instruction schedules; it is an analytical
estimate, not a calibrated simulator or an implementation of Alpa's compiler.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlp_batch import input_samples


@dataclass(frozen=True)
class Strategy:
    axis: str
    cores: int

    @property
    def name(self):
        return "single" if self.cores == 1 else f"{self.axis}{self.cores}"


CANDIDATES = (Strategy("output", 1), Strategy("output", 2),
              Strategy("output", 4), Strategy("input", 2), Strategy("input", 4))


def parse_strategy(name):
    aliases = {"output": "output4", "input": "input4"}
    name = aliases.get(name, name)
    for strategy in CANDIDATES:
        if strategy.name == name:
            return strategy
    raise ValueError(f"Unknown strategy {name!r}; use single, output2/4, input2/4")


def ranges(length, cores):
    """Balanced contiguous slices, including uneven tails and empty slices."""
    base, tail = divmod(length, cores)
    start = 0
    result = []
    for core in range(cores):
        end = start + base + (core < tail)
        result.append((start, end))
        start = end
    return result


@dataclass(frozen=True)
class CostModel:
    mac_lanes: int = 8
    array_pipeline: int = 5
    dram_base: int = 50
    dram_transfer_bytes: int = 128
    dram_transfer_cycles: int = 5
    dma_elements_per_cycle: int = 8
    dma_overhead: int = 5
    mesh_width: int = 8
    noc_lanes: int = 8
    noc_flit_cycles: int = 3
    vector_chunk: int = 128
    add_latency: int = 11
    add_overhead: int = 14
    silu_latency: int = 20
    silu_overhead: int = 23
    instruction_overhead: int = 3
    phase_overhead: int = 5
    max_vector_elements: int = 2048
    execution_profile_version: int = 3
    weight_bank_bytes: int = 16384
    input_scratch_bytes: int = 4096
    output_scratch_bytes: int = 4096
    weight_fill_overhead: int = 5
    weight_fill_elements_per_cycle: int = 64
    # Optional admission limit for total shard size. Actual weight reads are
    # tiled through weight_bank_bytes, even when the shard is much larger.
    max_weight_shard_bytes: int | None = None

    @classmethod
    def load(cls, overrides=None):
        root = Path(__file__).resolve().parents[2]

        def constant(path, name):
            source = (root / path).read_text(encoding="utf-8")
            match = re.search(r"\b" + name + r"\s*=\s*(\d+)\s*;", source)
            if not match:
                raise ValueError(f"Cannot read hardware constant {path}:{name}")
            return int(match.group(1))

        array = "Core/ArrayUnit/array_params.h"
        dma = "Core/DMA/dma_params.h"
        noc = "NoC_sim/noc_utils.h"
        vec = "Core/VectorUnit/vector_params.h"
        values = dict(
            mac_lanes=constant(array, "MAC_LANES"),
            array_pipeline=constant(array, "COMPUTE_PIPELINE_CYCLES"),
            dram_base=constant("DRAM_sim/dram_params.h", "MLP_DRAM_BASE_CYCLES"),
            dram_transfer_bytes=constant("DRAM_sim/dram_params.h", "MLP_DRAM_TRANSFER_BYTES"),
            dram_transfer_cycles=constant("DRAM_sim/dram_params.h", "MLP_DRAM_TRANSFER_CYCLES"),
            dma_elements_per_cycle=min(constant(dma, "RBW"), constant(dma, "WBW")),
            dma_overhead=constant(dma, "overhead"),
            mesh_width=constant(noc, "MESH_WIDTH"),
            noc_lanes=constant(noc, "LANES"),
            noc_flit_cycles=constant(noc, "FLIT_CYCLE"),
            vector_chunk=constant(vec, "NUM_UNIT") * constant(vec, "PROCESS_NUM"),
            add_latency=constant(vec, "ADD_LATENCY"),
            add_overhead=constant(vec, "ELEMENTWISE_OVERHEAD"),
            silu_latency=constant(vec, "SILU_LATENCY"),
            silu_overhead=constant(vec, "SILU_OVERHEAD"),
            max_vector_elements=constant(vec, "NUM_UNIT") * constant(vec, "BUFFER_SIZE"),
            execution_profile_version=3,
            weight_bank_bytes=4 * constant(array, "RESIDENT_WEIGHT_ELEMENTS"),
            input_scratch_bytes=constant(array, "MLP_INPUT_SCRATCH_BYTES"),
            output_scratch_bytes=constant(array, "MLP_OUTPUT_SCRATCH_BYTES"),
            weight_fill_overhead=constant(array, "WEIGHT_BUF_OVERHEAD"),
            weight_fill_elements_per_cycle=constant(array, "RESIDENT_WRITE_ELEMENTS_PER_CYCLE"),
        )
        if overrides:
            if not isinstance(overrides, dict) or overrides.keys() - asdict(cls()).keys():
                raise ValueError("Cost model must be an object with known CostModel fields")
            for field in ("execution_profile_version", "weight_bank_bytes", "input_scratch_bytes", "output_scratch_bytes",
                          "dram_base", "dram_transfer_bytes", "dram_transfer_cycles"):
                if field in overrides and overrides[field] != values[field]:
                    raise ValueError(f"{field} must match the runtime hardware; change hardware constants and rebuild")
            values.update(overrides)
        result = cls(**values)
        for key, value in asdict(result).items():
            if key == "max_weight_shard_bytes" and value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"Cost parameter {key} must be a positive integer")
        return result

    def dram_transfer(self, bytes):
        return (bytes * self.dram_transfer_cycles + self.dram_transfer_bytes - 1) // self.dram_transfer_bytes

    def instruction_bus_cycles(self, line):
        words = line.split()
        if words[0] == "DRAM":
            return self.dram_transfer(int(words[-1]))
        if words[0] == "ARRAY":
            rows, cols = map(int, words[2:4])
            tile_rows = self.weight_bank_bytes // (4 * cols)
            return sum(self.dram_transfer(min(tile_rows, rows - first) * cols * 4)
                       for first in range(0, rows, tile_rows))
        return 0

    def instruction(self, line):
        words = line.split()
        if words[0] == "DRAM":
            cost = self.dram_base + self.dram_transfer(int(words[-1]))
        elif words[0] == "DMA":
            cost = self.dma_overhead + (int(words[-2]) + self.dma_elements_per_cycle - 1) // self.dma_elements_per_cycle
        elif words[0] == "ARRAY":
            rows, cols = map(int, words[2:4])
            if rows * 4 > self.input_scratch_bytes or cols * 4 > self.output_scratch_bytes:
                raise ValueError("Array dimensions exceed per-core MLP scratch capacity")
            tile_rows = self.weight_bank_bytes // (4 * cols)
            if tile_rows == 0:
                raise ValueError("A weight row cannot fit in the resident bank")
            cost = rows * ((cols + self.mac_lanes - 1) // self.mac_lanes) + self.array_pipeline
            for first in range(0, rows, tile_rows):
                elements = min(tile_rows, rows - first) * cols
                cost += (self.dram_base + self.dram_transfer(elements * 4)
                         + self.weight_fill_overhead
                         + (elements + self.weight_fill_elements_per_cycle - 1) // self.weight_fill_elements_per_cycle)
        elif words[0] == "VECTOR":
            length = int(words[2])
            if words[1] == "ADD":
                cost = ((length - 1) // self.vector_chunk) * self.add_latency + self.add_overhead
            else:
                cost = ((length - 1) // self.vector_chunk) * self.silu_latency + self.silu_overhead
        elif words[0] == "NOC":
            src = int(words[1])
            destinations = [int(dst) for dst in words[2].split(",")]
            # Router uses bytes as flit_size; service is charged at each hop.
            service = self.noc_flit_cycles + (4 * int(words[-1]) - 1) // self.noc_lanes
            # A multicast completes when its slowest branch completes.  The
            # SystemC NoC models shared prefixes and forks; this is only the
            # planner's conservative branch-latency estimate.
            cost = max(
                (abs(src % self.mesh_width - dst % self.mesh_width) +
                 abs(src // self.mesh_width - dst // self.mesh_width)) *
                (self.noc_flit_cycles + service) + 2
                for dst in destinations
            )
        else:
            raise ValueError(f"Unknown instruction in cost model: {line}")
        return cost + self.instruction_overhead

    def phase(self, phase):
        programs = [sum(self.instruction(line) for line in lines)
                    for lines in phase["programs"].values()]
        # One transfer per phase: sender -> network -> receiver form a chain.
        work = sum(programs) if phase["noc_bytes"] else max(programs)
        bus_work = sum(self.instruction_bus_cycles(line)
                       for lines in phase["programs"].values() for line in lines)
        # Shared bus lower bound, not a cycle-accurate replay of overlap/queues.
        if bus_work:
            work = max(work, self.dram_base + bus_work)
        return work + self.phase_overhead


def validate_model(model):
    if model.get("dtype") != "float32" or not model.get("input") or not model.get("layers"):
        raise ValueError("Expected a nonempty float32 MLP model")
    rows = len(input_samples(model)[0])
    for layer in model["layers"]:
        cols = len(layer["bias"])
        if not cols or len(layer["weight"]) != rows or any(len(row) != cols for row in layer["weight"]):
            raise ValueError("Weight shape must be [input_dim, output_dim]")
        if layer["activation"] not in ("silu", "none"):
            raise ValueError("Only silu and none activations are supported")
        rows = cols


def shape(model, index):
    layer = model["layers"][index]
    return len(layer["weight"]), len(layer["bias"])


def feasible(model, index, strategy, cost):
    rows, cols = shape(model, index)
    partitions = ranges(rows if strategy.axis == "input" else cols, strategy.cores)
    for start, end in partitions:
        if start == end:
            continue
        local_rows, local_cols = ((end - start, cols) if strategy.axis == "input" else (rows, end - start))
        if local_cols > cost.max_vector_elements:
            return False
        if 4 * local_rows > cost.input_scratch_bytes or 4 * local_cols > cost.output_scratch_bytes:
            return False
        if cost.max_weight_shard_bytes is not None and 4 * local_rows * local_cols > cost.max_weight_shard_bytes:
            return False
    return True


def phase(layer, kind, programs, noc_bytes=0):
    return {"layer": layer, "kind": kind, "programs": programs, "noc_bytes": noc_bytes}


def dma(src, dst, length, index=0):
    return f"DMA {src} {dst} {length} {index}"


def transfer(layer, kind, src, dst, source, target, length, source_offset=0, target_offset=0):
    """Serialize remote senders because DMA receive has no source matching."""
    return phase(layer, kind, {
        src: [dma(source, "NOC WRITE 0", length, source_offset),
              f"NOC {src} {dst} NOC WRITE 0 {target} 0 {length}"],
        dst: [dma("NOC READ 0", target, length, target_offset)],
    }, 4 * length)


def postprocess(length, activation, bias_file):
    lines = [f"DRAM 1 {bias_file} 0 {length * 4}",
             dma("DRAM READ 0", "VECTOR WEIGHT 0", length), f"VECTOR ADD {length}"]
    if activation == "silu":
        lines += [dma("VECTOR OUT 0", "VECTOR IN 0", length), f"VECTOR SILU {length}"]
    return lines


def layer_phases(model, index, strategy):
    number = index + 1
    rows, cols = shape(model, index)
    layer = model["layers"][index]
    slices = ranges(rows if strategy.axis == "input" else cols, strategy.cores)
    compute = {}
    initial = {}
    for core, (start, end) in enumerate(slices):
        if start == end:
            continue
        local_rows, local_cols = ((end - start, cols) if strategy.axis == "input" else (rows, end - start))
        initial[core] = [f"DRAM 1 plan_input_c{core}.bin 0 {local_rows * 4}",
                         dma("DRAM READ 0", "ARRAY IN 0", local_rows)]
        lines = [f"ARRAY IS {local_rows} {local_cols} plan_weight{number}_c{core}.bin 0 {local_rows * local_cols * 4}"]
        if strategy.axis == "output":
            lines += [dma("ARRAY OUT 0", "VECTOR IN 0", local_cols)]
            lines += postprocess(local_cols, layer["activation"], f"plan_bias{number}_c{core}.bin")
        compute[core] = lines
    result = [phase(number, "input", initial)] if index == 0 else []
    result.append(phase(number, "compute", compute))
    if strategy.axis == "input":
        result.append(phase(number, "reduction", {0: [dma("ARRAY OUT 0", "VECTOR IN 0", cols)]}))
        for core, (start, end) in enumerate(slices):
            if core == 0 or start == end:
                continue
            item = transfer(number, "reduction", core, 0, "ARRAY OUT 0", "VECTOR WEIGHT 0", cols)
            item["programs"][0] += [f"VECTOR ADD {cols}", dma("VECTOR OUT 0", "VECTOR IN 0", cols)]
            result.append(item)
        # Add the bias exactly once; nonlinear activation follows the reduction.
        result.append(phase(number, "postprocess", {0: postprocess(cols, layer["activation"], f"bias{number}.bin")}))
    return result


def gather_phases(number, length, strategy):
    if strategy.axis != "output" or strategy.cores == 1:
        return [phase(number, "gather", {0: [dma("VECTOR OUT 0", "DMA K_BUFFER 0", length)]})]
    result = []
    for core, (start, end) in enumerate(ranges(length, strategy.cores)):
        if start == end:
            continue
        if core == 0:
            result.append(phase(number, "gather", {0: [dma("VECTOR OUT 0", "DMA K_BUFFER 0", end - start)]}))
        else:
            result.append(transfer(number, "gather", core, 0, "VECTOR OUT 0", "DMA K_BUFFER 0", end - start, target_offset=start))
    return result


def boundary_phases(index, length, previous, following, next_cols, transport="unicast"):
    number = index + 1
    # Identical slices: each previous output is already the next local input.
    if previous.axis == "output" and following.axis == "input" and previous.cores == following.cores:
        programs = {core: [dma("VECTOR OUT 0", "ARRAY IN 0", end - start)]
                    for core, (start, end) in enumerate(ranges(length, previous.cores)) if end > start}
        return [phase(number, "reshard", programs)]
    sharded = previous.axis == "output" and previous.cores > 1
    result = gather_phases(number, length, previous) if sharded else []
    for item in result:
        item["kind"] = "reshard"
    source = "DMA K_BUFFER 0" if sharded else "VECTOR OUT 0"
    slices = ranges(length, following.cores) if following.axis == "input" else [(0, length)] * following.cores
    # Only output-sharded consumers need the same complete activation at every
    # core.  Emit one multicast packet for that fan-out; input sharding needs
    # distinct slices and deliberately remains unicast.
    if transport == "broadcast" and following.axis == "output" and following.cores > 1:
        destinations = [core for core, (start, end) in enumerate(slices)
                        if end > start and core < next_cols and core != 0]
        programs = {0: [dma(source, "ARRAY IN 0", length)]}
        if destinations:
            programs[0] = [dma(source, "ARRAY IN 0", length),
                           dma(source, "NOC WRITE 0", length),
                           f"NOC 0 {','.join(str(core) for core in destinations)} NOC WRITE 0 ARRAY IN 0 0 {length}"]
            programs.update({core: [dma("NOC READ 0", "ARRAY IN 0", length)]
                             for core in destinations})
        return result + [phase(number, "broadcast", programs, 4 * length)]
    # Output partitions with zero neurons are idle and need no input copy.
    for core, (start, end) in enumerate(slices):
        if end == start:
            continue
        if following.axis == "output" and core >= next_cols:
            continue
        if core == 0:
            result.append(phase(number, "reshard", {0: [dma(source, "ARRAY IN 0", end - start)]}))
        else:
            result.append(transfer(number, "reshard", 0, core, source, "ARRAY IN 0", end - start, source_offset=start))
    return result


def export_phases(model, strategy):
    number = len(model["layers"])
    length = len(model["layers"][-1]["bias"])
    return gather_phases(number, length, strategy) + [phase(number, "export", {0: [
        dma("DMA K_BUFFER 0", "DRAM WRITE 0", length),
        f"DRAM 0 output_4core.bin 0 {length * 4}"]})]


def estimate(cost, phases):
    return sum(cost.phase(item) for item in phases)


def model_signature(model):
    encoded = json.dumps(model, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def local_cost(model, index, strategy, cost, measured=None):
    if measured is not None:
        return measured["layers"][index]["candidates"][strategy.name]["local_cycles"]
    return len(input_samples(model)) * estimate(cost, layer_phases(model, index, strategy))


def reshard_cost(model, index, previous, following, cost, measured=None):
    if measured is not None:
        return measured["boundaries"][index]["transitions"][f"{previous.name}->{following.name}"]["cycles"]
    return len(input_samples(model)) * estimate(cost, boundary_phases(index, shape(model, index + 1)[0], previous,
                                         following, shape(model, index + 1)[1]))


def final_cost(model, strategy, cost, measured=None):
    if measured is not None:
        return measured["layers"][-1]["candidates"][strategy.name]["terminal_cycles"]
    return len(input_samples(model)) * estimate(cost, export_phases(model, strategy))


def path_cost(model, strategies, cost, measured=None):
    total = sum(local_cost(model, index, strategy, cost, measured)
                for index, strategy in enumerate(strategies))
    total += sum(reshard_cost(model, index, strategies[index], strategies[index + 1], cost, measured)
                 for index in range(len(strategies) - 1))
    return total + final_cost(model, strategies[-1], cost, measured) + (measured.get("startup_cycles", 0) if measured is not None else 0)


def validate_profile(model, cost, measured):
    if (measured.get("version") != 1 or measured.get("units") != "cycles" or
            measured.get("clock_period_ps") != 1000 or
            measured.get("model_signature") != model_signature(model) or
            measured.get("cost_model") != asdict(cost)):
        raise ValueError("Profile costs do not match this model/hardware configuration")
    # Require a complete table; never silently mix missing measurements with estimates.
    for index in range(len(model["layers"])):
        candidates = [item for item in CANDIDATES if feasible(model, index, item, cost)]
        for strategy in candidates:
            values = [local_cost(model, index, strategy, cost, measured)]
            if index == len(model["layers"]) - 1:
                values.append(final_cost(model, strategy, cost, measured))
            else:
                values += [reshard_cost(model, index, strategy, following, cost, measured)
                           for following in CANDIDATES if feasible(model, index + 1, following, cost)]
            if any(type(value) not in (int, float) or not 0 <= value < float("inf") for value in values):
                raise ValueError("Profile costs must be finite, nonnegative cycles")


def select_strategies(model, cost, requested=None, measured=None):
    """Shortest path through per-layer strategies, including boundary costs."""
    if requested is not None and len(requested) != len(model["layers"]):
        raise ValueError("Provide exactly one strategy for each MLP layer")
    previous = {}
    audit = []
    for index in range(len(model["layers"])):
        candidates = [requested[index]] if requested is not None else CANDIDATES
        current = {}
        entries = []
        for candidate in candidates:
            if not feasible(model, index, candidate, cost):
                entries.append({"strategy": candidate.name, "feasible": False})
                continue
            local = local_cost(model, index, candidate, cost, measured)
            if index == 0:
                total, path, edge = local, [candidate], 0
            else:
                options = []
                for prev, (prefix, path) in previous.items():
                    edge = reshard_cost(model, index - 1, prev, candidate, cost, measured)
                    options.append((prefix + edge + local, path + [candidate], edge))
                total, path, edge = min(options, key=lambda item: item[0])
            current[candidate] = (total, path)
            entries.append({"strategy": candidate.name, "feasible": True,
                            "local_estimated_cycles": local, "local_cycles": local, "best_prefix_cycles": total,
                            "best_incoming_reshard_cycles": edge,
                            "cost_source": "systemc_profile" if measured is not None else "analytical"})
        if not current:
            raise ValueError(f"Layer {index + 1}: no feasible strategy under the configured capacities")
        previous = current
        audit.append({"layer": index + 1, "candidates": entries})
    best = min(((prefix + final_cost(model, last, cost, measured), path)
                for last, (prefix, path) in previous.items()), key=lambda item: item[0])
    return best[1], audit


def save_floats(path, values):
    path.write_bytes(struct.pack(f"<{len(values)}f", *values))


def lower_plan(folder, model, strategies, cost, audit, measured=None, transport="unicast"):
    if transport not in ("unicast", "broadcast"):
        raise ValueError("transport must be unicast or broadcast")
    phases = []
    layers = []
    samples = input_samples(model)
    batch = len(samples)
    for index, strategy in enumerate(strategies):
        rows, cols = shape(model, index)
        number = index + 1
        layer = model["layers"][index]
        if index:
            phases += boundary_phases(index - 1, rows, strategies[index - 1], strategy, cols, transport)
        phases += layer_phases(model, index, strategy)
        shards = []
        for core, (start, end) in enumerate(ranges(rows if strategy.axis == "input" else cols, strategy.cores)):
            if start == end:
                continue
            if strategy.axis == "input":
                weights = [value for row in layer["weight"][start:end] for value in row]
                input_range, output_range = [start, end], [0, cols]
            else:
                weights = [value for row in layer["weight"] for value in row[start:end]]
                input_range, output_range = [0, rows], [start, end]
                save_floats(folder / f"plan_bias{number}_c{core}.bin", layer["bias"][start:end])
            save_floats(folder / f"plan_weight{number}_c{core}.bin", weights)
            if index == 0:
                save_floats(folder / f"plan_input_c{core}.bin",
                            [v for sample in samples for v in sample[input_range[0]:input_range[1]]])
            shards.append({"core": core, "input_range": input_range, "output_range": output_range,
                           "weight_bytes": len(weights) * 4,
                           "weight_tile_rows": cost.weight_bank_bytes // (4 * (output_range[1] - output_range[0])),
                           "weight_tiles": (input_range[1] - input_range[0] - 1) //
                               (cost.weight_bank_bytes // (4 * (output_range[1] - output_range[0]))) + 1,
                           "partial_sum": strategy.axis == "input"})
        layers.append({"layer": number, "input_dim": rows, "output_dim": cols,
                       "strategy": strategy.axis if strategy.cores > 1 else "single",
                       "cores": strategy.cores, "name": strategy.name, "shards": shards,
                       "output_layout": "sharded" if strategy.axis == "output" and strategy.cores > 1 else "root"})
    phases += export_phases(model, strategies[-1])
    single_phases = phases
    phases = []
    for sample in range(batch):
        for item in single_phases:
            programs = {}
            for core, lines in item["programs"].items():
                program = []
                for line in lines:
                    words = line.split()
                    if words[0] == "DRAM" and item["kind"] in ("input", "export"):
                        words[3] = str(sample * int(words[4]))
                    program.append(" ".join(words))
                programs[core] = program
            phases.append(dict(item, layer=item["layer"] + sample * len(layers),
                               sample=sample, programs=programs))
    manifest = [f"MLP_PLAN {3 if batch > 1 else 2} 4 {len(layers) * batch}",
                f"MEMORY {cost.weight_bank_bytes} {cost.input_scratch_bytes} {cost.output_scratch_bytes}"]
    if batch > 1:
        manifest.append(f"BATCH {batch} {len(layers)}")
    for sample in range(batch):
        for layer in layers:
            manifest.append(f"LAYER {sample * len(layers) + layer['layer']} {layer['input_dim']} {layer['output_dim']} {layer['name']}")
    lowered = []
    for index, item in enumerate(phases):
        files = {}
        for core, program in item["programs"].items():
            filename = f"plan_p{index:04d}_c{core}.txt"
            (folder / filename).write_text("\n".join(program) + "\n", encoding="ascii")
            files[str(core)] = filename
        estimated = cost.phase(item)
        # Generous failure bound, independent of an estimate's ranking accuracy.
        timeout = max(10000, estimated * 16 + 1000)
        manifest.append(f"PHASE {item['layer']} {item['kind']} {timeout} {len(files)} " +
                        " ".join(f"{core} {filename}" for core, filename in files.items()))
        lowered.append({key: value for key, value in item.items() if key != "programs"} |
                       {"instructions": files, "estimated_cycles": estimated})
    (folder / "plan_idle.txt").write_text("# All physical cores start idle; the manifest drives execution.\n", encoding="ascii")
    plan = {"version": 1, "physical_cores": 4, "dtype": "float32", "batch_size": batch,
            "batch_execution": "serial_samples",
            "optimizer": "dynamic_programming" if audit else "manual",
            "cost_model": asdict(cost),
            "memory_profile": "bounded-array-v2",
            "dram_profile": "shared-bandwidth-v1",
            "memory_limits": {"weight_bank_bytes_per_core": cost.weight_bank_bytes,
                              "input_scratch_bytes_per_core": cost.input_scratch_bytes,
                              "output_scratch_bytes_per_core": cost.output_scratch_bytes},
            "cost_model_note": "Bounded Array buffers; row-tiled weights. All cores share a 25.6 GB/s read/write bus with 50-cycle base latency. Analytical phases include a shared-bus lower bound; queue overlap and dispatch remain approximate. SystemC profiles measure actual contention in this model, not calibrated silicon.",
            "estimated_cycles": sum(item["estimated_cycles"] for item in lowered),
            "selection_cost_source": "systemc_profile" if measured is not None else "analytical",
            "selection_cost_cycles": path_cost(model, strategies, cost, measured),
            "noc_payload_bytes": sum(item["noc_bytes"] for item in lowered),
            "layers": layers, "phases": lowered, "search": audit,
            "runtime_manifest": "execution_plan.txt", "distribution_transport": transport}
    if measured is not None:
        plan["profile_costs"] = "profiled_costs.json"
        plan["profile_measurement_batch_size"] = measured.get("measurement_batch_size", batch)
    (folder / "partition_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="ascii")
    # Publish the executable schedule last, so incomplete compilation cannot run.
    (folder / "execution_plan.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")
    return plan
