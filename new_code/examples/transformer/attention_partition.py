"""Compare partition schedules for one FP32 prefill block, through Attention."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from qkv_experiment import compile_plan as compile_qkv, read_tensor, write_tensor


STRATEGIES = ("qkv-only", "heads", "queries", "heads-direct")
QKV_SCHEDULES = ("token-major", "reuse4")
QKV_REUSE_BATCH = 4


def query_owners(tokens, count):
    # Longer causal queries consume more K/V rows. Assign them first, using
    # visible length as the cost proxy and core ID as a deterministic tie-break.
    loads = [0] * count
    owners = [0] * tokens
    for token in reversed(range(tokens)):
        core = min(range(count), key=loads.__getitem__)
        owners[token] = core
        loads[core] += token + 1
    return owners


def prepare_head(prefix, width, dim, head, tokens, direct=False):
    program = []
    for token in range(tokens):
        offset = token * dim
        for part, kind in enumerate("qkv"):
            tensor = f"state_{prefix}{kind}h{head}.bin"
            raw = f"raw_{prefix}{kind}h{head}.bin" if direct else tensor
            if not direct:
                source_offset = token * 3 * width + part * width + head * dim
                program += read_tensor(f"state_{prefix}qkv.bin", source_offset, dim, "DMA K_BUFFER")
                program += write_tensor(tensor, offset, dim, "DMA K_BUFFER")
            if kind != "v":
                program += read_tensor(raw, offset, dim, "VECTOR IN")
                program += read_tensor(f"rope{token}.bin", 0, dim, "VECTOR WEIGHT")
                program += [f"VECTOR ROPE {dim}"]
                program += write_tensor(tensor, offset, dim, "VECTOR OUT")
    return program


def attend(prefix, width, dim, head, token, direct=False):
    visible = token + 1
    key = f"state_{prefix}kh{head}.bin"
    value = f"state_{prefix}vh{head}.bin"
    query = f"state_{prefix}qh{head}.bin"
    base = f"state_{prefix}h{head}t{token}_"
    score, prob, context = (base + kind + ".bin" for kind in ("score", "prob", "context"))
    concat = f"state_{prefix}concat.bin"
    out_offset = token * width + head * dim
    program = read_tensor(query, token * dim, dim, "ARRAY IN")
    program += [f"ARRAY QK {dim} {visible} {key} 0 {visible * dim * 4}"]
    program += write_tensor(score, 0, visible, "ARRAY OUT")
    program += read_tensor(score, 0, visible, "VECTOR IN")
    program += [f"VECTOR SOFTMAX {visible}"]
    program += write_tensor(prob, 0, visible, "VECTOR OUT")
    program += read_tensor(prob, 0, visible, "ARRAY IN")
    program += [f"ARRAY SV {visible} {dim} {value} 0 {visible * dim * 4}"]
    if direct:
        program += write_tensor(concat, out_offset, dim, "ARRAY OUT")
    else:
        program += write_tensor(context, 0, dim, "ARRAY OUT")
        program += read_tensor(context, 0, dim, "DMA K_BUFFER")
        program += write_tensor(concat, out_offset, dim, "DMA K_BUFFER")
    return program


def direct_qkv(prefix, width, dim, heads, tokens, core, count):
    span = width // count
    program = []
    for token in range(tokens):
        program += read_tensor(f"state_{prefix}norm1.bin", token * width, width, "ARRAY IN")
        program += [f"ARRAY IS {width} {3 * span} qkv_weight{core}.bin 0 {width * 3 * span * 4}"]
        program += direct_qkv_writes(prefix, dim, heads, token, core, count)
    return program


def direct_qkv_writes(prefix, dim, heads, token, core, count, scratch_offset=0):
    per_core = heads // count
    span = per_core * dim
    for local in range(per_core):
        head = core * per_core + local
        for part, kind in enumerate("qkv"):
            stem = "state_" if kind == "v" else "raw_"
            yield from write_tensor(f"{stem}{prefix}{kind}h{head}.bin", token * dim, dim, "ARRAY OUT",
                                    scratch_offset + part * span + local * dim)


def reuse_scratch_bytes(width, tokens, qkv_count):
    return min(tokens, QKV_REUSE_BATCH) * (3 * width // qkv_count) * 4


def reuse_qkv(prefix, width, heads, tokens, core, count, direct):
    span = width // count
    columns = 3 * span
    tile_rows = 16384 // (columns * 4)
    for start in range(0, tokens, QKV_REUSE_BATCH):
        batch = min(tokens - start, QKV_REUSE_BATCH)
        for first in range(0, width, tile_rows):
            rows = min(width - first, tile_rows)
            yield f"ARRAY LOAD {rows} {columns} qkv_weight{core}.bin {first * columns * 4} {rows * columns * 4}"
            for slot in range(batch):
                yield from read_tensor(f"state_{prefix}norm1.bin", (start + slot) * width + first, rows, "ARRAY IN")
                begin = int(first == 0 and slot == 0)
                end = int(first + rows == width and slot == batch - 1)
                yield f"ARRAY ACCUM {rows} {columns} {slot} {batch} {begin} {end}"
        for slot in range(batch):
            token, scratch = start + slot, slot * columns
            if direct:
                yield from direct_qkv_writes(prefix, width // heads, heads, token, core, count, scratch)
            elif count == 1:
                yield from write_tensor(f"state_{prefix}qkv.bin", token * columns, columns, "ARRAY OUT", scratch)
            else:
                for part in range(3):
                    offset = token * 3 * width + part * width + core * span
                    yield from write_tensor(f"state_{prefix}qkv.bin", offset, span, "ARRAY OUT", scratch + part * span)


def write_program(folder, name, lines):
    program = "\n".join(lines)
    (folder / f"{name}.txt").write_text((program or "# idle") + "\n")


def qkv_core_count(width, heads, tokens, count, strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown Attention strategy: {strategy}")
    if (count not in (1, 2, 4) or min(width, heads, tokens) < 1
            or width % heads or (width // heads) % 2):
        raise ValueError("Require positive FP32 shapes, even head dimension and 1/2/4 cores")
    if strategy != "queries" and heads % count:
        raise ValueError("Head partitioning requires the number of heads to divide across the requested cores")
    return max(n for n in (1, 2, 4) if n <= count and heads % n == 0)


def attention_programs(width, heads, tokens, block, count, strategy):
    qkv_count = qkv_core_count(width, heads, tokens, count, strategy)
    prefix = f"l{block}_"
    dim = width // heads
    direct = strategy == "heads-direct"
    rope = [[] for _ in range(count)]
    attention = [[] for _ in range(count)]
    layout = [[] for _ in range(count)]
    queries = query_owners(tokens, count) if strategy == "queries" else None
    for head in range(heads):
        head_core = head // (heads // qkv_count)
        prep = prepare_head(prefix, width, dim, head, tokens, direct)
        if strategy == "qkv-only":
            # Preserve the old ordering: prepare one head, then consume it.
            attention[0] += prep
        else:
            rope[head_core] += prep
        for token in range(tokens):
            owner = 0 if strategy == "qkv-only" else queries[token] if queries is not None else head_core
            attention[owner] += attend(prefix, width, dim, head, token, direct)
            layout[owner].append({
                "token": token, "head": head, "offset_bytes": (token * width + head * dim) * 4,
            })
    return rope, attention, layout


def compile_plan(model, output, block, count, strategy, qkv_schedule="token-major"):
    config = json.loads((model / "model.json").read_text())
    width, heads, tokens = config["width"], config["heads"], len(config["tokens"])
    qkv_count = qkv_core_count(width, heads, tokens, count, strategy)
    if qkv_schedule not in QKV_SCHEDULES:
        raise ValueError(f"Unknown QKV schedule: {qkv_schedule}")
    if qkv_schedule == "reuse4" and reuse_scratch_bytes(width, tokens, qkv_count) > 4096:
        raise ValueError("Four-token QKV partial sums exceed 4 KiB output scratch per core")
    dim = width // heads
    prefix = f"l{block}_"
    # Recognize the exact baseline sequence up to W_O. In particular, do not
    # replace a suffix from another compiler with different tensor offsets.
    baseline = []
    for head in range(heads):
        baseline += prepare_head(prefix, width, dim, head, tokens)
        for token in range(tokens):
            baseline += attend(prefix, width, dim, head, token)
    lines = (model / "baseline.txt").read_text().splitlines()
    marker = f"DRAM 0 state_{prefix}qkv.bin {(tokens - 1) * 3 * width * 4} {3 * width * 4}"
    if lines.count(marker) != 1:
        raise ValueError("Cannot identify the end of the block's QKV")
    begin = lines.index(marker) + 1
    end = begin + len(baseline)
    if lines[begin:end] != baseline:
        raise ValueError("Unsupported RoPE/Attention instructions or layout")

    compile_qkv(model, output, block, qkv_count, "direct")
    rope, attention, layout = attention_programs(width, heads, tokens, block, count, strategy)
    for core in range(count):
        if qkv_schedule == "reuse4" and core < qkv_count:
            write_program(output, f"qkv_core{core}",
                          reuse_qkv(prefix, width, heads, tokens, core, qkv_count, strategy == "heads-direct"))
        elif strategy == "heads-direct":
            write_program(output, f"qkv_core{core}", direct_qkv(prefix, width, dim, heads, tokens, core, count))
        write_program(output, f"rope_core{core}", rope[core])
        write_program(output, f"attention_core{core}", attention[core])
    write_program(output, "suffix", lines[end:])
    schedule = " reuse4" if qkv_schedule == "reuse4" else ""
    (output / "attention_plan.txt").write_text(f"{strategy} {heads} {count}{schedule}\n")
    (output / "context_layout.json").write_text(json.dumps({
        "tensor": f"state_{prefix}concat.bin", "dtype": "little-endian float32", "shape": [tokens, heads, dim],
        "slice_length_bytes": dim * 4, "ready_after": "attention",
        "slices_by_producer_core": layout,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="Built run_qkv executable")
    parser.add_argument("--model", type=Path, required=True, help="Generated FP32 prefill model")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for plans and reports")
    parser.add_argument("--block", type=int, help="Zero-based block, default: last block")
    parser.add_argument("--cores", type=int, choices=(1, 2, 4), nargs="+", default=(1, 2, 4))
    parser.add_argument("--strategies", choices=STRATEGIES, nargs="+", default=STRATEGIES)
    parser.add_argument("--qkv-schedules", choices=QKV_SCHEDULES, nargs="+", default=("token-major",))
    args = parser.parse_args()
    runner, model, output = (p.resolve() for p in (args.runner, args.model, args.output))
    if not runner.is_file():
        parser.error(f"Runner not found: {runner}")
    config = json.loads((model / "model.json").read_text())
    block = args.block if args.block is not None else config["layers"] - 1
    if not 0 <= block < config["layers"]:
        parser.error("Block index outside model")
    if config.get("mixed_bf16") or (model / "generation.txt").exists():
        parser.error("Attention partitioning supports FP32 prefill")
    runnable, skipped = [], []
    width, heads, tokens = config["width"], config["heads"], len(config["tokens"])
    for count in dict.fromkeys(args.cores):
        for strategy in dict.fromkeys(args.strategies):
            for schedule in dict.fromkeys(args.qkv_schedules):
                try:
                    qkv_count = qkv_core_count(width, heads, tokens, count, strategy)
                    if schedule == "reuse4" and reuse_scratch_bytes(width, tokens, qkv_count) > 4096:
                        raise ValueError("Four-token QKV partial sums exceed 4 KiB output scratch per core")
                except ValueError as error:
                    skipped.append(dict(strategy=strategy, cores=count, qkv_schedule=schedule, reason=str(error)))
                    continue
                runnable.append((count, strategy, schedule))
    if not runnable:
        parser.error("No requested strategy can run with the selected head and core counts")
    output.mkdir(parents=True)
    reports = []
    for count, strategy, schedule in runnable:
        suffix = "_reuse4" if schedule == "reuse4" else ""
        plan = output / f"{strategy}_{count}core{suffix}"
        compile_plan(model, plan, block, count, strategy, schedule)
        log = plan / "run.log"
        with log.open("w") as stream:
            result = subprocess.run([str(runner), "."], cwd=plan, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{strategy}, {count} core failed; see {log}")
        report = json.loads((plan / "qkv_comparison.json").read_text())
        if (not report["pass"] or report.get("attention_partition") != strategy or
                report.get("qkv_schedule", "token-major") != schedule):
            raise RuntimeError(f"Attention verification or runner version mismatch: {plan}")
        reports.append(report)
        qkv = next(phase for phase in report["phases"] if phase["name"] == "qkv")
        print(f"{strategy:12} {count} core {schedule:11} PASS: QKV {qkv['ns']:.0f} ns / "
              f"{qkv['dram_bytes']:,} B, A {report['a_ns']:.0f} ns, "
              f"full {report['modeled_ns']:.0f} ns", flush=True)
    for item in skipped:
        print(f"{item['strategy']:12} {item['cores']} core {item['qkv_schedule']} skipped: {item['reason']}")
    summary = {"model": config, "runs": reports, "skipped": skipped}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
