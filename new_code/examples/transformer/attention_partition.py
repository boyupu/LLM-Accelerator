"""Compare partition schedules for one FP32 prefill block, through Attention."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from qkv_experiment import compile_plan as compile_qkv, read_tensor, write_tensor


STRATEGIES = ("qkv-only", "heads", "queries", "heads-direct")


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
    per_core = heads // count
    span = per_core * dim
    program = []
    for token in range(tokens):
        program += read_tensor(f"state_{prefix}norm1.bin", token * width, width, "ARRAY IN")
        program += [f"ARRAY IS {width} {3 * span} qkv_weight{core}.bin 0 {width * 3 * span * 4}"]
        for local in range(per_core):
            head = core * per_core + local
            for part, kind in enumerate("qkv"):
                stem = "state_" if kind == "v" else "raw_"
                program += write_tensor(f"{stem}{prefix}{kind}h{head}.bin", token * dim, dim,
                                        "ARRAY OUT", part * span + local * dim)
    return program


def write_program(folder, name, lines):
    (folder / f"{name}.txt").write_text("\n".join(lines or ["# idle"]) + "\n")


def compile_plan(model, output, block, count, strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown Attention strategy: {strategy}")
    config = json.loads((model / "model.json").read_text())
    width, heads, tokens = config["width"], config["heads"], len(config["tokens"])
    if (count not in (1, 2, 4) or min(width, heads, tokens) < 1
            or width % heads or (width // heads) % 2):
        raise ValueError("Require positive FP32 shapes, even head dimension and 1/2/4 cores")
    if strategy != "queries" and heads % count:
        raise ValueError("Head partitioning requires the number of heads to divide across the requested cores")
    qkv_count = max(n for n in (1, 2, 4) if n <= count and heads % n == 0)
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
    direct = strategy == "heads-direct"
    rope_programs = [[] for _ in range(count)]
    attention_programs = [[] for _ in range(count)]
    layout = [[] for _ in range(count)]
    queries = query_owners(tokens, count)
    if strategy == "qkv-only":
        # Preserve the old ordering: prepare one head, then consume it.
        attention_programs[0] = baseline
    for head in range(heads):
        head_core = head // (heads // qkv_count)
        if strategy != "qkv-only":
            rope_programs[head_core] += prepare_head(prefix, width, dim, head, tokens, direct)
        for token in range(tokens):
            owner = 0 if strategy == "qkv-only" else queries[token] if strategy == "queries" else head_core
            if strategy != "qkv-only":
                attention_programs[owner] += attend(prefix, width, dim, head, token, direct)
            layout[owner].append({
                "token": token, "head": head, "offset_bytes": (token * width + head * dim) * 4,
            })
    for core in range(count):
        if direct:
            write_program(output, f"qkv_core{core}", direct_qkv(prefix, width, dim, heads, tokens, core, count))
        write_program(output, f"rope_core{core}", rope_programs[core])
        write_program(output, f"attention_core{core}", attention_programs[core])
    write_program(output, "suffix", lines[end:])
    (output / "attention_plan.txt").write_text(f"{strategy} {heads} {count}\n")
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
    requested = [(count, strategy) for count in dict.fromkeys(args.cores)
                 for strategy in dict.fromkeys(args.strategies)]
    runnable = [(count, strategy) for count, strategy in requested
                if strategy == "queries" or config["heads"] % count == 0]
    if not runnable:
        parser.error("No requested strategy can run with the selected head and core counts")
    skipped = [
        {"strategy": strategy, "cores": count, "reason": "Cannot assign equal whole-head shards"}
        for count, strategy in requested if (count, strategy) not in runnable
    ]
    output.mkdir(parents=True)
    reports = []
    for count, strategy in runnable:
        plan = output / f"{strategy}_{count}core"
        compile_plan(model, plan, block, count, strategy)
        log = plan / "run.log"
        with log.open("w") as stream:
            result = subprocess.run([str(runner), "."], cwd=plan, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{strategy}, {count} core failed; see {log}")
        report = json.loads((plan / "qkv_comparison.json").read_text())
        if not report["pass"] or report.get("attention_partition") != strategy:
            raise RuntimeError(f"Attention verification or runner version mismatch: {plan}")
        reports.append(report)
        print(f"{strategy:12} {count} core PASS: A {report['a_ns']:.0f} ns, "
              f"full {report['modeled_ns']:.0f} ns", flush=True)
    for item in skipped:
        print(f"{item['strategy']:12} {item['cores']} core skipped: {item['reason']}")
    summary = {"model": config, "runs": reports, "skipped": skipped}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
