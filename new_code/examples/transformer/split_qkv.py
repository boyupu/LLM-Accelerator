"""Lesson 1: split FP32 QKV columns by head and verify the reconstructed output.

This is an offline compiler check, not a multicore SystemC execution.
Output must be a new directory so previous experiments are preserved.
"""
import argparse
import json
import math
from pathlib import Path
import struct

from generate_full import f32, save


def load(path):
    raw = path.read_bytes()
    if not raw or len(raw) % 4:
        raise ValueError(f"Invalid FP32 tensor: {path}")
    values = list(struct.unpack('<' + 'f' * (len(raw) // 4), raw))
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Nonfinite tensor: {path}")
    return values


def head_columns(width, heads, cores):
    if cores not in (1, 2, 4) or heads < cores or heads % cores or width % heads:
        raise ValueError('Require 1/2/4 cores, equal whole-head shards, and width divisible by heads')
    per_core = width // cores
    return [[part * width + c for part in range(3)
             for c in range(core * per_core, (core + 1) * per_core)]
            for core in range(cores)]


def project(x, weights, rows, cols):
    result = []
    for start in range(0, len(x), rows):
        out = [0.0] * cols
        for r in range(rows):
            for c in range(cols):
                out[c] = f32(out[c] + f32(x[start + r] * weights[r * cols + c]))
        result.extend(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--block', type=int, default=3)
    parser.add_argument('--heads', type=int, required=True, help='Actual head count of the source model')
    parser.add_argument('--cores', type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    prefix = f'l{args.block}_'
    ops = [line.split() for line in (args.model / 'graph.txt').read_text().splitlines()]
    ops = [op for op in ops if len(op) == 8 and op[:4] ==
           ['LINEAR', prefix + 'norm1', prefix + 'wqkv', prefix + 'qkv']]
    if not ops or (args.model / 'generation.txt').exists():
        raise ValueError('Requires an FP32 prefill model and an existing block')
    width, cols = map(int, ops[0][-2:])
    if cols != 3 * width:
        raise ValueError('Requires standard fused QKV with 3 * width output columns')
    shards = head_columns(width, args.heads, args.cores)
    # Verify the declared head count against the graph, not just user input.
    actual_heads = sum(1 for line in (args.model / 'outputs.txt').read_text().splitlines()
                       if line.split()[0].startswith(prefix + 'qh'))
    if actual_heads != args.heads:
        raise ValueError(f'Model has {actual_heads} heads, not {args.heads}')
    x = load(args.model / f'expected_{prefix}norm1.bin')
    weights = load(args.model / f'{prefix}wqkv.bin')
    expected = load(args.model / f'expected_{prefix}qkv.bin')
    if len(x) % width or len(weights) != width * cols or len(expected) != len(x) * 3:
        raise ValueError('Tensor shape mismatch')
    tokens = len(x) // width
    full = project(x, weights, width, cols)
    merged = [float('nan')] * len(expected)
    artifacts, entries = {}, []
    for core, columns in enumerate(shards):
        shard = [weights[r * cols + c] for r in range(width) for c in columns]
        output = project(x, shard, width, len(columns))
        for t in range(tokens):
            for local, global_col in enumerate(columns):
                merged[t * cols + global_col] = output[t * len(columns) + local]
        artifacts[f'core{core}_weight.bin'] = shard
        artifacts[f'core{core}_expected.bin'] = output
        entries.append(dict(core=core, columns=columns, weight_shape=[width, len(columns)],
                            weight_bytes=len(shard) * 4))
    if not all(map(math.isfinite, merged)):
        raise ValueError('Incomplete or nonfinite reconstructed output')
    split_error = max(abs(a - b) for a, b in zip(merged, full))
    reference_error = max(abs(a - b) for a, b in zip(merged, expected))
    passed = split_error == 0 and reference_error <= 1e-5
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in artifacts.items():
        save(args.output / name, values)
    save(args.output / 'input.bin', x)
    save(args.output / 'merged.bin', merged)
    report = dict(kind='offline_qkv_split_check', model=str(args.model.resolve()),
                  block=args.block, cores=args.cores, heads=args.heads, tokens=tokens,
                  width=width, shards=entries, split_max_abs_error=split_error,
                  reference_max_abs_error=reference_error, passed=passed,
                  systemc_executed=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit('QKV split FAIL')
    print('QKV split PASS (offline verification only)')


if __name__ == '__main__':
    main()
