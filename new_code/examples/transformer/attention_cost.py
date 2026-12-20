"""Rank PR #15 FP32 prefill Attention schedules using hardware timing formulas."""
import argparse
from functools import cache
import json
from pathlib import Path
import re

from attention_partition import QKV_REUSE_BATCH, STRATEGIES, attention_programs, direct_qkv, qkv_core_count, reuse_scratch_bytes
from qkv_experiment import qkv_program

from linear_cost import ProjectionTiming, ceildiv


def hardware_constants(unit, *names):
    path = Path(__file__).resolve().parents[2] / 'Core' / unit
    source = path.read_text(encoding='utf-8')
    values = []
    for name in names:
        match = re.search(rf'\b{name}\s*=\s*(\d+)\s*[,;]', source)
        if match is None:
            raise ValueError(f'Missing hardware constant {name} in {path.name}')
        values.append(int(match.group(1)))
    return values


class AttentionCost(ProjectionTiming):
    def __init__(self):
        super().__init__()
        self.qk_scale, = hardware_constants('ArrayUnit/array_params.h', 'QK_SCALE_CYCLES_PER_TILE')
        (self.rope_step, self.rope_setup, self.softmax_step, self.softmax_setup,
         self.max_lanes, self.exp_lanes, self.scale_lanes, self.exp_depth, self.softmax_start,
         self.inverse) = hardware_constants(
            'VectorUnit/vector_params.h', 'ROPE_LATENCY', 'ROPE_OVERHEAD', 'SOFTMAX_LATENCY',
            'SOFTMAX_OVERHEAD', 'SOFTMAX_MAX_LANES', 'SOFTMAX_EXP_LANES', 'SOFTMAX_SCALE_LANES',
            'SOFTMAX_EXP_PIPELINE_CYCLES', 'SOFTMAX_SETUP_CYCLES', 'SOFTMAX_INVERSE_CYCLES')

    def vector_cycles(self, mode, length):
        chunks = ceildiv(length, self.hardware.vector_chunk)
        if mode == 'ROPE':
            return self.rope_setup + (chunks - 1) * self.rope_step
        if mode != 'SOFTMAX':
            raise ValueError(f'Unsupported Attention Vector mode: {mode}')
        max_stage = self.max_lanes.bit_length() - 1
        sum_stage = self.exp_lanes.bit_length() - 1
        pipeline = (self.softmax_start + ceildiv(length, self.max_lanes) + max_stage + 1
                    + ceildiv(length, self.exp_lanes) + self.exp_depth + sum_stage + 1
                    + self.inverse + ceildiv(length, self.scale_lanes))
        return max(pipeline, self.softmax_setup + chunks * self.softmax_step)

    def memory_events(self, program, tiled):
        """Yield (delay before a bus request, bytes), ending with a zero-byte tail."""
        cost = self.hardware
        pending = 0
        for line in program:
            words = line.split()
            pending += cost.instruction_overhead
            if words[0] == 'DRAM':
                yield pending + cost.dram_base, int(words[-1])
                pending = 0
            elif words[0] == 'DMA':
                pending += cost.dma_overhead + ceildiv(int(words[-2]), cost.dma_elements_per_cycle)
            elif words[0] == 'VECTOR':
                pending += self.vector_cycles(words[1], int(words[2]))
            elif words[0] == 'ARRAY':
                mode = words[1]
                rows, cols = map(int, words[2:4])
                tile_rows = cost.weight_bank_bytes // (4 * cols) if tiled and mode == 'IS' else rows
                lanes = ceildiv(cols, cost.mac_lanes)
                for first in range(0, rows, tile_rows):
                    span = min(rows - first, tile_rows)
                    elements = span * cols
                    yield pending + cost.dram_base, elements * 4
                    pending = span * lanes
                    if tiled:
                        pending += cost.weight_fill_overhead + ceildiv(elements, cost.weight_fill_elements_per_cycle)
                pending += cost.array_pipeline + (lanes * self.qk_scale if mode == 'QK' else 0)
            else:
                raise ValueError(f'Unsupported Attention instruction: {line}')
        yield pending, 0

    def phase(self, programs, tiled):
        return self.phase_events(self.memory_events(program, tiled) for program in programs)

    def rank(self, width, heads, tokens, tiled, counts=(1, 2, 4), strategies=STRATEGIES):
        qkv_core_count(width, heads, tokens, 1, 'qkv-only')
        counts, strategies = tuple(dict.fromkeys(counts)), tuple(dict.fromkeys(strategies))
        if set(counts) - {1, 2, 4} or set(strategies) - set(STRATEGIES):
            raise ValueError('Unknown Attention core count or strategy')
        cost = self.hardware
        if (max(3 * width, tokens) * 4 > min(cost.input_scratch_bytes, cost.output_scratch_bytes)
                or 4 * tokens * (width // heads) > cost.weight_bank_bytes
                or (not tiled and 4 * width * 3 * width > cost.weight_bank_bytes)):
            raise ValueError('QKV or Attention exceeds the current bank/scratch capacity')

        @cache
        def qkv_phase(cores, direct):
            programs = (direct_qkv('l0_', width, width // heads, heads, tokens, core, cores)
                        if direct else qkv_program(width, tokens, 0, core, cores) for core in range(cores))
            return self.phase(programs, tiled)

        results = []
        for count in counts:
            for strategy in strategies:
                if strategy != 'queries' and heads % count:
                    continue
                qkv_cores = qkv_core_count(width, heads, tokens, count, strategy)
                rope, attention, _ = attention_programs(width, heads, tokens, 0, count, strategy)
                phases = {'qkv': qkv_phase(qkv_cores, strategy == 'heads-direct'),
                          'gather': self.phase([], tiled),  # Direct QKV writes its final buffer.
                          'rope': self.phase(rope, tiled), 'attention': self.phase(attention, tiled)}
                totals = {key: sum(phase[key] for phase in phases.values()) for key in phases['qkv']}
                results.append(dict(strategy=strategy, requested_cores=count, qkv_cores=qkv_cores,
                                    attention_cores=1 if strategy == 'qkv-only' else count, phases=phases, **totals))
        if not results:
            raise ValueError('No legal strategy for these head and core counts')
        return sorted(results, key=lambda row: (row['cycles'], row['dram_bytes']))

    def compare_qkv_reuse(self, width, heads, tokens, tiled, counts=(1, 2, 4), strategies=STRATEGIES):
        baseline = self.rank(width, heads, tokens, tiled, counts, strategies)
        weight_bytes = 4 * width * (3 * width)
        groups = ceildiv(tokens, QKV_REUSE_BATCH)

        @cache
        def estimate_qkv(cores, direct):
            span = width // cores
            columns = 3 * span
            if direct:
                output_writes = (width // heads,) * (3 * (heads // cores))
            else:
                output_writes = (span,) * 3 if cores > 1 else (columns,)
            return self.phase_events(self.linear_events(width, tokens, columns, output_writes, QKV_REUSE_BATCH)
                                     for _ in range(cores))

        comparison = []
        for row in baseline:
            cores = row['qkv_cores']
            scratch = reuse_scratch_bytes(width, tokens, cores)
            original = row['phases']['qkv']
            entry = dict(strategy=row['strategy'], requested_cores=row['requested_cores'], qkv_cores=cores,
                         attention_cores=row['attention_cores'], partial_sum_bytes_per_core=scratch,
                         baseline=dict(qkv=original, a_cycles=row['cycles'], a_dram_bytes=row['dram_bytes'],
                                       qkv_weight_bytes=tokens * weight_bytes))
            if scratch > self.hardware.output_scratch_bytes:
                entry['skip_reason'] = (f'Partial sums require {scratch:,} B per core, '
                                        f'output scratch has {self.hardware.output_scratch_bytes:,} B')
            else:
                reuse = estimate_qkv(cores, row['strategy'] == 'heads-direct')
                # The compared schedules emit the same layout for RoPE/Attention.
                entry['reuse'] = dict(qkv=reuse, a_cycles=row['cycles'] - original['cycles'] + reuse['cycles'],
                                      a_dram_bytes=row['dram_bytes'] - original['dram_bytes'] + reuse['dram_bytes'],
                                      qkv_weight_bytes=groups * weight_bytes)
            comparison.append(entry)
        return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', type=Path, help='Read the shape from a generated FP32 prefill model')
    source.add_argument('--shape', type=int, nargs=3, metavar=('WIDTH', 'HEADS', 'TOKENS'))
    parser.add_argument('--tiled', action='store_true', help='Enable bounded projections for an explicit shape')
    parser.add_argument('--cores', type=int, choices=(1, 2, 4), nargs='+', default=(1, 2, 4))
    parser.add_argument('--strategies', choices=STRATEGIES, nargs='+', default=STRATEGIES)
    parser.add_argument('--compare-qkv-reuse', action='store_true',
                        help='Compare the current QKV schedule with groups of up to four tokens per weight tile')
    parser.add_argument('--json', action='store_true', help='Print phase-level estimates as JSON')
    args = parser.parse_args()
    if args.model:
        config = json.loads((args.model / 'model.json').read_text())
        tiled = (args.model / 'tiled_projections.txt').is_file()
        if (args.tiled or config.get('mixed_bf16') or (args.model / 'generation.txt').exists()
                or (args.model / 'lab03_reference.txt').exists() or bool(config.get('tiled_projections')) != tiled):
            parser.error('Require a generated FP32 prefill model with the original projection mode')
        width, heads, tokens = config['width'], config['heads'], len(config['tokens'])
    else:
        width, heads, tokens = args.shape
        tiled = args.tiled
    try:
        model = AttentionCost()
        if args.compare_qkv_reuse:
            comparison = model.compare_qkv_reuse(width, heads, tokens, tiled, args.cores, args.strategies)
        else:
            results = model.rank(width, heads, tokens, tiled, args.cores, args.strategies)
    except ValueError as error:
        parser.error(str(error))
    if args.compare_qkv_reuse:
        if args.json:
            print(json.dumps(dict(width=width, heads=heads, tokens=tokens, tiled=tiled,
                                  qkv_reuse_batch=QKV_REUSE_BATCH, comparison=comparison), indent=2))
            return
        print(f"{'Strategy':14} {'QKV':>3} {'Attn':>4} {'Mode':>8} {'QKV cycles':>11} "
              f"{'QKV DRAM B':>12} {'A cycles':>10} {'A DRAM B':>12}")
        for row in comparison:
            label = f"{row['strategy']:14} {row['qkv_cores']:3} {row['attention_cores']:4}"
            for mode in ('baseline', 'reuse'):
                if mode not in row:
                    print(f"{label} {'reuse':>8}  skipped: {row['skip_reason']}")
                    continue
                stats = row[mode]
                print(f"{label} {mode:>8} {stats['qkv']['cycles']:11,} {stats['qkv']['dram_bytes']:12,} "
                      f"{stats['a_cycles']:10,} {stats['a_dram_bytes']:12,}")
        return
    if args.json:
        print(json.dumps(dict(width=width, heads=heads, tokens=tokens, tiled=tiled, estimates=results), indent=2))
        return
    print(f"{'Strategy':14} {'QKV':>3} {'Attn':>4} {'A cycles':>10} {'DRAM bytes':>12} {'Requests':>8} {'Bus cycles':>10}")
    for row in results:
        print(f"{row['strategy']:14} {row['qkv_cores']:3} {row['attention_cores']:4} {row['cycles']:10,} "
              f"{row['dram_bytes']:12,} {row['dram_requests']:8,} {row['dram_bus_cycles']:10,}")


if __name__ == '__main__':
    main()
