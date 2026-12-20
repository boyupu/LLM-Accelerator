"""Estimate bounded FP32 Linear schedules on the four-core SystemC accelerator.

Compare token-major ARRAY IS with tile-major LOAD/ACCUM. Each core owns an
equal output shard and independently reads the input. Report only projection
costs, assuming pre-sharded weights and a barrier after each projection.
"""
import argparse
from heapq import heappop, heappush
import json
from pathlib import Path
import sys

from attention_partition import QKV_REUSE_BATCH, qkv_core_count

sys.path.append(str(Path(__file__).resolve().parents[1]))
try:
    from mlp_4core_noc.partition import CostModel
finally:
    sys.path.pop()


def ceildiv(value, divisor):
    return (value + divisor - 1) // divisor


class ProjectionTiming:
    def __init__(self):
        self.hardware = CostModel.load()

    def phase_events(self, streams):
        # One pending event per core. Base latency and work can overlap across
        # cores. A single shared bus serves data in ready-time order.
        streams = list(streams)
        queue = []
        for core, stream in enumerate(streams):
            delay, size = next(stream)
            heappush(queue, (delay, core, size))
        done = bus_free = dram_bytes = requests = bus_cycles = queued = 0
        while queue:
            ready, core, size = heappop(queue)
            if size == 0:
                done = max(done, ready)
                continue
            service = self.hardware.dram_transfer(size)
            start = max(ready, bus_free)
            bus_free = start + service
            queued += start - ready
            bus_cycles += service
            dram_bytes += size
            requests += 1
            delay, next_size = next(streams[core])
            heappush(queue, (bus_free + delay, core, next_size))
        return dict(cycles=done + self.hardware.phase_overhead, dram_bytes=dram_bytes,
                    dram_requests=requests, dram_bus_cycles=bus_cycles, dram_queue_request_cycles=queued)

    def linear_events(self, inputs, tokens, columns, output_writes, reuse):
        """Stream one core's bus requests. Delays include work since the prior transfer."""
        cost = self.hardware
        tile_rows = cost.weight_bank_bytes // (4 * columns)
        lanes = ceildiv(columns, cost.mac_lanes)
        issue = cost.instruction_overhead
        pending = 0
        for first in range(0, tokens, reuse):
            batch = min(tokens - first, reuse)
            if reuse == 1:
                # One input DMA and one ARRAY IS. Row tiling is internal to IS.
                yield pending + issue + cost.dram_base, 4 * inputs
                pending = 2 * issue + cost.dma_overhead + ceildiv(inputs, cost.dma_elements_per_cycle)
            for start in range(0, inputs, tile_rows):
                rows = min(inputs - start, tile_rows)
                elements = rows * columns
                if reuse > 1:
                    pending += issue  # explicit ARRAY LOAD
                yield pending + cost.dram_base, 4 * elements
                pending = cost.weight_fill_overhead + ceildiv(elements, cost.weight_fill_elements_per_cycle)
                if reuse == 1:
                    pending += rows * lanes
                    continue
                # Each ACCUM updates a separate scratch slot. A short tail group
                # still uses LOAD/ACCUM, even when it contains just one token.
                for _ in range(batch):
                    yield pending + issue + cost.dram_base, 4 * rows
                    pending = (2 * issue + cost.dma_overhead + ceildiv(rows, cost.dma_elements_per_cycle)
                               + rows * lanes + cost.array_pipeline)
            if reuse == 1:
                pending += cost.array_pipeline
            for _ in range(batch):
                for elements in output_writes:
                    dma = cost.dma_overhead + ceildiv(elements, cost.dma_elements_per_cycle)
                    yield pending + 2 * issue + dma + cost.dram_base, 4 * elements
                    pending = 0
        yield pending, 0


class LinearCost(ProjectionTiming):
    def estimate(self, inputs, outputs, tokens, cores=1, reuse=1, *, heads=None):
        """Estimate X[tokens, inputs] @ W[inputs, outputs]. heads selects QKV heads-direct."""
        if min(inputs, outputs, tokens) <= 0 or cores not in (1, 2, 4):
            raise ValueError('Require positive dimensions and 1, 2 or 4 cores')
        if not 1 <= reuse <= QKV_REUSE_BATCH:
            raise ValueError(f'Reuse must be between 1 and {QKV_REUSE_BATCH}')
        if outputs % cores:
            raise ValueError('Output channels must divide evenly across cores')
        columns = outputs // cores
        writes = (columns,)
        if heads is not None:
            if outputs != 3 * inputs:
                raise ValueError('QKV requires three times the input width')
            qkv_core_count(inputs, heads, tokens, cores, 'heads-direct')
            writes = (inputs // heads,) * (3 * (heads // cores))

        hw = self.hardware
        tile_rows = min(inputs, hw.weight_bank_bytes // (4 * columns))
        input_bytes = 4 * (inputs if reuse == 1 else tile_rows)
        output_bytes = 4 * columns * min(tokens, reuse)
        if tile_rows == 0:
            raise ValueError('One weight row exceeds weight bank capacity')
        if input_bytes > hw.input_scratch_bytes:
            raise ValueError(f'Input scratch requires {input_bytes} B per core')
        if output_bytes > hw.output_scratch_bytes:
            raise ValueError(f'Output scratch requires {output_bytes} B per core')

        stats = self.phase_events(self.linear_events(inputs, tokens, columns, writes, reuse)
                                  for _ in range(cores))
        groups = ceildiv(tokens, reuse)
        tiles = ceildiv(inputs, tile_rows)
        return dict(inputs=inputs, outputs=outputs, tokens=tokens, cores=cores, reuse=reuse,
                    groups=groups, tile_rows=tile_rows, tiles_per_group_per_core=tiles,
                    peak_bank_bytes_per_core=4 * tile_rows * columns,
                    input_scratch_bytes_per_core=input_bytes, output_scratch_bytes_per_core=output_bytes,
                    macs=tokens * inputs * outputs,
                    mac_cycles_per_core=tokens * inputs * ceildiv(columns, hw.mac_lanes),
                    weight_reads=groups * tiles * cores, weight_bytes=4 * inputs * outputs * groups,
                    input_bytes=4 * inputs * tokens * cores, output_bytes=4 * outputs * tokens, **stats)

    def rank(self, inputs, outputs, tokens, counts=(1, 2, 4), reuses=range(1, QKV_REUSE_BATCH + 1), *, heads=None):
        candidates, skipped = [], []
        reuses = tuple(dict.fromkeys(reuses))
        for cores in dict.fromkeys(counts):
            for reuse in reuses:
                try:
                    candidates.append(self.estimate(inputs, outputs, tokens, cores, reuse, heads=heads))
                except ValueError as error:
                    skipped.append(dict(cores=cores, reuse=reuse, reason=str(error)))
        candidates.sort(key=lambda row: (row['cycles'], row['dram_bytes'], row['cores'], row['reuse']))
        return dict(candidates=candidates, skipped=skipped)

    def rank_projections(self, layers, tokens, counts=(1, 2, 4), reuses=range(1, QKV_REUSE_BATCH + 1)):
        # Gate and Up share a shape. Repeated blocks reuse this same set of estimates.
        counts, reuses = tuple(counts), tuple(reuses)
        cache = {}
        results = {}
        for name, inputs, outputs, heads in layers:
            key = (inputs, outputs, heads)
            if key not in cache:
                cache[key] = self.rank(inputs, outputs, tokens, counts, reuses, heads=heads)
            results[name] = cache[key]
        return results


def projections(width, hidden, heads):
    """Name, input size, output size and optional QKV head count for one block."""
    return (('qkv', width, 3 * width, heads), ('wo', width, width, None),
            ('gate', width, hidden, None), ('up', width, hidden, None),
            ('down', hidden, width, None))


def summarize(results, blocks, *, reuse=None):
    """Add only independent Linear phases. Never report an incomplete block as a total."""
    best = []
    for result in results.values():
        selected = next((row for row in result['candidates'] if reuse is None or row['reuse'] == reuse), None)
        if selected is None:
            return None
        best.append(selected)
    return {key: blocks * sum(row[key] for row in best)
            for key in ('cycles', 'dram_bytes', 'dram_requests', 'dram_bus_cycles',
                        'weight_bytes', 'input_bytes', 'output_bytes', 'macs')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--linear', nargs=3, type=int, metavar=('INPUTS', 'OUTPUTS', 'TOKENS'))
    source.add_argument('--shape', nargs=4, type=int, metavar=('WIDTH', 'HIDDEN', 'HEADS', 'TOKENS'))
    source.add_argument('--model', type=Path, help='Read dimensions only from a generated FP32 prefill model')
    parser.add_argument('--blocks', type=int, help='Repeat --shape for this many identical blocks (default 1)')
    parser.add_argument('--cores', type=int, nargs='+', choices=(1, 2, 4), default=(1, 2, 4))
    parser.add_argument('--reuse', type=int, nargs='+', choices=range(1, QKV_REUSE_BATCH + 1),
                        default=range(1, QKV_REUSE_BATCH + 1), help='1 = token-major, 2–4 = LOAD/ACCUM')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    if args.blocks is not None and not args.shape:
        parser.error('--blocks applies only to --shape')
    if args.linear:
        inputs, outputs, tokens = args.linear
        if min(inputs, outputs, tokens) <= 0:
            parser.error('Require positive dimensions')
        layers = (('linear', inputs, outputs, None),)
        blocks = 1
    else:
        if args.model:
            config = json.loads((args.model / 'model.json').read_text(encoding='utf-8'))
            if (config.get('mixed_bf16') or config.get('generated_token_count')
                    or config.get('dtype', 'float32') != 'float32'):
                parser.error('Require an FP32 prefill model')
            width, hidden, heads = config['width'], config['hidden'], config['heads']
            tokens, blocks = len(config['tokens']), config['layers']
        else:
            width, hidden, heads, tokens = args.shape
            blocks = 1 if args.blocks is None else args.blocks
        if min(width, hidden, heads, tokens, blocks) <= 0 or width % heads or (width // heads) % 2:
            parser.error('Require positive dimensions and an even integral head dimension')
        layers = projections(width, hidden, heads)

    results = LinearCost().rank_projections(layers, tokens, args.cores, args.reuse)
    total = summarize(results, blocks)
    baseline = summarize(results, blocks, reuse=1)
    if args.json:
        print(json.dumps(dict(blocks=blocks, tokens=tokens, projections=results,
                              token_major_total=baseline, best_linear_total=total), indent=2))
        return

    print(f'FP32 Linear estimates per block, {tokens} tokens. * = lowest cycles per projection.')
    print(f"  {'Op':7} {'Cores':>5} {'Reuse':>5} {'Cycles':>12} {'DRAM B':>13} {'Weight B':>13} "
          f"{'Requests':>9} {'Out B/core':>10}")
    for name, result in results.items():
        for i, row in enumerate(result['candidates']):
            print(f"{'*' if i == 0 else ' '} {name:7} {row['cores']:5} {row['reuse']:5} {row['cycles']:12,} "
                  f"{row['dram_bytes']:13,} {row['weight_bytes']:13,} {row['dram_requests']:9,} "
                  f"{row['output_scratch_bytes_per_core']:10,}")
        for row in result['skipped']:
            print(f"  {name:7} {row['cores']:5} {row['reuse']:5} skipped: {row['reason']}")
    if baseline and len(args.reuse) > 1:
        print(f"Best token-major ({blocks} block(s)): {baseline['cycles']:,} cycles, "
              f"{baseline['dram_bytes']:,} DRAM B, {baseline['weight_bytes']:,} weight B")
    if total is None:
        print('No complete Linear total: at least one projection has no feasible candidate.')
    else:
        print(f"Best Linear subtotal ({blocks} block(s)): {total['cycles']:,} cycles, "
              f"{total['dram_bytes']:,} DRAM B, {total['weight_bytes']:,} weight B")


if __name__ == '__main__':
    main()
