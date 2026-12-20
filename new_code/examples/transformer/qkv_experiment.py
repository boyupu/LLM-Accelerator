"""Build and execute a reproducible 1/2/4-core QKV SystemC comparison."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from generate_full import save
from split_qkv import head_columns, load


def read_tensor(name, offset, length, dst):
    return [f'DRAM 1 {name} {offset * 4} {length * 4}',
            f'DMA DRAM READ 0 {dst} 0 {length} 0']


def write_tensor(name, offset, length, src, source_offset=0):
    return [f'DMA {src} 0 DRAM WRITE 0 {length} {source_offset}',
            f'DRAM 0 {name} {offset * 4} {length * 4}']


def qkv_program(width, tokens, block, core, count, transfer='direct'):
    source = f'state_l{block}_norm1.bin'
    destination = f'state_l{block}_qkv.bin'
    span = width // count
    for token in range(tokens):
        yield from read_tensor(source, token * width, width, 'ARRAY IN')
        # Same policy for all configurations: one weight fetch per token.
        yield f'ARRAY IS {width} {3 * span} qkv_weight{core}.bin 0 {width * 3 * span * 4}'
        if count > 1 and transfer == 'direct':
            # Write disjoint Q/K/V positions using the local Array source offsets.
            for part in range(3):
                offset = token * 3 * width + part * width + core * span
                yield from write_tensor(destination, offset, span, 'ARRAY OUT', source_offset=part * span)
        else:
            target = destination if count == 1 else f'qkv_core{core}.bin'
            yield from write_tensor(target, token * 3 * span, 3 * span, 'ARRAY OUT')


def compile_plan(model, output, block, count, transfer='direct'):
    if transfer not in ('direct', 'legacy'):
        raise ValueError('QKV transfer must be direct or legacy')
    config = json.loads((model / 'model.json').read_text())
    if config.get('mixed_bf16') or (model / 'generation.txt').exists():
        raise ValueError('Only FP32 prefill is supported')
    width, heads, tokens = config['width'], config['heads'], len(config['tokens'])
    if not 0 <= block < config['layers']:
        raise ValueError('Block index outside model')
    columns = head_columns(width, heads, count)
    tiled = config.get('tiled_projections', False)
    if (not tiled and width * 3 * width * 4 > 16384) or width * 3 > 1024:
        raise ValueError('This lesson requires the full QKV matrix to fit the 16 KiB bank and 4 KiB scratch')
    prefix = f'l{block}_'
    source, destination = f'state_{prefix}norm1.bin', f'state_{prefix}qkv.bin'
    lines = (model / 'baseline.txt').read_text().splitlines()
    for line in lines:
        fields = line.split()
        if fields and fields[0] == 'ARRAY':
            if fields[1] not in ('IS', 'OS', 'QK', 'SV'):
                raise ValueError('Unsupported Array instruction')
            rows, cols = map(int, fields[2:4])
            bounded_projection = tiled and fields[1] in ('IS', 'OS')
            if rows <= 0 or cols <= 0 or (not bounded_projection and rows * cols > 4096) or max(rows, cols) > 1024:
                raise ValueError('Array instruction exceeds bank/scratch capacity')
    begin = max(i + 1 for i, line in enumerate(lines) if line.startswith(f'DRAM 0 {source} '))
    end = max(i + 1 for i, line in enumerate(lines) if line.startswith(f'DRAM 0 {destination} '))
    expected_program = []
    for token in range(tokens):
        expected_program += read_tensor(source, token * width, width, 'ARRAY IN')
        expected_program += [f'ARRAY IS {width} {3 * width} {prefix}wqkv.bin 0 {width * 3 * width * 4}']
        expected_program += write_tensor(destination, token * 3 * width, 3 * width, 'ARRAY OUT')
    if lines[begin:end] != expected_program:
        raise ValueError('Unsupported QKV instruction layout; refusing an ambiguous stage boundary')
    shutil.copytree(model, output)
    if tiled:
        (output / 'tiled_projections.txt').write_text('bounded-transformer-v1\n')
    weights = load(model / f'{prefix}wqkv.bin')
    programs = {'prefix.txt': lines[:begin], 'suffix.txt': lines[end:], 'idle.txt': ['# idle']}
    gather = []
    for core, cols in enumerate(columns):
        name = f'qkv_weight{core}.bin'
        save(output / name, [weights[r * 3 * width + c] for r in range(width) for c in cols])
        programs[f'qkv_core{core}.txt'] = qkv_program(width, tokens, block, core, count, transfer)
        if count > 1 and transfer == 'legacy':
            span = width // count
            for token in range(tokens):
                for part in range(3):
                    gather += read_tensor(f'qkv_core{core}.bin', token * len(cols) + part * span, span, 'DMA K_BUFFER')
                    gather += write_tensor(destination, token * 3 * width + part * width + core * span,
                                           span, 'DMA K_BUFFER')
    programs['gather.txt'] = gather or ['# QKV cores already wrote the final layout']
    for name, program in programs.items():
        (output / name).write_text('\n'.join(program) + '\n')
    (output / 'qkv_plan.txt').write_text(f'{count} {block} {width} {tokens} {transfer}\n')
    (output / 'qkv_columns.json').write_text(json.dumps(columns, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True, help='New experiment directory')
    p.add_argument('--block', type=int, default=3)
    p.add_argument('--model', type=Path, help='Existing FP32 prefill model; omit to generate the lesson preset')
    p.add_argument('--cores', type=int, choices=(1, 2, 4), help='Run one core configuration; omit to compare 1/2/4 cores')
    p.add_argument('--transfer', choices=('direct', 'legacy'), default='direct')
    p.add_argument('--compare-transfers', action='store_true', help='Run both legacy and direct schedules')
    p.add_argument('--build-dir', type=Path, help='Separate CMake build directory')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[3]
    output = args.output.resolve()
    if output.exists():
        p.error('Output exists; choose a new directory to preserve earlier results')
    if args.model is None and not 0 <= args.block < 4:
        p.error('This preset has blocks 0 through 3')
    output.mkdir(parents=True)
    def run(command, log):
        with (output / log).open('w') as stream:
            result = subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Command failed; see {output / log}')
    model = args.model.resolve() if args.model else output / 'model'
    if args.model is None:
        run([sys.executable, Path(__file__).with_name('generate_full.py'), '--output', model,
             '--layers', 4, '--heads', 4, '--width', 16, '--hidden', 24, '--vocab', 20,
             '--tokens', 3, 7, 3], 'generate.log')
    build = args.build_dir.resolve() if args.build_dir else root / 'new_code' / 'build-qkv'
    run(['cmake', '-S', root / 'new_code', '-B', build], 'configure.log')
    run(['cmake', '--build', build, '--target', 'run_qkv', '-j', 4], 'build.log')
    reports = []
    counts = (args.cores,) if args.cores else (1, 2, 4)
    transfers = ('legacy', 'direct') if args.compare_transfers else (args.transfer,)
    for transfer in transfers:
        for count in counts:
            label = f'{transfer}_core{count}' if args.compare_transfers else f'core{count}'
            folder = output / label
            compile_plan(model, folder, args.block, count, transfer)
            run([build / 'bin' / 'run_qkv', folder], f'{label}.log')
            report = json.loads((folder / 'qkv_comparison.json').read_text())
            if not report['pass']:
                raise RuntimeError(f'{transfer} {count}-core verification failed')
            reports.append(report)
            print(f"{transfer} {count} core PASS: total {report['modeled_ns']:.0f} ns", flush=True)
    if counts[0] == 1:
        for report in reports:
            report['full_model_speedup'] = reports[0]['modeled_ns'] / report['modeled_ns']
    (output / 'summary.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(f'Results: {output / "summary.json"}')


if __name__ == '__main__':
    main()
