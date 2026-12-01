"""SystemC regression: direct writes preserve tensors and remove gather traffic.

Run after building run_qkv:
  python3 new_code/examples/transformer/test_qkv_runtime.py --runner PATH
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from qkv_experiment import compile_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', type=Path, required=True)
    args = parser.parse_args()
    runner = args.runner.resolve()
    with tempfile.TemporaryDirectory(prefix='qkv_direct_') as temp:
        root = Path(temp)
        for width, token_ids in ((8, [3]), (32, [3, 7, 3, 2, 1]), (64, [3, 7, 2])):
            model = root / f'model{width}'
            subprocess.run([sys.executable, str(Path(__file__).with_name('generate_full.py')),
                            '--output', str(model), '--layers', '2', '--heads', '4',
                            '--width', str(width), '--hidden', str(width * 2), '--vocab', '20',
                            '--tokens', *map(str, token_ids),
                            *(['--tiled-projections'] if width > 32 else [])], check=True, stdout=subprocess.DEVNULL)
            reports = {}
            for transfer, count in (('legacy', 4), ('direct', 1), ('direct', 2), ('direct', 4)):
                output = root / f'w{width}_{transfer}_{count}'
                compile_plan(model, output, 1, count, transfer)
                result = subprocess.run([str(runner), str(output)], text=True, capture_output=True)
                if result.returncode:
                    raise RuntimeError(result.stdout[-4000:] + result.stderr[-4000:])
                report = json.loads((output / 'qkv_comparison.json').read_text())
                assert report['pass'], report
                assert report['transfer_mode'] == transfer
                assert all(report['qkv_macs_per_core'][i] > 0 for i in range(count))
                if width > 32:
                    assert report['memory_profile'] == 'bounded-transformer-v1'
                    for core in report['core_memory']:
                        assert core['peak_weight_bank_bytes'] <= 16384
                        assert core['peak_input_scratch_bytes'] <= 4096
                        assert core['peak_output_scratch_bytes'] <= 4096
                if transfer == 'direct':
                    assert report['phases'][2]['dram_requests'] == 0
                    assert report['phases'][2]['dram_bytes'] == 0
                reports[transfer, count] = report
            old, new = reports['legacy', 4], reports['direct', 4]
            traffic = lambda report: sum(p['dram_bytes'] for p in report['phases'][1:3])
            assert traffic(old) - traffic(new) == 2 * len(token_ids) * 3 * width * 4
            assert new['modeled_ns'] < old['modeled_ns'], (old, new)
            if width > 32:
                assert new['modeled_ns'] < reports['direct', 1]['modeled_ns']
            print(f"width={width}, tokens={len(token_ids)}: all tensors PASS; "
                  f"4-core {old['modeled_ns']:.0f} -> {new['modeled_ns']:.0f} ns")


if __name__ == '__main__':
    main()
