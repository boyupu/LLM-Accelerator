"""Prepare one fixed 64-sample dataset and six microbatch partitions.

This prepares data only. It does not add batch support to the ACC simulator,
emit instructions, run a simulation, or claim a latency measurement.
Standard-library Python only; never modifies the source model.
"""
import argparse
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'new_code/examples'))
from mlp_batch import input_samples

BATCH_SIZES = (2, 4, 8, 16, 32, 64)


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True,
                        help='A new directory; existing directories are rejected')
    parser.add_argument('--seed', type=int, default=20261021)
    args = parser.parse_args()
    source = args.model.read_bytes()
    model = json.loads(source)
    sample_zero = input_samples(model)[0]
    width = len(sample_zero)
    dims = [width]
    for layer in model['layers']:
        cols = len(layer['bias'])
        if len(layer['weight']) != dims[-1] or any(len(row) != cols for row in layer['weight']):
            raise ValueError('Invalid weight shape')
        dims.append(cols)
    if dims != [1024, 512, 256, 128, 20]:
        raise ValueError(f'Expected the fixed mlp_1024 model, got {dims}')
    args.out.mkdir(parents=True, exist_ok=False)
    # Sample zero is the original single-sample input, useful for regression.
    rng = random.Random(args.seed)
    samples = [[f32(x) for x in sample_zero]]
    samples += [[f32(rng.uniform(-1, 1)) for _ in range(width)] for _ in range(63)]
    flat = [x for row in samples for x in row]
    raw = struct.pack('<' + str(len(flat)) + 'f', *flat)
    (args.out / 'inputs_64.bin').write_bytes(raw)
    (args.out / 'model.fixed.json').write_bytes(source)
    frozen_weights = json.dumps(model['layers'], sort_keys=True, separators=(',', ':')).encode()
    common = {
        'status': 'DATA_PREPARED_NOT_SIMULATED',
        'total_samples': 64,
        'dimensions': dims,
        'dtype': 'little-endian float32',
        'input_seed': args.seed,
        'source_model': str(args.model.resolve()),
        'source_model_sha256': hashlib.sha256(source).hexdigest(),
        'layers_sha256': hashlib.sha256(frozen_weights).hexdigest(),
        'dataset_sha256': hashlib.sha256(raw).hexdigest(),
        'measurement': 'one continuous ACC simulation per setting, all 64 samples',
    }
    (args.out / 'dataset.json').write_text(json.dumps(common, indent=2) + '\n', encoding='utf-8')
    for batch_size in BATCH_SIZES:
        folder = args.out / f'b{batch_size:02d}'
        folder.mkdir()
        chunks = []
        for start in range(0, 64, batch_size):
            offset = start * width * 4
            length = batch_size * width * 4
            chunks.append({
                'first_sample': start,
                'sample_count': batch_size,
                'input_offset_bytes': offset,
                'input_size_bytes': length,
                'output_offset_bytes': start * dims[-1] * 4,
                'output_size_bytes': batch_size * dims[-1] * 4,
            })
        case = dict(common, batch_size=batch_size,
                    microbatch_count=64 // batch_size,
                    input_file='../inputs_64.bin', model_file='../model.fixed.json',
                    expected_output_elements=64 * dims[-1], chunks=chunks)
        (folder / 'experiment.json').write_text(json.dumps(case, indent=2) + '\n', encoding='utf-8')
        # Confirm no missing, repeated or reordered samples in the partition.
        reconstructed = b''.join(raw[c['input_offset_bytes']:c['input_offset_bytes'] + c['input_size_bytes']] for c in chunks)
        if reconstructed != raw:
            raise AssertionError('Partition does not reconstruct the fixed dataset')
        print(f'B={batch_size}: {len(chunks)} microbatches, 64 total samples; data only')
    if args.model.read_bytes() != source:
        raise AssertionError('Source model changed during preparation')
    print(f'Prepared {args.out.resolve()}; batch instructions and runner still need implementation.')


if __name__ == '__main__':
    main()
