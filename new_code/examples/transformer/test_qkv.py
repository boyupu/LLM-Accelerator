"""Compiler guards and column-layout regression tests; run with unittest."""
import unittest
import json
import tempfile
from pathlib import Path
from qkv_experiment import compile_plan, read_tensor, write_tensor
from split_qkv import head_columns, project, load
from generate_full import save


class QkvTests(unittest.TestCase):
    def test_direct_writes_cover_final_tensor_once_with_correct_values(self):
        # Execute the emitted memory operations independently. Distinct columns
        # and multiple tokens detect wrong source offsets, overlaps and holes.
        for width, tokens in ((8, 1), (16, 3), (32, 5)):
            for count in (1, 2, 4):
                with self.subTest(width=width, tokens=tokens, cores=count), tempfile.TemporaryDirectory() as tmp:
                    model, output = Path(tmp) / 'model', Path(tmp) / 'output'
                    model.mkdir()
                    source, dest = 'state_l0_norm1.bin', 'state_l0_qkv.bin'
                    x = [float(i % 7 - 3) for i in range(tokens * width)]
                    weights = [float(i % 13 - 6) for i in range(width * 3 * width)]
                    save(model / source, x)
                    save(model / 'l0_wqkv.bin', weights)
                    (model / 'model.json').write_text(json.dumps(dict(width=width, heads=4,
                                                                      tokens=list(range(tokens)), layers=1)))
                    lines = [f'DRAM 0 {source} 0 {len(x) * 4}']
                    for token in range(tokens):
                        lines += read_tensor(source, token * width, width, 'ARRAY IN')
                        lines += [f'ARRAY IS {width} {3 * width} l0_wqkv.bin 0 {width * 3 * width * 4}']
                        lines += write_tensor(dest, token * 3 * width, 3 * width, 'ARRAY OUT')
                    (model / 'baseline.txt').write_text('\n'.join(lines) + '\n')
                    compile_plan(model, output, 0, count)
                    result, writes = [None] * (tokens * 3 * width), [0] * (tokens * 3 * width)
                    for core in reversed(range(count)):
                        buffers = {}
                        for line in (output / f'qkv_core{core}.txt').read_text().splitlines():
                            words = line.split()
                            if words[0] == 'DRAM':
                                offset, size = int(words[3]) // 4, int(words[4]) // 4
                                if words[1] == '1':
                                    buffers['DRAM READ'] = load(output / words[2])[offset:offset + size]
                                else:
                                    self.assertEqual(words[2], dest)
                                    payload = buffers['DRAM WRITE']
                                    self.assertEqual(len(payload), size)
                                    result[offset:offset + size] = payload
                                    for index in range(offset, offset + size):
                                        writes[index] += 1
                            elif words[0] == 'DMA':
                                length, offset = int(words[7]), int(words[8])
                                buffers[' '.join(words[4:6])] = buffers[' '.join(words[1:3])][offset:offset + length]
                            elif words[0] == 'ARRAY':
                                rows, cols = int(words[2]), int(words[3])
                                buffers['ARRAY OUT'] = project(buffers['ARRAY IN'], load(output / words[4]), rows, cols)
                            else:
                                self.fail(f'Unexpected instruction: {line}')
                    self.assertEqual(writes, [1] * len(writes))
                    self.assertEqual(result, project(x, weights, width, 3 * width))
                    self.assertTrue((output / 'gather.txt').read_text().startswith('#'))

    def test_invalid_transfer_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'transfer'):
                compile_plan(Path(tmp), Path(tmp) / 'output', 0, 4, 'unknown')
            self.assertFalse((Path(tmp) / 'output').exists())

    def test_columns_cover_once_and_keep_heads(self):
        for count in (1, 2, 4):
            shards = head_columns(16, 4, count)
            self.assertEqual(sorted(c for shard in shards for c in shard), list(range(48)))
            for core, shard in enumerate(shards):
                span = 16 // count
                self.assertEqual(shard[:span], list(range(core * span, (core + 1) * span)))
                self.assertEqual(shard[span:2 * span], [c + 16 for c in shard[:span]])
                self.assertEqual(shard[2 * span:], [c + 32 for c in shard[:span]])

    def test_invalid_head_layouts(self):
        for shape in ((16, 4, 3), (16, 2, 4), (16, 3, 2), (15, 4, 2)):
            with self.assertRaises(ValueError):
                head_columns(*shape)

    def test_known_projection(self):
        self.assertEqual(project([2, 3, -1, 4], [1, 2, 3, 4, 5, 6], 2, 3),
                         [14, 19, 24, 15, 18, 21])

    def test_compiler_rejects_ambiguous_boundary_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'model'
            model.mkdir()
            (model / 'model.json').write_text(json.dumps(dict(width=16, heads=4, tokens=[3], layers=4)))
            (model / 'baseline.txt').write_text('DRAM 0 state_l3_norm1.bin 0 64\n'
                                               'VECTOR ADD 16\nDRAM 0 state_l3_qkv.bin 0 192\n')
            out = Path(tmp) / 'output'
            with self.assertRaisesRegex(ValueError, 'instruction layout'):
                compile_plan(model, out, 3, 2)
            self.assertFalse(out.exists())

    def test_compiler_rejects_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / 'model.json').write_text('{}')
            (model / 'generation.txt').write_text('4')
            with self.assertRaisesRegex(ValueError, 'FP32 prefill'):
                compile_plan(model, model / 'output', 3, 2)

    def test_tiled_compiler_still_rejects_oversized_attention_and_scratch(self):
        for instruction in ('ARRAY QK 64 65 k.bin 0 16640',
                            'ARRAY IS 64 1025 w.bin 0 262400'):
            with self.subTest(instruction=instruction), tempfile.TemporaryDirectory() as tmp:
                model = Path(tmp)
                (model / 'model.json').write_text(json.dumps(dict(
                    width=64, heads=4, tokens=[3], layers=1, tiled_projections=True)))
                (model / 'baseline.txt').write_text(instruction + '\n')
                with self.assertRaisesRegex(ValueError, 'capacity'):
                    compile_plan(model, model / 'output', 0, 4)
                self.assertFalse((model / 'output').exists())


if __name__ == '__main__':
    unittest.main()
