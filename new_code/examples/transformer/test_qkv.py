"""Compiler guards and column-layout regression tests; run with unittest."""
import unittest
import json
import tempfile
from pathlib import Path
from qkv_experiment import compile_plan
from split_qkv import head_columns, project


class QkvTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
