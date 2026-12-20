"""Offline checks for bounded projection estimates. No model generation or SystemC run."""
import unittest

from linear_cost import LinearCost, projections, summarize


class LinearCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LinearCost()

    def test_heads_direct_matches_recorded_qkv(self):
        # Width 256, 4 heads, 8 tokens. Compare with recorded SystemC cycles and traffic.
        for reuse, measured, dram, requests, reads in (
                (1, 249689, 6348800, 544, 416), (4, 119649, 1630208, 616, 104)):
            row = self.model.estimate(256, 768, 8, 4, reuse, heads=4)
            self.assertLess(abs(row['cycles'] - measured) / measured, 0.01)
            self.assertEqual((row['dram_bytes'], row['dram_requests'], row['weight_reads']),
                             (dram, requests, reads))
            self.assertEqual(row['tiles_per_group_per_core'], 13)

    def test_tail_and_partial_mac_lanes(self):
        # 7 tokens in groups of 3, 3, 1. Per-core output width 9 uses two lane groups.
        row = self.model.estimate(513, 18, 7, 2, 3)
        self.assertEqual(row['groups'], 3)
        self.assertEqual(row['weight_bytes'], 3 * 513 * 18 * 4)
        self.assertEqual(row['mac_cycles_per_core'], 7 * 513 * 2)
        self.assertEqual(row['dram_bytes'], row['weight_bytes'] + 7 * 4 * (513 * 2 + 18))
        self.assertEqual(row['dram_requests'], 2 * (3 * 2 + 7 * 2 + 7))

    def test_infeasible_choices_cannot_win(self):
        rows = self.model.rank(256, 768, 8, reuses=(4,), heads=4)
        self.assertEqual([r['cores'] for r in rows['candidates']], [4])
        self.assertEqual([r['cores'] for r in rows['skipped']], [1, 2])
        self.assertIsNone(summarize({'qkv': rows}, 1, reuse=1))
        with self.assertRaisesRegex(ValueError, 'Input scratch'):
            self.model.estimate(1025, 64, 8)
        with self.assertRaisesRegex(ValueError, 'Reuse'):
            self.model.estimate(256, 256, 8, 4, 5)
        # Only two active slots for a short prompt.
        self.assertEqual(self.model.estimate(256, 512, 2, 1, 4)['output_scratch_bytes_per_core'], 4096)

    def test_five_projections_four_blocks(self):
        rows = self.model.rank_projections(projections(256, 512, 4), 8, (4,), (1, 4))
        self.assertEqual(set(rows), {'qkv', 'wo', 'gate', 'up', 'down'})
        before, after = summarize(rows, 4, reuse=1), summarize(rows, 4)
        self.assertEqual((before['weight_bytes'], after['weight_bytes']), (80 << 20, 20 << 20))
        self.assertEqual(before['macs'], after['macs'])
        self.assertEqual(before['macs'], 4 * 8 * (4 * 256 ** 2 + 3 * 256 * 512))
        for total in (before, after):
            self.assertEqual(total['dram_bytes'], total['weight_bytes'] + total['input_bytes'] + total['output_bytes'])
        self.assertLess(after['cycles'], before['cycles'])


if __name__ == '__main__':
    unittest.main()
