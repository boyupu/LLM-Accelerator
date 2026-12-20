"""Validate the analytical estimator with the published PR #15 measurements."""
from itertools import combinations
import unittest

from attention_cost import AttentionCost


# ATTENTION_PARTITION.md at dfdeb61. Each record is (requested cores,
# strategy, A-stage ns, and, where published, DRAM bytes and request count).
BENCHMARKS = (
    ((32, 4, 5, False), (
        (1, 'qkv-only', 39370), (2, 'qkv-only', 38747), (4, 'qkv-only', 37803, 80960, 540),
        (1, 'heads', 39371), (2, 'heads', 21773), (4, 'heads', 12355, 80960, 540),
        (1, 'queries', 39371), (2, 'queries', 23648), (4, 'queries', 15122, 80960, 540),
        (1, 'heads-direct', 32246), (2, 'heads-direct', 17579), (4, 'heads-direct', 9875, 75840, 380),
    )),
    ((256, 4, 8, True), (
        (4, 'qkv-only', 317385, 6555904, 1248), (4, 'heads', 267434, 6555904, 1248),
        (4, 'queries', 267567, 6555904, 1248), (4, 'heads-direct', 262417, 6490368, 992),
    )),
    ((64, 4, 32, True), (
        (4, 'qkv-only', 315454, 2065408, 3456), (4, 'heads', 135240, 2065408, 3456),
        (4, 'queries', 135797, 2065408, 3456), (4, 'heads-direct', 118535, 1999872, 2432),
    )),
    ((32, 2, 16, False), (
        (2, 'heads', 43969), (2, 'queries', 43973), (4, 'queries', 35971), (2, 'heads-direct', 35777),
    )),
)


class AttentionCostTests(unittest.TestCase):
    def test_pr15_rankings_and_traffic(self):
        estimator = AttentionCost()
        for shape, measured in BENCHMARKS:
            with self.subTest(shape=shape):
                estimates = {(row['requested_cores'], row['strategy']): row for row in estimator.rank(*shape)}
                fastest = min(measured, key=lambda row: row[2])
                selected = min(measured, key=lambda row: estimates[row[:2]]['cycles'])
                self.assertEqual(selected, fastest)

                errors = []
                for count, strategy, actual, *traffic in measured:
                    estimate = estimates[count, strategy]
                    errors.append(abs(estimate['cycles'] - actual) / actual)
                    if traffic:
                        self.assertEqual((estimate['dram_bytes'], estimate['dram_requests']), tuple(traffic))
                self.assertLess(max(errors), 0.10)

                ordered = tied = reversed_order = 0
                for before, after in combinations(sorted(measured, key=lambda row: row[2]), 2):
                    if before[2] == after[2]:
                        continue
                    left, right = (estimates[row[:2]]['cycles'] for row in (before, after))
                    ordered += left < right
                    tied += left == right
                    reversed_order += left > right
                estimate = estimates[selected[:2]]['cycles']
                print(f'width/heads/tokens={shape[:3]}: {selected[1]}@{selected[0]}, '
                      f'{estimate:,} estimated vs {selected[2]:,} measured cycles, '
                      f'max error {max(errors):.2%}; pairs {ordered} correct / {tied} tied / {reversed_order} reversed')

    def test_skips_head_strategies_and_accounts_for_capacity(self):
        estimator = AttentionCost()
        rows = estimator.rank(32, 2, 16, False, counts=(4,))
        self.assertEqual([(r['strategy'], r['qkv_cores'], r['attention_cores']) for r in rows], [('queries', 2, 4)])
        with self.assertRaisesRegex(ValueError, 'capacity'):
            estimator.rank(256, 4, 8, False)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            estimator.rank(256, 4, 65, True)

    def test_qkv_reuse_counts_weight_tiles_and_checks_partial_sum_capacity(self):
        estimator = AttentionCost()
        rows = {row['qkv_cores']: row for row in estimator.compare_qkv_reuse(
            256, 4, 8, True, strategies=('heads-direct',))}
        for cores in (1, 2):
            self.assertIn('output scratch', rows[cores]['skip_reason'])
            self.assertNotIn('reuse', rows[cores])
        row = rows[4]
        self.assertEqual(row['partial_sum_bytes_per_core'], 3072)
        before, after = row['baseline'], row['reuse']
        self.assertEqual((before['qkv_weight_bytes'], after['qkv_weight_bytes']), (6291456, 1572864))
        self.assertEqual((before['qkv']['dram_bytes'], after['qkv']['dram_bytes']), (6348800, 1630208))
        self.assertEqual((before['qkv']['cycles'], after['qkv']['cycles']), (249734, 120438))
        self.assertEqual(before['a_cycles'] - before['qkv']['cycles'], after['a_cycles'] - after['qkv']['cycles'])

        # A tail batch loads the same weights once, with traffic only for its real tokens.
        tail, = estimator.compare_qkv_reuse(256, 4, 5, True, (4,), ('heads-direct',))
        self.assertEqual(tail['reuse']['qkv_weight_bytes'], after['qkv_weight_bytes'])
        self.assertEqual(after['qkv']['dram_bytes'] - tail['reuse']['qkv']['dram_bytes'],
                         3 * 4 * (4 * 256 + 3 * 256))


if __name__ == '__main__':
    unittest.main()
