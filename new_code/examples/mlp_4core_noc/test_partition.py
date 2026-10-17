"""Focused planner checks; simulator correctness is checked by the runner."""

import itertools
from dataclasses import asdict
import unittest

from generate_4core_noc import random_model
from partition import (CANDIDATES, CostModel, boundary_phases, estimate,
                       export_phases, layer_phases, parse_strategy,
                       model_signature, path_cost, select_strategies, shape, validate_profile)


class PartitionTests(unittest.TestCase):
    def test_global_selection_matches_exhaustive_search(self):
        model = random_model([7, 11, 9, 3])
        cost = CostModel.load()

        def score(path):
            phases = []
            for index, strategy in enumerate(path):
                if index:
                    rows, cols = shape(model, index)
                    phases += boundary_phases(index - 1, rows, path[index - 1], strategy, cols)
                phases += layer_phases(model, index, strategy)
            return estimate(cost, phases + export_phases(model, path[-1]))

        selected, _ = select_strategies(model, cost)
        self.assertEqual(score(selected), min(score(path) for path in itertools.product(CANDIDATES, repeat=3)))

    def test_matching_shards_stay_local_and_bias_follows_reduction(self):
        output = parse_strategy("output4")
        inputs = parse_strategy("input4")
        phases = boundary_phases(0, 7, output, inputs, 3)
        self.assertEqual(sum(item["noc_bytes"] for item in phases), 0)
        self.assertEqual(len(phases[0]["programs"]), 4)
        phases = layer_phases(random_model([3, 2]), 0, inputs)
        self.assertEqual(set(phases[1]["programs"]), {0, 1, 2})
        self.assertEqual(phases[-1]["kind"], "postprocess")
        self.assertFalse(any("VECTOR SILU" in line for item in phases[:-1]
                             for lines in item["programs"].values() for line in lines))

    def test_capacity_and_manual_plan_validation(self):
        model = random_model([7, 11, 9])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            select_strategies(model, CostModel.load(), [parse_strategy("single")])
        with self.assertRaisesRegex(ValueError, "no feasible"):
            select_strategies(model, CostModel(max_weight_shard_bytes=4))

    def test_measured_boundaries_change_the_selected_path(self):
        model = random_model([7, 11, 9])
        cost = CostModel.load()
        profile = {"version": 1, "units": "cycles", "clock_period_ps": 1000,
                   "model_signature": model_signature(model), "cost_model": asdict(cost),
                   "layers": [{"candidates": {item.name: {"local_cycles": 100, "terminal_cycles": 0}
                                               for item in CANDIDATES}} for _ in range(2)],
                   "boundaries": [{"transitions": {f"{a.name}->{b.name}": {"cycles": 1000}
                                                     for a in CANDIDATES for b in CANDIDATES}}]}
        profile["layers"][0]["candidates"]["output4"]["local_cycles"] = 1
        profile["layers"][0]["candidates"]["single"]["local_cycles"] = 3
        profile["layers"][1]["candidates"]["input4"]["local_cycles"] = 1
        profile["boundaries"][0]["transitions"]["output4->input4"]["cycles"] = 100
        profile["boundaries"][0]["transitions"]["single->input4"]["cycles"] = 2
        validate_profile(model, cost, profile)
        selected, _ = select_strategies(model, cost, measured=profile)
        self.assertEqual([item.name for item in selected], ["single", "input4"])
        self.assertEqual(path_cost(model, selected, cost, profile), 6)
        profile["model_signature"] = "different model"
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_profile(model, cost, profile)


if __name__ == "__main__":
    unittest.main()
