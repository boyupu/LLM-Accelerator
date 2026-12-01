"""Launcher regression tests; SystemC runtime checks live with each workload."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as launcher


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = Path(self.temp.name) / "model"
        self.model.mkdir()
        (self.model / "model.json").write_text(json.dumps({"layers": 4, "heads": 4}))
        (self.model / "graph.txt").write_text("LINEAR\n")

    def invoke(self, *extra, family="full_transformer"):
        argv = ["run.py", "--model", str(self.model), "--backend", "accelerator", "--cores", "4", *extra]
        with patch.object(sys, "argv", argv), \
             patch.object(launcher, "resolve_model", return_value=(family, self.model)), \
             patch.object(launcher, "clock_period_ps", return_value=1000), \
             patch.object(launcher, "accelerator") as accelerator, \
             patch.object(launcher, "show_summary"), \
             contextlib.redirect_stdout(io.StringIO()):
            launcher.main()
            return accelerator.call_args.args

    def test_qkv_defaults_to_last_block_and_direct(self):
        args = self.invoke("--workload", "transformer", "--mode", "qkv")
        self.assertEqual(args[:4], ("full_transformer", self.model, 4, "qkv"))
        self.assertEqual(args[-2:], (3, "direct"))

    def test_qkv_flags_select_mode_and_legacy(self):
        args = self.invoke("--qkv-block", "1", "--qkv-transfer", "legacy")
        self.assertEqual(args[3], "qkv")
        self.assertEqual(args[-2:], (1, "legacy"))

    def test_existing_baseline_qkv_command_selects_qkv(self):
        args = self.invoke("--mode", "baseline", "--qkv-block", "3")
        self.assertEqual(args[3], "qkv")
        self.assertEqual(args[-2:], (3, "direct"))

    def test_large_preset_selects_bounded_qkv_by_default(self):
        (self.model / "tiled_projections.txt").write_text("bounded\n")
        args = self.invoke("--workload", "transformer")
        self.assertEqual(args[3], "qkv")
        with self.assertRaises(RuntimeError):
            self.invoke("--mode", "resident")

    def test_compare_cores_routes_to_comparison(self):
        with patch.object(sys, "argv", ["run.py", "--workload", "transformer", "--model", str(self.model),
                                        "--backend", "accelerator", "--compare-cores"]), \
             patch.object(launcher, "resolve_model", return_value=("full_transformer", self.model)), \
             patch.object(launcher, "compare_qkv_cores") as compare, \
             patch.object(launcher, "accelerator") as single_run, \
             contextlib.redirect_stdout(io.StringIO()):
            launcher.main()
        compare.assert_called_once_with(self.model, 3, "direct", 1000)
        single_run.assert_not_called()

    def test_rejects_incompatible_options(self):
        for options in (("--qkv-block", "4"), ("--qkv-block", "-1"),
                        ("--mode", "resident", "--qkv-transfer", "direct"),
                        ("--mode", "qkv", "--block-split", "1,1,1,1"),
                        ("--mode", "qkv", "--backend", "cpu"),
                        ("--workload", "mlp", "--mode", "qkv")):
            with self.subTest(options=options), self.assertRaises(RuntimeError):
                self.invoke(*options)

    def test_rejects_decode_bf16_and_indivisible_heads(self):
        (self.model / "generation.txt").write_text("1\n")
        with self.assertRaises(RuntimeError):
            self.invoke("--mode", "qkv")
        (self.model / "generation.txt").unlink()
        (self.model / "graph.txt").write_text("LINEAR_BF16\n")
        with self.assertRaises(RuntimeError):
            self.invoke("--mode", "qkv")
        (self.model / "graph.txt").write_text("LINEAR\n")
        (self.model / "model.json").write_text(json.dumps({"layers": 4, "heads": 2}))
        with self.assertRaises(RuntimeError):
            self.invoke("--mode", "qkv")

    def test_mlp_keeps_existing_partition_dispatch(self):
        with patch.object(launcher, "prepare_batch_model", return_value=self.model):
            args = self.invoke("--workload", "mlp", "--batch-size", "1", "--alpa", "best", family="mlp")
        self.assertEqual(args[:5], ("mlp", self.model, 4, None, "auto"))

    def test_workload_filters_list(self):
        for workload, expected, excluded in (("mlp", "mlp:", "full_transformer:"),
                                             ("transformer", "full_transformer:", "mlp:")):
            output = io.StringIO()
            with patch.object(sys, "argv", ["run.py", "--workload", workload, "--list"]), \
                 contextlib.redirect_stdout(output):
                launcher.main()
            self.assertIn(expected, output.getvalue())
            self.assertNotIn(excluded, output.getvalue())

    def test_qkv_compiles_real_plan_without_changing_source(self):
        import subprocess
        source = Path(self.temp.name) / "source"
        subprocess.run([sys.executable, str(launcher.TRANSFORMER_COMPILER), "--output", str(source),
                        "--layers", "1", "--heads", "4", "--width", "8", "--hidden", "16",
                        "--vocab", "16", "--tokens", "3"], check=True, stdout=subprocess.DEVNULL)
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        with patch.object(launcher, "RUNS", Path(self.temp.name) / "runs"), \
             patch.object(launcher, "build") as build, patch.object(launcher, "run") as execute:
            reports = [launcher.accelerator("full_transformer", source, 4, "qkv", qkv_block=0)
                       for _ in range(2)]
        self.assertNotEqual(reports[0], reports[1])
        self.assertEqual(build.call_args.args, ("run_qkv",))
        self.assertEqual(execute.call_args.args[0], [launcher.BUILD / "bin" / "run_qkv", reports[1].parent])
        self.assertEqual((reports[0].parent / "qkv_plan.txt").read_text(), "4 0 8 1 direct\n")
        self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})


if __name__ == "__main__":
    unittest.main()
