"""Run the real Gather runner against generated models in temporary folders."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

EXAMPLE = Path(__file__).resolve().parent
RUNNER = EXAMPLE.parents[1] / "build/bin/run_mlp_4core_noc"


class GatherIntegration(unittest.TestCase):
    def command(self, args):
        result = subprocess.run(args, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def generate(self, folder, dims, activation):
        self.command([sys.executable, str(EXAMPLE / "generate_4core_noc.py"),
                      "--output", str(folder), "--dims", *map(str, dims),
                      "--activation", activation])

    def test_gathered_layers(self):
        for dims, activation in [([4, 8, 2], "silu"), ([4, 9, 2], "none"),
                                 ([4, 8, 1, 7], "silu"), ([16, 32, 8], "silu"), ([4, 8], "none")]:
            with self.subTest(dims=dims, activation=activation), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                self.generate(folder, dims, activation)
                self.command([str(RUNNER), str(folder)])
                references = json.loads((folder / "reference.json").read_text())
                expected = list(references.values())[-1]
                data = (folder / "output_4core.bin").read_bytes()
                self.assertEqual(len(data), 4 * len(expected))
                values = struct.unpack("<" + "f" * len(expected), data)
                self.assertLessEqual(max(abs(a - b) for a, b in zip(values, expected)), 1e-5)
                self.assertEqual(list(folder.glob("merged_layer*.bin")), [])
                for index in range(2, len(dims)):
                    for program in folder.glob(f"layer{index}_core*.txt"):
                        self.assertNotIn("DMA DRAM READ 0 ARRAY IN", program.read_text())
                # No per-core output files exist: success cannot rely on host merge.
                self.assertEqual(list(folder.glob("layer*_core*_output.bin")), [])
                report = json.loads((folder / "comparison_4core.json").read_text())
                self.assertEqual(report["merge_mode"], "noc_gather_unicast_broadcast")
                self.assertTrue(report["pass"])

    def test_missing_phase_fails_before_outputs_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.generate(folder, [4, 8, 2], "none")
            (folder / "layer1_gather_from_core1_recv.txt").unlink()
            output = folder / "output_4core.bin"
            output.write_bytes(b"existing output")
            result = subprocess.run([str(RUNNER), str(folder)], capture_output=True,
                                    text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing instruction file", result.stdout + result.stderr)
            self.assertEqual(output.read_bytes(), b"existing output")


if __name__ == "__main__":
    unittest.main()
