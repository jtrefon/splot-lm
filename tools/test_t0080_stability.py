"""T0080 CLI diagnostics: stability report and bounded phase benchmark."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class StabilityCLITests(unittest.TestCase):
    def test_stability_cli(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stability.json"
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0080_stability.py"),
                 "--out", str(out), "--steps", "32"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "passed")
            self.assertTrue(all(report["checks"].values()))
            self.assertGreater(report["paper_sequence"]["gdn2_norms"][-1], 1.0)
            self.assertLessEqual(
                report["paper_sequence"]["kda_plus_norms"][-1], 1.0)

    def test_cpu_benchmark_cli(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark.json"
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0080_benchmark.py"),
                 "--out", str(out), "--device", "cpu", "--repeats", "1"],
                capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["device"], "cpu")
            self.assertFalse(report["backend"]["silent_fallback"])
            for arm in ("baseline_gdn", "stable_kda_plus"):
                row = report[arm]
                self.assertGreater(row["parameter_count"], 0)
                self.assertGreater(
                    row["training"]["median_total_seconds"], 0.0)
                self.assertGreater(
                    row["prefill"]["median_prefill_seconds"], 0.0)
                self.assertGreater(
                    row["prefill"]["median_continuation_seconds"], 0.0)
            self.assertGreater(
                report["stable_kda_plus"]["parameter_count"],
                report["baseline_gdn"]["parameter_count"])


if __name__ == "__main__":
    unittest.main()
