"""Fresh-process exact 2+2 vs 4 resume for T0090/012, including cache warmth."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/t0090_address_integration_resume.py"


def run(mode, out, *extra):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / path) for path in ("src", "tools", "tools/rep"))
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    command = [sys.executable, str(SCRIPT), "--out", str(out),
               "--mode", mode, "--steps", "4", "--capacity", "4096",
               *extra]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                            text=True, timeout=170)
    if result.returncode:
        raise AssertionError(
            f"resume mode {mode} failed\nstdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}")
    return result


class ResumeTests(unittest.TestCase):
    def test_fresh_process_2plus2_matches_4_cold_warm_unrelated(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            run("first", out)
            run("direct", out)
            run("second", out, "--warm", "cold")
            run("second", out, "--warm", "warm")
            run("second", out, "--warm", "unrelated")
            run("compare", out, "--label", "cold,warm,unrelated")
            report = json.loads((out / "comparison.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(set(report["variants"]),
                             {"cold", "warm", "unrelated"})
            for label, variant in report["variants"].items():
                self.assertTrue(variant["passed"], label)
                self.assertTrue(all(variant["checks"].values()), label)
            self.assertEqual(
                report["variants"]["cold"]["prewarm"]["entries_after"], 0)
            self.assertGreater(
                report["variants"]["warm"]["prewarm"]["entries_after"], 0)
            self.assertGreater(
                report["variants"]["unrelated"]["prewarm"]["entries_after"],
                0)
            # Cache contents are not checkpoint state.
            payload = torch.load(out / "checkpoint.pt", map_location="cpu",
                                 weights_only=False)
            self.assertFalse(any("cache" in str(key).lower()
                                 for key in payload))
            self.assertNotIn("address_cache", payload)
            # A direct reference run is also bit-exact with the adapter.
            ref_dir = out / "reference"
            run("direct", ref_dir, "--capacity", "-1", "--label", "reference")
            reference = json.loads((ref_dir / "reference.json").read_text())
            adapter = json.loads((out / "direct.json").read_text())
            self.assertEqual(reference["model_digest"],
                             adapter["model_digest"])
            self.assertEqual(reference["optimizer_digest"],
                             adapter["optimizer_digest"])
            self.assertEqual(reference["sparse_optimizer_digest"],
                             adapter["sparse_optimizer_digest"])
            self.assertEqual(reference["memory_stats"],
                             adapter["memory_stats"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
