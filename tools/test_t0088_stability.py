"""T0088 diagnostics CLI: strong decay, decay projection and safe sqrt."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DiagnosticsTests(unittest.TestCase):
    def test_diagnostics_cli(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "diagnostics.json"
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0088_diagnostics.py"),
                 "--out", str(out)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "passed")
            self.assertTrue(all(report["checks"].values()))
            self.assertTrue(report["strong_decay"])
            self.assertTrue(report["decay_projection"])
            self.assertTrue(report["safe_sqrt"]["finite"])


if __name__ == "__main__":
    unittest.main()
