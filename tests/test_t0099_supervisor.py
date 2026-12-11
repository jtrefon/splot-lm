"""T0099 supervisor lifecycle tests (platform-neutral)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import t0099_supervisor as supervisor


class SupervisorTests(unittest.TestCase):
    def test_short_child_completes_without_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = supervisor.main([
                "--run-root", str(root),
                "--interval", "0.05",
                "--grace", "5",
                "--heartbeat-timeout", "60",
                "--",
                sys.executable, "-c",
                "import json, pathlib; "
                f"pathlib.Path({str(root / 'heartbeat.json')!r})"
                ".write_text(json.dumps({'cumulative_content_tokens': 0}))",
            ])
            self.assertEqual(code, 0)
            report = json.loads((root / "supervisor.json").read_text())
            self.assertIsNone(report["stop_reason"])
            self.assertEqual(report["child_exit_code"], 0)
            self.assertGreaterEqual(report["samples"], 1)
            self.assertTrue((root / "supervisor-telemetry.jsonl").is_file())
            row = json.loads((root / "supervisor-telemetry.jsonl")
                             .read_text().splitlines()[0])
            self.assertEqual(row["schema"],
                             supervisor.TELEMETRY_SCHEMA)

    def test_stale_heartbeat_is_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "heartbeat.json").write_text(json.dumps(
                {"cumulative_content_tokens": 0}))
            # Backdate the heartbeat so the supervisor sees a stale liveness
            # signal and stops only the owned child.
            import os
            import time
            old = time.time() - 600
            os.utime(root / "heartbeat.json", (old, old))
            code = supervisor.main([
                "--run-root", str(root),
                "--interval", "0.05",
                "--grace", "5",
                "--heartbeat-timeout", "1",
                "--",
                sys.executable, "-c", "import time; time.sleep(30)",
            ])
            self.assertEqual(code, 1)
            report = json.loads((root / "supervisor.json").read_text())
            self.assertIn("heartbeat_stale",
                          report["stop_reason"]["reasons"])
            self.assertIsNotNone(report["child_exit_code"])


if __name__ == "__main__":
    unittest.main()
