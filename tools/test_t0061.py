"""Tiny CPU-only tests for T0061 supervisor and launch interlock."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from t0061_supervisor import (HostSample, HostTelemetry, Limits, Supervisor,
                              evaluate_contract, launch_if_allowed)

MIB = 1024 ** 2
GIB = 1024 ** 3


class FakeTelemetry:
    def __init__(self, rss=1 * MIB, available=8 * GIB, fail=False):
        self.rss = rss
        self.available = available
        self.fail = fail

    def sample(self):
        if self.fail:
            raise RuntimeError("synthetic telemetry missing")
        return HostSample(time.monotonic(), 16 * GIB, self.available, 50.0, 0, True)

    def owned_rss_bytes(self, pgid):
        if self.fail:
            raise RuntimeError("synthetic telemetry missing")
        return self.rss


def limits(**kw):
    values = dict(deadline_s=3.0, sample_s=0.05, grace_s=0.2,
                  heartbeat_timeout_s=0.5, heartbeat_grace_s=0.1)
    values.update(kw)
    return Limits(**values)


class SupervisorTests(unittest.TestCase):
    def test_timeout_terminates_owned_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = Supervisor(limits(deadline_s=0.35), FakeTelemetry())
            r = sup.run([sys.executable, "-c", "import time; time.sleep(10)"],
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "deadline")
            self.assertLess(r["elapsed_s"], 3.0)
            self.assertIsNotNone(r["pgid"])

    def test_rss_cap_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = Supervisor(limits(deadline_s=3.0), FakeTelemetry(rss=3 * GIB))
            r = sup.run([sys.executable, "-c", "import time; time.sleep(10)"],
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "owned_rss_cap")

    def test_missing_telemetry_blocks_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "marker"
            sup = Supervisor(limits(), FakeTelemetry(fail=True))
            r = sup.run([sys.executable, "-c",
                         f"open({str(marker)!r},'w').write('x')"],
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "blocked")
            self.assertFalse(marker.exists())
            self.assertIn("telemetry_missing", r["reason"])
            self.assertIn("synthetic telemetry missing", r["preflight"]["error"])

    def test_owner_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            stop.write_text("stop")
            sup = Supervisor(limits(deadline_s=3.0), FakeTelemetry())
            r = sup.run([sys.executable, "-c", "import time; time.sleep(10)"],
                        owner_stop_path=stop, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "owner_stop")

    def test_stale_progress_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            script = (
                "import json,time;"
                f"open({str(progress)!r},'w').write(json.dumps({{'stage':'x','updated_monotonic':time.monotonic()}}));"
                "time.sleep(10)"
            )
            sup = Supervisor(limits(deadline_s=3.0, heartbeat_timeout_s=0.2,
                                    heartbeat_grace_s=0.05), FakeTelemetry())
            r = sup.run([sys.executable, "-c", script], progress_path=progress,
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "progress_stale")

    def test_group_cleanup_includes_grandchild(self):
        with tempfile.TemporaryDirectory() as tmp:
            child = (
                "import subprocess,sys,time;"
                f"subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']);"
                "time.sleep(30)"
            )
            sup = Supervisor(limits(deadline_s=0.4), FakeTelemetry())
            r = sup.run([sys.executable, "-c", child], log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            time.sleep(0.3)
            out = subprocess.run(["ps", "-Ao", "pid=,pgid="], capture_output=True,
                                 text=True, check=True).stdout
            members = [line for line in out.splitlines()
                       if len(line.split()) == 2 and int(line.split()[1]) == r["pgid"]]
            self.assertEqual(members, [])

    def test_completed_tiny_cpu_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.txt"
            sup = Supervisor(limits(deadline_s=3.0), FakeTelemetry())
            r = sup.run([sys.executable, "-c", "print('ok')"], stdout_path=out,
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "completed")
            self.assertEqual(out.read_text().strip(), "ok")

    def test_host_telemetry_read_only(self):
        sample = HostTelemetry().sample()
        self.assertGreater(sample.total_bytes, 0)
        self.assertGreater(sample.available_bytes, 0)
        self.assertGreaterEqual(sample.level_percent, 0)
        self.assertLessEqual(sample.level_percent, 100)


def valid_mps_contract():
    return {
        "panel_domains": 9,
        "rights_verified": True,
        "telemetry": {"verified": True, "start_available_bytes": 8 * GIB},
        "owner_approved": True,
        "device": "mps",
        "mps_approved": True,
        "allocator": {"cap_bytes": 4 * GIB, "watermark_ratio": 0.9,
                      "fallback_cpu": False, "unlimited": False},
        "per_arm_isolation": True,
        "external_supervisor": True,
        "budget": {"all_arm_wall_s": 100, "window_s": 200,
                   "includes_validation_checkpoint_cleanup": True},
    }


class InterlockTests(unittest.TestCase):
    def test_valid_mps_contract_is_allowed_statically(self):
        self.assertEqual(evaluate_contract(valid_mps_contract()),
                         {"allowed": True, "blockers": []})

    def test_failed_gates_block(self):
        cases = [
            ("panel_domains", 7, "panel_domains_below_8"),
            ("rights_verified", False, "rights_unverified"),
            ("telemetry", {"verified": False, "start_available_bytes": 8 * GIB},
             "telemetry_unverified"),
            ("device", "cuda", "device_unapproved"),
            ("allocator", {"cap_bytes": 5 * GIB, "watermark_ratio": 0.9},
             "allocator_cap_invalid"),
            ("allocator", {"cap_bytes": 4 * GIB, "watermark_ratio": 1.0},
             "watermark_invalid"),
            ("allocator", {"cap_bytes": 4 * GIB, "watermark_ratio": 0.9,
                           "fallback_cpu": True}, "allocator_fallback_or_unlimited"),
            ("per_arm_isolation", False, "per_arm_isolation_missing"),
            ("external_supervisor", False, "external_supervisor_missing"),
            ("budget", {"all_arm_wall_s": 300, "window_s": 200,
                        "includes_validation_checkpoint_cleanup": True},
             "budget_exceeds_window"),
            ("budget", {"all_arm_wall_s": 100, "window_s": 200,
                        "includes_validation_checkpoint_cleanup": False},
             "budget_incomplete"),
        ]
        for key, value, blocker in cases:
            contract = valid_mps_contract()
            contract[key] = value
            result = evaluate_contract(contract)
            self.assertFalse(result["allowed"], key)
            self.assertIn(blocker, result["blockers"], key)

    def test_blocked_contract_does_not_call_launcher(self):
        called = []
        contract = valid_mps_contract()
        contract["panel_domains"] = 7
        result = launch_if_allowed(contract, lambda: called.append(True))
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(called, [])

    def test_allowed_contract_calls_launcher(self):
        result = launch_if_allowed(valid_mps_contract(), lambda: "launched")
        self.assertEqual(result, "launched")


if __name__ == "__main__":
    unittest.main(verbosity=2)
