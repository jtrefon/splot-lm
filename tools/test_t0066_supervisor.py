"""CPU-only T0066 supervisor preflight, limit and termination tests."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from t0066_supervisor import (GIB, GpuSample, HostSample, Limits, Supervisor,
                              InterlockError)


class FakeHost:
    def __init__(self, available=20 * GIB, rss=100 * 1024 ** 2):
        self.available = available
        self.rss = rss

    def sample(self):
        return HostSample(time.monotonic(), 32 * GIB, self.available, 0)

    def owned_rss_bytes(self, pgid):
        return self.rss


class FakeGpu:
    def __init__(self, free=22 * GIB, own=1 * GIB, available=True):
        self.free = free
        self.own = own
        self._available = available

    def available(self):
        return self._available

    def sample(self):
        return GpuSample(24 * GIB, self.free, 24 * GIB - self.free)

    def owned_gpu_bytes(self, pgid):
        return self.own


def limits(**changes):
    values = dict(deadline_s=5.0, sample_s=0.05,
                  heartbeat_grace_s=0.1, heartbeat_timeout_s=0.5,
                  stage_grace_s=0.1, stage_timeout_s=0.5,
                  require_gpu=False)
    values.update(changes)
    return Limits(**values)


class SupervisorTests(unittest.TestCase):
    def test_invalid_limits(self):
        with self.assertRaises(InterlockError):
            Limits(min_host_available_bytes=1).validate()
        with self.assertRaises(InterlockError):
            Limits(max_own_gpu_bytes=19 * GIB).validate()

    def test_preflight_host_and_gpu(self):
        supervisor = Supervisor(limits(require_gpu=True), host=FakeHost(),
                                gpu=FakeGpu())
        self.assertTrue(supervisor.preflight()["allowed"])
        low_host = Supervisor(limits(require_gpu=False),
                              host=FakeHost(available=1 * GIB))
        self.assertIn("start_host_available_below_limit",
                      low_host.preflight()["blockers"])
        low_gpu = Supervisor(limits(require_gpu=True), host=FakeHost(),
                             gpu=FakeGpu(free=1 * GIB))
        self.assertIn("start_gpu_free_below_limit",
                      low_gpu.preflight()["blockers"])
        missing = Supervisor(limits(require_gpu=True), host=FakeHost(),
                             gpu=FakeGpu(available=False))
        self.assertIn("gpu_telemetry_missing", missing.preflight()["blockers"])

    def test_benign_child_completes(self):
        supervisor = Supervisor(limits(), host=FakeHost(), gpu=FakeGpu())
        with tempfile.TemporaryDirectory() as tmp:
            result = supervisor.run(
                [sys.executable, "-c", "print('ok')"],
                log_path=Path(tmp) / "log.jsonl")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["exit_code"], 0)

    def test_deadline_terminates_owned_group(self):
        supervisor = Supervisor(limits(deadline_s=0.3), host=FakeHost(),
                                gpu=FakeGpu())
        result = supervisor.run(
            [sys.executable, "-c", "import time; time.sleep(5)"])
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "deadline")
        self.assertGreater(result["elapsed_s"], 0.2)

    def test_rss_cap_terminates(self):
        supervisor = Supervisor(limits(max_owned_rss_bytes=10 * 1024 ** 2),
                                host=FakeHost(rss=100 * 1024 ** 2),
                                gpu=FakeGpu())
        result = supervisor.run(
            [sys.executable, "-c", "import time; time.sleep(5)"])
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "owned_rss_cap")

    def test_gpu_reserve_terminates(self):
        class FallingGpu(FakeGpu):
            def __init__(self):
                super().__init__(free=22 * GIB)
                self.calls = 0

            def sample(self):
                self.calls += 1
                free = 22 * GIB if self.calls == 1 else 1 * GIB
                return GpuSample(24 * GIB, free, 24 * GIB - free)

        supervisor = Supervisor(limits(require_gpu=True,
                                       min_gpu_free_bytes=4 * GIB),
                                host=FakeHost(), gpu=FallingGpu())
        result = supervisor.run(
            [sys.executable, "-c", "import time; time.sleep(5)"])
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "gpu_free_below_reserve")

    def test_stale_progress_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            progress.write_text('{"updated_monotonic": 0.0}')
            supervisor = Supervisor(limits(heartbeat_grace_s=0.0,
                                           heartbeat_timeout_s=0.2),
                                    host=FakeHost(), gpu=FakeGpu())
            result = supervisor.run(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                progress_path=progress)
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "stage_stale")

    def test_liveness_stale_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "live.json"
            live.write_text('{"updated_monotonic": 0.0}')
            supervisor = Supervisor(limits(), host=FakeHost(), gpu=FakeGpu())
            result = supervisor.run(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                liveness_path=live)
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "liveness_stale")

    def test_stage_stale_terminates_with_fresh_liveness(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "live.json"
            stage = Path(tmp) / "stage.json"
            live.write_text(json.dumps({'updated_monotonic': time.monotonic()}))
            stage.write_text('{"updated_monotonic": 0.0, "step": 1}')
            supervisor = Supervisor(limits(), host=FakeHost(), gpu=FakeGpu())
            result = supervisor.run(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                liveness_path=live, stage_path=stage)
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "stage_stale")

    def test_owner_stop_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            stop.write_text("stop")
            supervisor = Supervisor(limits(), host=FakeHost(), gpu=FakeGpu())
            result = supervisor.run(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                owner_stop_path=stop)
        self.assertEqual(result["status"], "terminated")
        self.assertEqual(result["reason"], "owner_stop")


if __name__ == "__main__":
    unittest.main(verbosity=2)
