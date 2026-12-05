"""T0090 attempt-005 supervisor fault-injection tests (no torch import)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from t0063_supervisor import (GroupTelemetry, Limits, Supervisor,
                              TelemetryError, WorkerContract)
from t0065_mps_supervisor import MPSProgressGuard
from t0090_supervisor import _clear_stale, _limits

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "tools/t0090_mock_worker.py"


class FakeHost:
    def __init__(self, available=12 * 1024 ** 3, swap=1 * 1024 ** 3,
                 pageouts=100, swap_sequence=None, pageout_sequence=None,
                 pressure_sequence=None, fail_after=None):
        from t0063_supervisor import HostSample
        self.HostSample = HostSample
        self.available = available
        self.swap = swap
        self.pageouts = pageouts
        self.swap_sequence = list(swap_sequence or [])
        self.pageout_sequence = list(pageout_sequence or [])
        self.pressure_sequence = list(pressure_sequence or [])
        self.fail_after = fail_after
        self.calls = 0

    def sample(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise TelemetryError("synthetic telemetry loss")
        swap = (self.swap_sequence.pop(0)
                if self.swap_sequence else self.swap)
        pageouts = (self.pageout_sequence.pop(0)
                    if self.pageout_sequence else self.pageouts)
        pressure = (self.pressure_sequence.pop(0)
                    if self.pressure_sequence else True)
        return self.HostSample(
            time.monotonic(), 16 * 1024 ** 3, self.available, pressure,
            1 if pressure else 2, swap, 0.0, "fake", "fake", 75.0,
            pageouts, 0)


def limits(**overrides):
    values = dict(
        deadline_s=20.0, task_window_s=20.0, sample_s=0.1,
        max_owned_rss_bytes=32 * 1024 ** 2,
        min_available_bytes=4 * 1024 ** 3,
        start_available_bytes=6 * 1024 ** 3,
        max_swap_used_bytes=4 * 1024 ** 3,
        max_swap_growth_bytes=512 * 1024 ** 2,
        heartbeat_timeout_s=1.0, heartbeat_grace_s=0.5, grace_s=1.0,
        max_output_bytes=1024 * 1024, max_log_bytes=1024 * 1024,
        max_scratch_bytes=128 * 1024 ** 2)
    values.update(overrides)
    return Limits(**values)


def completion_limits(**overrides):
    values = dict(
        deadline_s=None, task_window_s=None, sample_s=0.1,
        max_owned_rss_bytes=64 * 1024 ** 2,
        min_available_bytes=4 * 1024 ** 3,
        start_available_bytes=6 * 1024 ** 3,
        max_swap_used_bytes=4 * 1024 ** 3,
        max_swap_growth_bytes=512 * 1024 ** 2,
        heartbeat_timeout_s=1.0, heartbeat_grace_s=0.5, grace_s=1.0,
        max_output_bytes=1024 * 1024, max_log_bytes=1024 * 1024,
        max_scratch_bytes=128 * 1024 ** 2,
        completion_driven=True, progress_stall_s=1.0,
        max_pageout_growth=1000, mps_sample_staleness_s=1.0)
    values.update(overrides)
    return Limits(**values)


class SupervisorFaultTests(unittest.TestCase):
    def _contract(self, directory, *, mode, **extra):
        directory = Path(directory)
        progress = directory / "progress.json"
        result = directory / "result.json"
        contract = {"progress_path": str(progress), "result_path": str(result),
                    "mode": mode, "sleep": 5}
        contract.update(extra)
        path = directory / "contract.json"
        path.write_text(json.dumps(contract) + "\n")
        worker = WorkerContract(
            task_id="T0090-test", worker_path=str(WORKER),
            worker_sha256=hashlib.sha256(WORKER.read_bytes()).hexdigest(),
            device="cpu", worker_args=("--contract", str(path)))
        return worker, progress, result

    def test_rss_cap_terminates_owned_group(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(directory, mode="rss",
                                                       mb=64)
            guard = Supervisor(limits(), telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "terminated")
            self.assertEqual(run["reason"], "owned_rss_cap")
            self.assertGreater(run["max_owned_rss_bytes"], 32 * 1024 ** 2)
            self.assertEqual(run["cleanup"]["remaining"], 0)

    def test_missing_heartbeat_and_owner_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="sleep", sleep=5, no_heartbeat=True)
            guard = Supervisor(limits(), telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "terminated")
            self.assertEqual(run["reason"], "progress_missing")

            stop = Path(directory) / "owner-stop"
            stop.write_text("stop\n")
            worker, progress, result = self._contract(
                directory, mode="sleep", sleep=1)
            blocked = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                owner_stop_path=stop)
            self.assertEqual(blocked["status"], "blocked")
            self.assertIn("owner_stop_present", blocked["reason"])

    def test_spawned_descendant_is_cleaned_up(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="spawn", sleep=1)
            guard = Supervisor(limits(max_owned_rss_bytes=128 * 1024 ** 2),
                               telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["cleanup"]["remaining"], 0)
            self.assertTrue(run["cleanup"]["identity_verified"])

    def test_mps_progress_cap_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            progress = Path(directory) / "progress.json"
            guard = MPSProgressGuard(limits(), 1024 * 1024,
                                     telemetry=FakeHost(),
                                     group_telemetry=GroupTelemetry())
            progress.write_text(json.dumps({
                "stage": "benchmark",
                "updated_monotonic": time.monotonic(),
                "mps_driver": 2 * 1024 * 1024,
                "mps_current": 2 * 1024 * 1024,
                "rss_bytes": 1024 * 1024}) + "\n")
            ok, reason, stage = guard._heartbeat(progress, time.monotonic())
            self.assertFalse(ok)
            self.assertEqual(reason, "mps_driver_cap")
            self.assertEqual(stage, "benchmark")

    def test_completion_mode_rejects_elapsed_deadline(self):
        for value in ({"deadline_s": 1.0},
                      {"task_window_s": 10.0}):
            with self.assertRaises(Exception):
                completion_limits(**value).validate()

    def test_t0090_limits_are_completion_driven(self):
        class Args:
            stall_s = 30.0
            max_pageout_growth = 128
            max_rss_gb = 2.0
            min_gb = 1.0
            prospective_gb = 1.5
            reserve_gb = 1.0

        configured = _limits(Args())
        self.assertTrue(configured.completion_driven)
        self.assertIsNone(configured.deadline_s)
        self.assertIsNone(configured.task_window_s)
        self.assertEqual(configured.progress_stall_s, 30.0)
        self.assertEqual(configured.max_pageout_growth, 128)

    def test_completion_driven_progress_beyond_former_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="progress", sleep=2.0, interval=0.05)
            guard = Supervisor(
                completion_limits(progress_stall_s=0.75, sample_s=0.05),
                telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "completed", run)
            self.assertTrue(run["completion_driven"])
            self.assertGreater(run["elapsed_s"], 1.0)
            self.assertGreaterEqual(run["progress_updates"], 2)
            self.assertEqual(run["cleanup"]["remaining"], 0)
            self.assertIn("interval", run["max_owned_rss_scope"])

    def test_completion_driven_stalled_progress_terminates(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="stall", sleep=5.0, interval=0.05)
            guard = Supervisor(
                completion_limits(progress_stall_s=0.4, sample_s=0.05),
                telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "terminated", run)
            self.assertEqual(run["reason"], "progress_stalled", run)
            self.assertEqual(run["cleanup"]["remaining"], 0)

    def test_completion_driven_regressed_progress_terminates(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="regress", sleep=2.0, interval=0.05)
            guard = Supervisor(
                completion_limits(progress_stall_s=2.0, sample_s=0.05),
                telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "terminated", run)
            self.assertEqual(run["reason"], "progress_regressed", run)

    def test_completion_driven_wrong_pid_and_stale_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="wrong_pid", sleep=2.0, interval=0.05)
            progress.write_text(json.dumps({"stage": "stale",
                                            "progress": 99,
                                            "pid": os.getpid(),
                                            "updated_monotonic":
                                                time.monotonic()}))
            guard = Supervisor(completion_limits(), telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertTrue(run["stale_progress_removed"])
            self.assertEqual(run["status"], "terminated", run)
            self.assertEqual(run["reason"], "progress_owner_mismatch", run)

    def test_completion_driven_pressure_transition(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="progress", sleep=2.0, interval=0.05)
            guard = Supervisor(
                completion_limits(sample_s=0.05),
                telemetry=FakeHost(pressure_sequence=[True, True, False]))
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "terminated", run)
            self.assertEqual(run["reason"], "host_pressure_not_normal", run)

    def test_completion_driven_swap_pageout_and_telemetry_faults(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="progress", sleep=2.0, interval=0.05)
            guard = Supervisor(
                completion_limits(max_swap_used_bytes=4 * 1024 ** 3,
                                  sample_s=0.05),
                telemetry=FakeHost(swap_sequence=[1 * 1024 ** 3,
                                                  1 * 1024 ** 3,
                                                  5 * 1024 ** 3]))
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["reason"], "swap_above_limit", run)

            guard = Supervisor(
                completion_limits(max_pageout_growth=500, sample_s=0.05),
                telemetry=FakeHost(pageout_sequence=[100, 100, 2000]))
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["reason"], "pageout_growth", run)

            guard = Supervisor(
                completion_limits(sample_s=0.05),
                telemetry=FakeHost(pageouts=None))
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress)
            self.assertEqual(run["status"], "blocked", run)
            self.assertIn("pageouts_unavailable", run["reason"])

            guard = Supervisor(
                completion_limits(sample_s=0.05),
                telemetry=FakeHost(fail_after=1))
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["reason"], "telemetry_error", run)
            self.assertEqual(run["cleanup"]["remaining"], 0)

    def test_completion_driven_live_owner_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            worker, progress, result = self._contract(
                directory, mode="progress", sleep=5.0, interval=0.05)
            stop = Path(directory) / "owner-stop"
            threading.Timer(0.3, lambda: stop.write_text("stop\n")).start()
            guard = Supervisor(completion_limits(sample_s=0.05),
                               telemetry=FakeHost())
            run = guard.run_contract(
                worker, cwd=directory, progress_path=progress,
                owner_stop_path=stop,
                stdout_path=Path(directory) / "out.txt",
                stderr_path=Path(directory) / "err.txt",
                log_path=Path(directory) / "log.jsonl")
            self.assertEqual(run["status"], "terminated", run)
            self.assertEqual(run["reason"], "owner_stop", run)
            self.assertEqual(run["cleanup"]["remaining"], 0)

    def test_mps_sample_error_and_staleness_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            progress = Path(directory) / "progress.json"
            guard = MPSProgressGuard(
                completion_limits(), 1024 * 1024, device="mps",
                telemetry=FakeHost(), group_telemetry=GroupTelemetry())
            now = time.monotonic()
            base = {"stage": "benchmark", "progress": 1,
                    "pid": os.getpid(), "updated_monotonic": now,
                    "mps_driver": 0, "mps_current": 0, "rss_bytes": 0}
            progress.write_text(json.dumps(dict(
                base, mps_error="synthetic",
                mps_sample_monotonic=now)))
            ok, reason, stage, value = guard._heartbeat_state(
                progress, now, expected_pid=os.getpid())
            self.assertFalse(ok)
            self.assertEqual(reason, "mps_sample_error")
            self.assertEqual(stage, "benchmark")
            progress.write_text(json.dumps(dict(
                base, mps_sample_monotonic=now - 5.0)))
            ok, reason, _, _ = guard._heartbeat_state(
                progress, now, expected_pid=os.getpid())
            self.assertFalse(ok)
            self.assertEqual(reason, "mps_sample_stale")
            progress.write_text(json.dumps(dict(
                base, mps_sample_monotonic=now)))
            ok, reason, _, value = guard._heartbeat_state(
                progress, now, expected_pid=os.getpid())
            self.assertTrue(ok, reason)
            self.assertEqual(value, 1)

    def test_stale_result_file_is_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            progress = Path(directory) / "progress.json"
            result = Path(directory) / "result.json"
            progress.write_text("stale\n")
            result.write_text("stale\n")
            removed = _clear_stale({"progress_path": str(progress),
                                    "result_path": str(result)})
            self.assertEqual(sorted(removed), ["progress.json", "result.json"])
            self.assertFalse(progress.exists())
            self.assertFalse(result.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
