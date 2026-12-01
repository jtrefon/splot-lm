"""Tiny CPU-only tests for the T0063 hardened supervisor. No torch/MPS."""
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from t0063_supervisor import (GIB, MIB, GroupMember, GroupSample, HostSample,
                              GroupTelemetry, HostTelemetry, Limits, Supervisor, TelemetryError,
                              WorkerContract, validate_host_sample,
                              validate_worker_contract)


def limits(**kw):
    values = dict(deadline_s=2.0, task_window_s=4.0, sample_s=0.05,
                  heartbeat_timeout_s=0.3, heartbeat_grace_s=0.15,
                  grace_s=0.2, max_output_bytes=1 * MIB,
                  max_log_bytes=8 * MIB, max_scratch_bytes=1 * MIB)
    values.update(kw)
    return Limits(**values)


class FakeHost:
    def __init__(self, available=10 * GIB, pressure=True, swap=0,
                 fail_after=None, latency=0.0, swap_sequence=None,
                 before_fail=None):
        self.available = available
        self.pressure = pressure
        self.swap = swap
        self.fail_after = fail_after
        self.latency = latency
        self.calls = 0
        self.swap_sequence = list(swap_sequence or [])
        self.before_fail = before_fail

    def sample(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            if self.before_fail is not None:
                self.before_fail()
            raise TelemetryError("synthetic telemetry lost")
        if self.latency:
            time.sleep(self.latency)
        swap = self.swap_sequence.pop(0) if self.swap_sequence else self.swap
        return HostSample(time.monotonic(), 16 * GIB, self.available,
                          self.pressure, 1 if self.pressure else 2, swap,
                          0.0, "fake", "fake", 60.0)


def heartbeat_code(progress, tail="time.sleep(10)", stage="test", ignore_term=False):
    setup = ""
    if ignore_term:
        setup = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    return (f"import json,time,threading,pathlib\n{setup}"
            f"p=pathlib.Path({str(progress)!r})\n"
            "def hb():\n"
            "    while True:\n"
            "        tmp=p.with_suffix('.tmp')\n"
            "        tmp.write_text(json.dumps({'stage':%r,'updated_monotonic':time.monotonic()}))\n"
            "        tmp.replace(p)\n"
            "        time.sleep(0.03)\n" % stage +
            "threading.Thread(target=hb,daemon=True).start()\n" + tail)


def wait_gone(pid, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.03)
    return False


def wait_for_file(path, timeout=2.0):
    """Deterministic sync: the child must publish its PID before telemetry fails."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            return
        time.sleep(0.01)
    raise AssertionError(f"child did not create {path}")


class LimitTests(unittest.TestCase):
    def test_start_below_6gib_rejected(self):
        with self.assertRaises(Exception):
            limits(start_available_bytes=5 * GIB).validate()

    def test_min_below_4gib_rejected(self):
        with self.assertRaises(Exception):
            limits(min_available_bytes=3 * GIB).validate()

    def test_deadline_over_window_rejected(self):
        with self.assertRaises(Exception):
            limits(deadline_s=5.0, task_window_s=4.0).validate()

    def test_nonfinite_and_oversize_rejected(self):
        for kwargs in ({"deadline_s": float("nan")}, {"deadline_s": float("inf")},
                       {"max_owned_rss_bytes": 3 * GIB},
                       {"sample_s": 1.1}, {"max_scratch_bytes": 513 * MIB}):
            with self.assertRaises(Exception):
                limits(**kwargs).validate()

    def test_sample_validation_rejects_stale_future_nan(self):
        now = time.monotonic()
        good = HostSample(now, 16 * GIB, 8 * GIB, True, 1, 0, 0.01, "a", "b", 50.0)
        validate_host_sample(good, now, limits())
        for bad in (
            HostSample(now - 5, 16 * GIB, 8 * GIB, True, 1, 0, 0.01, "a", "b", 50.0),
            HostSample(now + 5, 16 * GIB, 8 * GIB, True, 1, 0, 0.01, "a", "b", 50.0),
            HostSample(now, 16 * GIB, float("nan"), True, 1, 0, 0.01, "a", "b", 50.0),
            HostSample(now, 16 * GIB, 8 * GIB, True, 1, 0, 2.0, "a", "b", 50.0),
        ):
            with self.assertRaises(Exception):
                validate_host_sample(bad, now, limits())


class TelemetryTests(unittest.TestCase):
    def test_real_host_sample_is_finite_and_bounded(self):
        sample = HostTelemetry().sample()
        self.assertTrue(math.isfinite(sample.available_bytes))
        self.assertGreater(sample.available_bytes, 0)
        self.assertLessEqual(sample.latency_s, 0.75)
        validate_host_sample(sample, time.monotonic(), limits())
        self.assertNotEqual(sample.available_source, "memorystatus_level")

    def test_rss_growth_helper(self):
        sup = Supervisor(limits(max_rss_growth_bytes_per_s=10 * MIB), FakeHost())
        now = time.monotonic()
        self.assertTrue(sup._rss_growth_exceeded(
            [(now - 0.5, 10 * MIB), (now - 0.25, 20 * MIB), (now, 40 * MIB)]))
        self.assertFalse(sup._rss_growth_exceeded(
            [(now - 0.5, 10 * MIB), (now - 0.25, 11 * MIB), (now, 12 * MIB)]))


class SupervisorTests(unittest.TestCase):
    def test_owner_stop_checked_before_popen(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            stop.write_text("stop")
            marker = Path(tmp) / "marker"
            sup = Supervisor(limits(), FakeHost())
            r = sup.run([sys.executable, "-c", f"open({str(marker)!r},'w').write('x')"],
                        owner_stop_path=stop, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "blocked")
            self.assertIn("owner_stop_present", r["reason"])
            self.assertIsNone(r["pid"])
            self.assertFalse(marker.exists())

    def test_preflight_blocks_low_available_and_pressure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for host, blocker in ((FakeHost(available=5 * GIB), "start_available_below_6GiB"),
                                  (FakeHost(pressure=False), "host_pressure_not_normal")):
                r = Supervisor(limits(), host).run(
                    [sys.executable, "-c", "raise SystemExit(9)"],
                    log_path=Path(tmp) / "log.jsonl")
                self.assertEqual(r["status"], "blocked")
                self.assertIn(blocker, r["reason"])

    def test_normal_tiny_child_completes_and_heartbeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            sup = Supervisor(limits(deadline_s=3.0), FakeHost())
            r = sup.run([sys.executable, "-c", heartbeat_code(
                progress, "time.sleep(0.15)", "child")],
                progress_path=progress, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "completed", r)
            self.assertGreater(r["samples"], 0)
            self.assertEqual(r["cleanup"]["remaining"], 0)

    def test_exit_during_group_snapshot_preserves_exit_code(self):
        # Force the exact CI race: the loop's first poll saw a live child,
        # then ps sees a zero-RSS zombie before Popen has reaped it.
        for code in (0, 7):
            with self.subTest(exit_code=code), tempfile.TemporaryDirectory() as tmp:
                release = Path(tmp) / "release"

                class ExitDuringSnapshot(GroupTelemetry):
                    def __init__(self):
                        super().__init__()
                        self.calls = 0
                        self.saw_exit = False

                    def snapshot(self, pgid):
                        self.calls += 1
                        if self.calls != 2:
                            return super().snapshot(pgid)
                        release.write_text("exit")
                        end = time.monotonic() + 0.6
                        while time.monotonic() < end:
                            sample = super().snapshot(pgid)
                            if sample.total_rss_bytes == 0:
                                self.saw_exit = True
                                return sample
                            time.sleep(0.005)
                        raise AssertionError("child did not exit during sample")

                telemetry = ExitDuringSnapshot()
                program = ("import pathlib,time,sys\n"
                           f"p=pathlib.Path({str(release)!r})\n"
                           "while not p.exists(): time.sleep(.005)\n"
                           f"sys.exit({code})\n")
                r = Supervisor(limits(deadline_s=3.0), FakeHost(),
                               group_telemetry=telemetry).run(
                    [sys.executable, "-c", program])
                self.assertTrue(telemetry.saw_exit, r)
                self.assertEqual(r["exit_code"], code, r)
                self.assertEqual(r["status"], "completed" if code == 0 else "failed", r)
                self.assertEqual(r["reason"], f"exit_{code}", r)
                self.assertEqual(r["cleanup"]["remaining"], 0, r)

    def test_zero_rss_for_live_child_still_fails_closed(self):
        class MissingDuringSnapshot(GroupTelemetry):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def snapshot(self, pgid):
                self.calls += 1
                if self.calls == 2:
                    return GroupSample(time.monotonic(), (), 0)
                return super().snapshot(pgid)

        r = Supervisor(limits(deadline_s=3.0), FakeHost(),
                       group_telemetry=MissingDuringSnapshot()).run(
            [sys.executable, "-c", "import time; time.sleep(10)"])
        self.assertEqual(r["status"], "terminated", r)
        self.assertEqual(r["reason"], "owned_group_missing", r)
        self.assertEqual(r["cleanup"]["remaining"], 0, r)

    def test_deadline_independent_of_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            sup = Supervisor(limits(deadline_s=0.4), FakeHost())
            r = sup.run([sys.executable, "-c", heartbeat_code(progress)],
                        progress_path=progress, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "deadline")
            self.assertLess(r["elapsed_s"], 2.0)

    def test_stale_and_missing_heartbeat_terminate(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            progress.write_text(json.dumps({"stage": "stale",
                                            "updated_monotonic": time.monotonic() - 10}))
            sup = Supervisor(limits(deadline_s=2.0, heartbeat_timeout_s=0.3), FakeHost())
            r = sup.run([sys.executable, "-c", "import time; time.sleep(10)"],
                        progress_path=progress, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["reason"], "progress_stale")
            missing = Path(tmp) / "missing.json"
            sup = Supervisor(limits(deadline_s=2.0, heartbeat_grace_s=0.05), FakeHost())
            r = sup.run([sys.executable, "-c", "import time; time.sleep(10)"],
                        progress_path=missing, log_path=Path(tmp) / "log2.jsonl")
            self.assertEqual(r["reason"], "progress_missing")

    def test_future_heartbeat_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            progress.write_text(json.dumps({"stage": "future",
                                            "updated_monotonic": time.monotonic() + 10}))
            sup = Supervisor(limits(deadline_s=2.0), FakeHost())
            r = sup.run([sys.executable, "-c", "import time; time.sleep(10)"],
                        progress_path=progress, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["reason"], "progress_timestamp_future")

    def test_term_resistant_child_is_sigkilled(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            marker = Path(tmp) / "pid"
            code = heartbeat_code(progress, "open(%r,'w').write(str(__import__('os').getpid())); time.sleep(20)" % str(marker),
                                  ignore_term=True)
            sup = Supervisor(limits(deadline_s=0.5, grace_s=0.15), FakeHost())
            r = sup.run([sys.executable, "-c", code], progress_path=progress,
                        log_path=Path(tmp) / "log.jsonl")
            pid = int(marker.read_text())
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "deadline")
            self.assertTrue(wait_gone(pid), "TERM-resistant child survived")

    def test_grandchild_survives_leader_then_is_cleaned(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            gpid_file = Path(tmp) / "gpid"
            code = (
                "import subprocess,sys,time,pathlib,json,threading\n"
                f"p=pathlib.Path({str(progress)!r})\n"
                "def hb():\n"
                "  while True:\n"
                "    tmp=p.with_suffix('.tmp')\n"
                "    tmp.write_text(json.dumps({'stage':'x','updated_monotonic':time.monotonic()})); tmp.replace(p); time.sleep(.03)\n"
                "threading.Thread(target=hb,daemon=True).start()\n"
                "g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'])\n"
                f"pathlib.Path({str(gpid_file)!r}).write_text(str(g.pid))\n"
                "time.sleep(0.15)\n")
            sup = Supervisor(limits(deadline_s=3.0), FakeHost())
            r = sup.run([sys.executable, "-c", code], progress_path=progress,
                        log_path=Path(tmp) / "log.jsonl")
            gpid = int(gpid_file.read_text())
            self.assertEqual(r["status"], "completed")
            self.assertTrue(wait_gone(gpid), "grandchild survived normal leader exit")
            self.assertEqual(r["cleanup"]["remaining"], 0)

    def test_telemetry_loss_cleans_owned_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            marker = Path(tmp) / "pid"
            code = heartbeat_code(progress, "open(%r,'w').write(str(__import__('os').getpid())); time.sleep(20)" % str(marker))
            host = FakeHost(fail_after=1,
                            before_fail=lambda: wait_for_file(marker))
            sup = Supervisor(limits(deadline_s=3.0), host)
            r = sup.run([sys.executable, "-c", code], progress_path=progress,
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "telemetry_error")
            self.assertTrue(wait_gone(int(marker.read_text())))

    def test_keyboard_interrupt_cleans_owned_group(self):
        class Interrupting(FakeHost):
            def sample(self):
                self.calls += 1
                if self.calls > 1:
                    wait_for_file(marker)
                    raise KeyboardInterrupt()
                return super().sample()
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            marker = Path(tmp) / "pid"
            code = heartbeat_code(progress, "open(%r,'w').write(str(__import__('os').getpid())); time.sleep(20)" % str(marker))
            sup = Supervisor(limits(deadline_s=3.0), Interrupting())
            with self.assertRaises(KeyboardInterrupt):
                sup.run([sys.executable, "-c", code], progress_path=progress,
                        log_path=Path(tmp) / "log.jsonl")
            self.assertTrue(wait_gone(int(marker.read_text())))

    def test_rss_cap_terminates_64mib_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            code = heartbeat_code(
                progress,
                "x=bytearray(64*1024*1024)\n"
                "for i in range(0,len(x),4096): x[i]=1\n"
                "time.sleep(10)")
            sup = Supervisor(limits(deadline_s=3.0, max_owned_rss_bytes=32 * MIB,
                                    max_rss_growth_bytes_per_s=2 * GIB), FakeHost())
            r = sup.run([sys.executable, "-c", code], progress_path=progress,
                        log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertIn(r["reason"], ("owned_rss_cap", "rss_growth"))

    def test_swap_growth_terminates(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            host = FakeHost(swap_sequence=[0, 3 * GIB])
            sup = Supervisor(limits(deadline_s=2.0, max_swap_growth_bytes=1 * GIB), host)
            r = sup.run([sys.executable, "-c", heartbeat_code(progress)],
                        progress_path=progress, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["status"], "terminated")
            self.assertEqual(r["reason"], "swap_growth")

    def test_output_and_scratch_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            out = Path(tmp) / "out.bin"
            code = heartbeat_code(
                progress,
                f"open({str(out)!r},'wb').write(b'x'*200000); time.sleep(10)")
            sup = Supervisor(limits(deadline_s=2.0, max_output_bytes=4096), FakeHost())
            r = sup.run([sys.executable, "-c", code], progress_path=progress,
                        stdout_path=out, log_path=Path(tmp) / "log.jsonl")
            self.assertEqual(r["reason"], "stdout_cap")
            scratch = Path(tmp) / "scratch"
            scratch.mkdir()
            progress.unlink(missing_ok=True)
            code = heartbeat_code(
                progress,
                f"open({str(scratch/'blob')!r},'wb').write(b'x'*200000); time.sleep(10)")
            sup = Supervisor(limits(deadline_s=2.0, max_scratch_bytes=4096), FakeHost())
            r = sup.run([sys.executable, "-c", code], progress_path=progress,
                        scratch_dir=scratch, log_path=Path(tmp) / "log2.jsonl")
            self.assertEqual(r["reason"], "scratch_cap")

    def test_shell_string_and_metachar_rejected(self):
        sup = Supervisor(limits(), FakeHost())
        for argv in ("echo hi", ["/bin/echo;id"]):
            with self.assertRaises(Exception):
                sup.run(argv)


class ContractTests(unittest.TestCase):
    def test_worker_contract_rejects_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker.py"
            worker.write_text("print('ok')\n")
            digest = __import__("hashlib").sha256(worker.read_bytes()).hexdigest()
            base = dict(task_id="T0063", worker_path=str(worker), worker_sha256=digest)
            validate_worker_contract(WorkerContract(**base))
            for bad in ({"allow_subprocess": True}, {"allow_session_change": True},
                        {"worker_sha256": "0" * 63}):
                with self.assertRaises(Exception):
                    validate_worker_contract(WorkerContract(**{**base, **bad}))

    def test_worker_hash_mismatch_blocks_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker.py"
            worker.write_text("print('ok')\n")
            contract = WorkerContract("T0063", str(worker), "0" * 64)
            with self.assertRaises(Exception):
                Supervisor(limits(), FakeHost()).run_contract(contract)


if __name__ == "__main__":
    unittest.main()
