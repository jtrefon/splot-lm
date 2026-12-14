"""T0107/002 adversarial dismissal regressions for supervisor fail-open paths.

These deterministic mocked tests reproduce the #355 review findings without
sending signals to unrelated processes or applying memory/swap stress.
"""
from __future__ import annotations

import json
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import t0107_supervisor as sup


def row(pid, start_id, *, ppid=1, pgid=None, sess=None, rss=1024, state="S"):
    return {
        "pid": int(pid), "ppid": int(ppid),
        "pgid": int(pid if pgid is None else pgid),
        "sess": int(pid if sess is None else sess),
        "rss_bytes": int(rss), "start_id": str(start_id), "state": state,
    }


def unrelated(pid=900, start_id="U"):
    return row(pid, start_id, ppid=1, pgid=pid, sess=pid, rss=1)


def host_sample(ts, *, swap=2 * sup.GIB, available=6 * sup.GIB,
                disk=90 * sup.GIB, level=60, **extra):
    sample = {
        "schema": sup.TELEMETRY_SCHEMA, "ts": float(ts), "utc": sup.utc(ts),
        "memory_level_pct": level, "total_memory_bytes": 16 * sup.GIB,
        "available_memory_bytes": available,
        "available_memory_method": "mock_fixture",
        "page_size_bytes": 4096, "vm_stat_fields": {},
        "swap_used_bytes": swap, "disk_free_bytes": disk,
        "sources": ["mock"],
    }
    sample.update(extra)
    return sample


class FakeClock:
    def __init__(self, start=1000.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)


class FakeProc:
    def __init__(self, pid=500):
        self.pid = pid
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake-proc", timeout)
        return self.returncode

    def terminate(self):
        self.terminated = True
        if self.returncode is None:
            self.returncode = -signal.SIGTERM

    def kill(self):
        self.killed = True
        if self.returncode is None:
            self.returncode = -signal.SIGKILL


class FakePopenFactory:
    def __init__(self, clock, pid=500):
        self.clock = clock
        self.pid = pid
        self.calls = 0
        self.proc = None
        self.work = None
        self.run_id = None

    def __call__(self, command, cwd=None, env=None, stdout=None, stderr=None,
                 start_new_session=False):
        self.calls += 1
        self.proc = FakeProc(self.pid)
        self.work = Path(env["SPLOT_T0107_WORK"])
        self.work.mkdir(parents=True, exist_ok=True)
        self.run_id = env["SPLOT_T0107_RUN_ID"]
        sup.write_handshake(self.work, self.run_id, pid=self.pid,
                            now=self.clock.t)
        sup.write_heartbeat(self.work, self.run_id, 0, now=self.clock.t)
        return self.proc


def policy(**overrides):
    values = {
        "cap_aggregate_rss_bytes": 256 * sup.MIB,
        "cap_process_rss_bytes": 128 * sup.MIB,
        "min_memory_level_pct": 30,
        "reserve_memory_bytes": 1024 * sup.MIB,
        "min_disk_free_bytes": 20 * 1000 ** 3,
        "max_swap_growth_bytes": 512 * sup.MIB,
        "heartbeat_timeout_s": 0.4,
        "handshake_timeout_s": 0.4,
        "host_telemetry_max_age_s": 5.0,
        "max_clock_skew_s": 5.0,
        "sample_interval_s": 0.05,
        "grace_s": 0.05,
    }
    values.update(overrides)
    return sup.SafetyPolicy(**values)


class SupervisorRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _alive_snapshotter(self, proc, extra=None):
        def snapshot():
            if proc.poll() is None:
                rows = [row(proc.pid, "ROOT", ppid=1, pgid=proc.pid,
                            sess=proc.pid, rss=2048)]
                if extra:
                    rows.extend(extra)
                return rows
            return [unrelated()]
        return snapshot

    def test_reverification_exception_or_empty_snapshot_never_signals(self):
        for mode in ("raise", "empty"):
            with self.subTest(mode=mode):
                tree = sup.ProcessTree(100, "A")
                root = row(100, "A", ppid=1, pgid=100, sess=100)
                child = row(101, "C", ppid=100, pgid=100, sess=100)
                scripted = [
                    [root, child],
                    [root, child],
                ]
                calls = {"n": 0}
                supplied = {"n": 0}
                signals = []

                def snapshotter():
                    calls["n"] += 1
                    if calls["n"] <= len(scripted):
                        return scripted[calls["n"] - 1]
                    if mode == "raise":
                        raise RuntimeError("independent verification failed")
                    return []

                def signal_fn(pid, sig):
                    signals.append((pid, sig))
                    supplied["n"] += 1

                report = sup.terminate_owned(
                    tree, snapshotter, deadline_grace_s=0.0,
                    kill_grace_s=0.0, signal_fn=signal_fn,
                    sleep_fn=lambda _: None, clock=lambda: 0.0)
                self.assertEqual(signals, [])
                self.assertTrue(report.get("cleanup_unknown"))
                self.assertTrue(report.get("owned_remaining"))

    def test_independent_identity_recheck_immediately_before_each_signal(self):
        tree = sup.ProcessTree(100, "A")
        root = row(100, "A", ppid=1, pgid=100, sess=100)
        child = row(101, "C", ppid=100, pgid=100, sess=100)
        replies = {
            1: [root, child],
            2: [root, child],
            3: [root, child],
            4: [unrelated(101, "C2")],
        }
        state = {"n": 0}
        signals = []

        def snapshotter():
            state["n"] += 1
            return replies.get(state["n"], [unrelated()])

        def signal_fn(pid, sig):
            signals.append((pid, sig))

        report = sup.terminate_owned(
            tree, snapshotter, deadline_grace_s=0.0, kill_grace_s=0.0,
            signal_fn=signal_fn, sleep_fn=lambda _: None,
            clock=lambda: 0.0)
        signaled_pids = [pid for pid, _ in signals]
        self.assertIn(100, signaled_pids)
        self.assertNotIn(101, signaled_pids)
        self.assertNotIn("101:C", report.get("term_signaled", []))
        self.assertTrue(report.get("skipped_pid_reuse"))

    def test_missing_heartbeat_after_first_valid_stops_at_watchdog_timeout(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)
        host_calls = {"n": 0}

        def host_sampler(now):
            host_calls["n"] += 1
            return host_sample(now)

        signals = []

        def signal_fn(pid, sig):
            signals.append((pid, sig))
            if fake.proc.poll() is None:
                fake.proc.returncode = -int(sig)

        deleted = {"done": False}

        def sleep_fn(dt):
            clock.advance(dt)
            if not deleted["done"] and clock.t >= 1000.05:
                path = fake.work / "heartbeat.json"
                path.unlink(missing_ok=True)
                deleted["done"] = True

        def snapshotter():
            proc = fake.proc
            if proc.poll() is None:
                return [row(proc.pid, "ROOT", ppid=1, pgid=proc.pid,
                            sess=proc.pid, rss=2048)]
            return [unrelated()]

        work = self.root / "missing_heartbeat"
        code, summary = sup.supervise_command(
            ["fake-worker"], work, 1005.0, label="missing-heartbeat",
            policy=policy(heartbeat_timeout_s=0.4),
            host_sampler=host_sampler, snapshotter=snapshotter,
            clock=clock, sleep_fn=sleep_fn, popen=fake,
            signal_fn=signal_fn)
        self.assertEqual(code, 2)
        self.assertEqual(summary["status"], "blocked")
        self.assertIn(summary["stop_reason"], (
            "missing_heartbeat_timeout", "heartbeat_watchdog_timeout",
            "stale_heartbeat"))
        self.assertLess(clock.t, 1001.0)
        self.assertTrue(signals)

    def test_resumed_heartbeat_advancement_prevents_false_timeout(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)
        state = {"deleted": False, "seq": 0, "last_write": 1000.0}
        signals = []

        def signal_fn(pid, sig):
            signals.append((pid, sig))
            if fake.proc.poll() is None:
                fake.proc.returncode = -int(sig)

        def host_sampler(now):
            return host_sample(now)

        def snapshotter():
            proc = fake.proc
            if proc.poll() is None:
                return [row(proc.pid, "ROOT", ppid=1, pgid=proc.pid,
                            sess=proc.pid, rss=2048)]
            return [unrelated()]

        def sleep_fn(dt):
            clock.advance(dt)
            path = fake.work / "heartbeat.json"
            if 1000.10 <= clock.t < 1000.25 and not state["deleted"]:
                path.unlink(missing_ok=True)
                state["deleted"] = True
            elif 1000.25 <= clock.t < 1000.60:
                if clock.t - state["last_write"] >= 0.04:
                    state["seq"] += 1
                    sup.write_heartbeat(fake.work, fake.run_id, state["seq"],
                                        now=clock.t)
                    state["last_write"] = clock.t
            if clock.t >= 1000.60 and fake.proc.poll() is None:
                fake.proc.returncode = 0

        work = self.root / "resume_heartbeat"
        code, summary = sup.supervise_command(
            ["fake-worker"], work, 1005.0, label="resume-heartbeat",
            policy=policy(heartbeat_timeout_s=0.5), host_sampler=host_sampler,
            snapshotter=snapshotter, clock=clock, sleep_fn=sleep_fn,
            popen=fake, signal_fn=signal_fn)
        self.assertEqual(code, 0, summary)
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["heartbeat_seen"])
        self.assertFalse(signals)

    def test_final_process_snapshot_error_never_reports_complete(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)
        calls = {"n": 0}

        def snapshotter():
            calls["n"] += 1
            if calls["n"] >= 5:
                raise sup.TelemetryError("final process snapshot failed")
            if fake.proc.poll() is None:
                return [row(fake.proc.pid, "ROOT", ppid=1,
                            pgid=fake.proc.pid, sess=fake.proc.pid)]
            return [unrelated()]

        def sleep_fn(dt):
            clock.advance(dt)
            if fake.proc.poll() is None:
                fake.proc.returncode = 0

        work = self.root / "final_snapshot"
        code, summary = sup.supervise_command(
            ["fake-worker"], work, 1005.0, label="final-snapshot",
            policy=policy(), host_sampler=lambda now: host_sample(now),
            snapshotter=snapshotter, clock=clock, sleep_fn=sleep_fn,
            popen=fake, signal_fn=lambda pid, sig: None)
        self.assertEqual(code, 2, summary)
        self.assertEqual(summary["status"], "blocked")
        self.assertIsNotNone(summary["stop_reason"])

    def test_final_host_telemetry_must_pass_all_checks(self):
        variants = {
            "nan": lambda ts: host_sample(ts, available=float("nan")),
            "stale": lambda ts: host_sample(ts - 100.0),
            "low_memory": lambda ts: host_sample(ts, level=5),
            "low_reserve": lambda ts: host_sample(
                ts, available=policy().reserve_memory_bytes - 1),
            "swap_growth": lambda ts: host_sample(
                ts, swap=2 * sup.GIB + policy().max_swap_growth_bytes + 1),
            "low_disk": lambda ts: host_sample(
                ts, disk=policy().min_disk_free_bytes - 1),
        }
        for name, make_invalid in variants.items():
            with self.subTest(variant=name):
                clock = FakeClock(1000.0)
                fake = FakePopenFactory(clock)
                host_calls = {"n": 0}

                def host_sampler(now):
                    host_calls["n"] += 1
                    if host_calls["n"] >= 4:
                        return make_invalid(now)
                    return host_sample(now)

                def snapshotter():
                    if fake.proc.poll() is None:
                        return [row(fake.proc.pid, "ROOT", ppid=1,
                                    pgid=fake.proc.pid,
                                    sess=fake.proc.pid)]
                    return [unrelated()]

                def sleep_fn(dt):
                    clock.advance(dt)
                    if fake.proc.poll() is None:
                        fake.proc.returncode = 0

                work = self.root / ("final_host_" + name)
                code, summary = sup.supervise_command(
                    ["fake-worker"], work, 1005.0, label="final-host-" + name,
                    policy=policy(), host_sampler=host_sampler,
                    snapshotter=snapshotter, clock=clock,
                    sleep_fn=sleep_fn, popen=fake,
                    signal_fn=lambda pid, sig: None)
                self.assertEqual(code, 2, summary)
                self.assertEqual(summary["status"], "blocked")
                self.assertIsNotNone(summary["stop_reason"])

    def test_unseen_reparented_session_child_is_detected(self):
        tree = sup.ProcessTree(100, "A")
        init = row(1, "I", ppid=0, pgid=1, sess=1)
        root = row(100, "A", ppid=1, pgid=100, sess=100)
        first = tree.update([init, root])
        self.assertEqual(first["owned_count"], 1)
        reparented = row(103, "C", ppid=1, pgid=100, sess=100)
        report = tree.update([init, root, reparented])
        identities = {item["identity"] for item in report["owned"]}
        self.assertIn("103:C", identities)
        self.assertEqual(report["owned_count"], 2)
        self.assertIn("103:C", report["orphan_identities"])

    def test_leader_reuse_and_unseen_session_member_are_explicit_unknown(self):
        tree = sup.ProcessTree(100, "A")
        init = row(1, "I", ppid=0, pgid=1, sess=1)
        root = row(100, "A", ppid=1, pgid=100, sess=100)
        child = row(101, "C", ppid=100, pgid=100, sess=100)
        tree.update([init, root, child])
        reused_leader = row(100, "B", ppid=1, pgid=100, sess=100)
        unseen = row(104, "D", ppid=1, pgid=100, sess=100)
        report = tree.update([init, reused_leader, child, unseen])
        identities = {item["identity"] for item in report["owned"]}
        self.assertNotIn("100:B", identities)
        self.assertIn("101:C", identities)
        self.assertIn("unknown_session_members", report)
        self.assertIn("104:D", report["unknown_session_members"])
        self.assertNotIn("104:D", identities)

    def test_polling_limits_are_explicit_not_absolute_containment(self):
        tree = sup.ProcessTree(100, "A")
        init = row(1, "I", ppid=0, pgid=1, sess=1)
        root = row(100, "A", ppid=1, pgid=100, sess=100)
        tree.update([init, root])
        # A transient child born/exited entirely between snapshots cannot be
        # observed by polling; no claim of absolute prevention is permitted.
        report = tree.update([init, root])
        limits = report.get("polling_limits")
        self.assertIsInstance(limits, dict)
        self.assertFalse(limits["transient_between_samples_observable"])
        self.assertFalse(limits["absolute_prevention_claimed"])

    def test_startup_identity_failure_reports_explicit_unresolved_cleanup(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)

        def snapshotter():
            raise sup.TelemetryError("process snapshot unavailable")

        work = self.root / "startup_identity"
        code, summary = sup.supervise_command(
            ["fake-worker"], work, 1005.0, label="startup-identity",
            policy=policy(), host_sampler=lambda now: host_sample(now),
            snapshotter=snapshotter, clock=clock,
            sleep_fn=lambda dt: clock.advance(dt), popen=fake,
            signal_fn=lambda pid, sig: None)
        self.assertEqual(code, 2)
        self.assertEqual(summary["status"], "blocked")
        self.assertEqual(summary["stop_reason"], "process_identity_unavailable")
        self.assertTrue(summary["spawned"])
        termination = summary.get("termination") or {}
        self.assertTrue(termination.get("cleanup_unknown"))
        self.assertTrue(termination.get("owned_remaining"))
        self.assertNotEqual(termination.get("cleanup_status"), "complete")
        self.assertTrue(fake.proc.terminated or fake.proc.killed or
                        fake.proc.poll() is not None)

    def test_deadline_expired_before_spawn_does_not_spawn(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)
        work = self.root / "expired_before_spawn"
        code, summary = sup.supervise_command(
            ["fake-worker"], work, 999.0, label="expired",
            policy=policy(), host_sampler=lambda now: host_sample(now),
            snapshotter=lambda: (_ for _ in ()).throw(
                AssertionError("must not snapshot after expiry")),
            clock=clock, sleep_fn=lambda dt: clock.advance(dt), popen=fake,
            signal_fn=lambda pid, sig: None)
        self.assertEqual(code, 2)
        self.assertEqual(fake.calls, 0)
        self.assertEqual(summary["status"], "blocked")
        self.assertEqual(summary["stop_reason"], "deadline_before_spawn")
        self.assertFalse(summary["spawned"])

    def test_logging_exception_still_cleans_up_and_writes_blocked_summary(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)
        signals = []

        def signal_fn(pid, sig):
            signals.append((pid, sig))
            if fake.proc.poll() is None:
                fake.proc.returncode = -int(sig)

        def snapshotter():
            if fake.proc.poll() is None:
                return [row(fake.proc.pid, "ROOT", ppid=1,
                            pgid=fake.proc.pid, sess=fake.proc.pid)]
            return [unrelated()]

        def sleep_fn(dt):
            clock.advance(dt)

        work = self.root / "logging_exception"
        with mock.patch.object(sup, "append_jsonl_atomic",
                               side_effect=OSError("disk full")):
            code, summary = sup.supervise_command(
                ["fake-worker"], work, 1005.0, label="logging-exception",
                policy=policy(), host_sampler=lambda now: host_sample(now),
                snapshotter=snapshotter, clock=clock, sleep_fn=sleep_fn,
                popen=fake, signal_fn=signal_fn)
        self.assertEqual(code, 2)
        self.assertEqual(summary["status"], "blocked")
        self.assertEqual(summary["stop_reason"], "supervisor_exception")
        self.assertTrue(signals)
        self.assertTrue((work / "supervisor.json").is_file())

    def test_sampling_exception_cleanup_reports_unknown(self):
        clock = FakeClock(1000.0)
        fake = FakePopenFactory(clock)
        calls = {"n": 0}

        def snapshotter():
            calls["n"] += 1
            if calls["n"] == 1:
                return [row(fake.proc.pid, "ROOT", ppid=1,
                            pgid=fake.proc.pid, sess=fake.proc.pid)]
            raise sup.TelemetryError("snapshot failed")

        work = self.root / "sampling_exception"
        code, summary = sup.supervise_command(
            ["fake-worker"], work, 1005.0, label="sampling-exception",
            policy=policy(), host_sampler=lambda now: host_sample(now),
            snapshotter=snapshotter, clock=clock,
            sleep_fn=lambda dt: clock.advance(dt), popen=fake,
            signal_fn=lambda pid, sig: None)
        self.assertEqual(code, 2)
        self.assertEqual(summary["status"], "blocked")
        termination = summary.get("termination") or {}
        self.assertTrue(termination.get("cleanup_unknown"))
        self.assertTrue(termination.get("owned_remaining"))


if __name__ == "__main__":
    unittest.main()
