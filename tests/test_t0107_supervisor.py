"""T0107 Stage A process-tree supervisor safety tests."""
import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import t0107_supervisor as sup

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tools/t0107_fixture_worker.py"


def host_sample(**overrides):
    now = time.time()
    sample = {
        "schema": sup.TELEMETRY_SCHEMA, "ts": now, "utc": sup.utc(now),
        "memory_level_pct": 60, "total_memory_bytes": 16 * sup.GIB,
        "available_memory_bytes": 6 * sup.GIB,
        "available_memory_method": "vm_stat free+inactive+speculative",
        "page_size_bytes": 16384, "vm_stat_fields": {},
        "swap_used_bytes": 2 * sup.GIB, "disk_free_bytes": 90 * sup.GIB,
        "sources": ["test"],
    }
    sample.update(overrides)
    return sample


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_and_nan_telemetry_fail_closed(self):
        policy = sup.SafetyPolicy()
        sample = host_sample()
        missing = dict(sample)
        missing.pop("memory_level_pct")
        self.assertTrue(sup.validate_host_sample(missing, policy=policy))
        self.assertEqual(
            sup.host_stop_reason(missing, 0, policy, now=sample["ts"]),
            "missing_host_telemetry")
        nan_sample = host_sample(swap_used_bytes=float("nan"))
        self.assertIn("invalid:swap_used_bytes",
                      sup.validate_host_sample(nan_sample, policy=policy))
        self.assertEqual(
            sup.host_stop_reason(nan_sample, 0, policy, now=sample["ts"]),
            "invalid_host_telemetry")
        stale = host_sample(ts=time.time() - 100)
        self.assertIn("stale_host_telemetry",
                      sup.validate_host_sample(stale, policy=policy))
        self.assertEqual(
            sup.host_stop_reason(stale, 0, policy, now=time.time()),
            "stale_host_telemetry")
        admission = sup.evaluate_admission(nan_sample, policy,
                                           now=sample["ts"])
        self.assertFalse(admission["admitted"])
        self.assertIn("invalid:swap_used_bytes", admission["reasons"])
        low = host_sample(available_memory_bytes=100)
        admission_low = sup.evaluate_admission(low, policy,
                                               now=low["ts"])
        self.assertFalse(admission_low["admitted"])
        self.assertIn("available_memory_below_cap_plus_reserve",
                      admission_low["reasons"])

    def test_cap_breach_and_swap_growth(self):
        policy = sup.SafetyPolicy()
        sample = host_sample()
        self.assertEqual(
            sup.host_stop_reason(sample, sample["swap_used_bytes"],
                                 policy, now=sample["ts"]),
            None)
        grown = host_sample(swap_used_bytes=sample["swap_used_bytes"]
                            + policy.max_swap_growth_bytes + 1)
        self.assertEqual(
            sup.host_stop_reason(grown, sample["swap_used_bytes"], policy,
                                 now=grown["ts"]),
            "swap_growth")
        tree = {"aggregate_rss_bytes": policy.cap_aggregate_rss_bytes + 1,
                "max_process_rss_bytes": 1}
        self.assertEqual(sup.process_stop_reason(tree, policy),
                         "aggregate_rss_cap")
        tree = {"aggregate_rss_bytes": 1,
                "max_process_rss_bytes": policy.cap_process_rss_bytes + 1}
        self.assertEqual(sup.process_stop_reason(tree, policy),
                         "process_rss_cap")

    def test_heartbeat_and_handshake_validation(self):
        policy = sup.SafetyPolicy(heartbeat_timeout_s=1.0,
                                  handshake_timeout_s=1.0)
        work = self.root / "run"
        work.mkdir()
        path = work / "heartbeat.json"
        now = 1000.0
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now, policy)[1],
            "missing_heartbeat")
        path.write_text("{not json")
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now, policy)[1],
            "invalid_heartbeat")
        path.write_text('{"run_id":"r1","sequence":0,"timestamp":NaN}')
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now, policy)[1],
            "invalid_heartbeat")
        good = {"schema": sup.HEARTBEAT_SCHEMA, "run_id": "r1",
                "sequence": 0, "timestamp": now - 0.1, "stage": "x",
                "rows": 0}
        path.write_text(json.dumps(good))
        record, error = sup.validate_heartbeat(path, "r1", now, policy)
        self.assertIsNone(error)
        self.assertEqual(record["sequence"], 0)
        self.assertEqual(
            sup.validate_heartbeat(path, "other", now, policy)[1],
            "stale_heartbeat_run_id")
        stale = dict(good, timestamp=now - 10)
        path.write_text(json.dumps(stale))
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now, policy)[1],
            "stale_heartbeat")
        future = dict(good, timestamp=now + 10)
        path.write_text(json.dumps(future))
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now, policy)[1],
            "future_heartbeat_timestamp")
        # Same content is not advancement, but only fails after the timeout.
        path.write_text(json.dumps(good))
        same, err = sup.validate_heartbeat(path, "r1", now, policy,
                                           previous=good)
        self.assertIsNone(err)
        self.assertEqual(same["sequence"], 0)
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now + 2.0, policy,
                                   previous=good)[1],
            "stale_heartbeat")
        next_ok = dict(good, sequence=1, timestamp=now)
        path.write_text(json.dumps(dict(good, sequence=1, timestamp=now)))
        self.assertIsNone(sup.validate_heartbeat(path, "r1", now, policy,
                                                 previous=good)[1])
        # Timestamp advances but sequence does not: fail closed.
        path.write_text(json.dumps(dict(good, timestamp=now + 0.05)))
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now + 0.1, policy,
                                   previous=good)[1],
            "heartbeat_sequence_not_advancing")
        # Sequence advances but timestamp does not: fail closed.
        path.write_text(json.dumps(dict(good, sequence=2)))
        self.assertEqual(
            sup.validate_heartbeat(path, "r1", now, policy,
                                   previous=next_ok)[1],
            "heartbeat_timestamp_not_advancing")
        # Handshake freshness/run_id/pid checks.
        handshake = work / "handshake.json"
        sup.write_handshake(work, "r1", pid=123, now=now)
        self.assertIsNotNone(sup.validate_handshake(
            handshake, "r1", 123, now, policy)[0])
        self.assertEqual(
            sup.validate_handshake(handshake, "other", 123, now, policy)[1],
            "stale_handshake_run_id")
        self.assertEqual(
            sup.validate_handshake(handshake, "r1", 999, now, policy)[1],
            "wrong_handshake_pid")
        self.assertEqual(
            sup.validate_handshake(handshake, "r1", 123, now + 5, policy)[1],
            "stale_handshake_timestamp")

    def test_pid_reuse_and_orphan_identity(self):
        tree = sup.ProcessTree(100, "A")
        first = [
            {"pid": 100, "ppid": 1, "pgid": 100, "sess": 100,
             "rss_bytes": 1000, "start_id": "A", "state": "S"},
            {"pid": 101, "ppid": 100, "pgid": 100, "sess": 100,
             "rss_bytes": 2000, "start_id": "C", "state": "S"},
        ]
        report = tree.update(first)
        self.assertEqual(report["owned_count"], 2)
        self.assertEqual(report["aggregate_rss_bytes"], 3000)
        self.assertEqual(report["peak_rss_by_process"]["100:A"], 1000)
        # Root exits; child becomes orphan and remains owned by identity.
        report = tree.update([first[1]])
        self.assertEqual(report["owned_count"], 1)
        self.assertEqual(report["orphan_identities"], ["101:C"])
        self.assertFalse(report["root_present"])
        # PID 100 is reused by an unrelated process with a new start identity;
        # it must not be adopted as owned even if it sits in its own group.
        reused = [
            first[1],
            {"pid": 100, "ppid": 1, "pgid": 100, "sess": 100,
             "rss_bytes": 9000, "start_id": "B", "state": "S"},
            {"pid": 102, "ppid": 100, "pgid": 100, "sess": 100,
             "rss_bytes": 4000, "start_id": "D", "state": "S"},
        ]
        report = tree.update(reused)
        identities = {item["identity"] for item in report["owned"]}
        self.assertIn("101:C", identities)
        self.assertNotIn("100:B", identities)
        self.assertNotIn("102:D", identities)
        self.assertEqual(report["aggregate_rss_bytes"], 2000)
        self.assertTrue(report["pid_reuse_events"])
        # Zombie rows are not live owned work.
        zombie = [dict(first[1], state="Z", rss_bytes=0)]
        report = tree.update(zombie)
        self.assertEqual(report["owned_count"], 0)
        self.assertEqual(report["aggregate_rss_bytes"], 0)

    def test_mocked_termination_only_owned_verified_identities(self):
        tree = sup.ProcessTree(100, "A")
        child = {"pid": 101, "ppid": 100, "pgid": 100, "sess": 100,
                 "rss_bytes": 2000, "start_id": "C", "state": "S"}
        tree.update([
            {"pid": 100, "ppid": 1, "pgid": 100, "sess": 100,
             "rss_bytes": 1000, "start_id": "A", "state": "S"}, child])
        signals = []
        state = {"alive": True}

        unrelated = {"pid": 999, "ppid": 1, "pgid": 999, "sess": 999,
                     "rss_bytes": 1, "start_id": "U", "state": "S"}

        def snapshotter():
            return [child] if state["alive"] else [unrelated]

        def signal_fn(pid, sig):
            signals.append((pid, sig))
            if sig == signal.SIGKILL:
                state["alive"] = False

        report = sup.terminate_owned(
            tree, snapshotter, deadline_grace_s=0.0,
            signal_fn=signal_fn, sleep_fn=lambda _: None,
            clock=lambda: 0.0)
        self.assertIn(101, [pid for pid, _ in signals])
        self.assertEqual(report["owned_remaining"], [])
        self.assertEqual(report["kill_scope"], "verified_owned_identities")

    def _run_fixture(self, mode, extra=None, duration=0.5,
                     heartbeat_timeout=1.0, handshake_timeout=1.0,
                     grace=0.3, deadline_seconds=10.0):
        work = self.root / mode
        command = [sys.executable, str(FIXTURE), "--mode", mode,
                   "--duration", str(duration), "--interval", "0.02"]
        if extra:
            command.extend(extra)
        policy = sup.SafetyPolicy(
            heartbeat_timeout_s=heartbeat_timeout,
            handshake_timeout_s=handshake_timeout,
            sample_interval_s=0.02, grace_s=grace,
            cap_aggregate_rss_bytes=256 * sup.MIB,
            cap_process_rss_bytes=128 * sup.MIB)
        code, summary = sup.supervise_command(
            command, work, time.time() + deadline_seconds,
            label=mode, policy=policy)
        return code, summary, work

    def test_actual_rapid_child_and_nested_worker_complete(self):
        code, summary, work = self._run_fixture("rapid", duration=0.05)
        self.assertEqual(code, 0, summary)
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["handshake_seen"])
        self.assertTrue(summary["heartbeat_seen"])
        code, summary, work = self._run_fixture(
            "complete", extra=["--nested"], duration=0.8)
        self.assertEqual(code, 0, summary)
        self.assertEqual(summary["status"], "complete")
        rows = [json.loads(line) for line in
                (work / "telemetry.jsonl").read_text().splitlines()
                if line.strip()]
        max_owned = max((row.get("process_tree") or {}).get("owned_count", 0)
                        for row in rows)
        self.assertGreaterEqual(max_owned, 3)
        self.assertGreater(summary["max_aggregate_rss_bytes"], 0)
        self.assertGreater(summary["max_process_rss_bytes"], 0)
        self.assertEqual(summary["automatic_restart"], False)

    def test_actual_stale_heartbeat_stops(self):
        code, summary, work = self._run_fixture(
            "stale", duration=5, heartbeat_timeout=0.25, grace=0.2)
        self.assertEqual(code, 2, summary)
        self.assertEqual(summary["status"], "blocked")
        self.assertIn(summary["stop_reason"],
                      ("stale_heartbeat", "heartbeat_watchdog_timeout"))
        self.assertIsNotNone(summary["worker_exit_code"])

    def test_actual_orphan_is_detected_and_terminated(self):
        code, summary, work = self._run_fixture(
            "orphan", duration=0.1, heartbeat_timeout=1.0, grace=0.5)
        self.assertEqual(code, 2, summary)
        self.assertEqual(summary["status"], "blocked")
        self.assertIn(summary["stop_reason"],
                      ("orphan_after_parent_exit", "orphan_detected"))
        self.assertGreaterEqual(summary["orphans_detected"], 1)
        run_dir = work / ("run-" + summary["run_id"])
        pid_path = run_dir / "orphan-pid.txt"
        self.assertTrue(pid_path.is_file())
        orphan_pid = int(pid_path.read_text().strip())
        time.sleep(0.1)
        with self.assertRaises(ProcessLookupError):
            os.kill(orphan_pid, 0)
        self.assertEqual((summary.get("termination") or {}).get(
            "owned_remaining"), [])
        self.assertEqual((summary.get("termination") or {}).get(
            "kill_scope"), "verified_owned_identities")

    def test_sanitize_log_and_absent_machine_locator_defaults(self):
        text = sup.sanitize_text("path /Users/private/x /private/var/y",
                                 "/Users/private/x")
        self.assertNotIn("/Users/", text)
        self.assertNotIn("/private/", text)
        for name in ("tools/t0107_supervisor.py", "tools/t0107_eval.py",
                     "tools/t0107_mtp.py", "tools/t0106_b_arm_driver.py",
                     "tools/t0106_b_driver.py", "tools/t0106_finalize.py"):
            content = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("/Users/jack", content)
            self.assertNotIn("splot-lm-local", content)


if __name__ == "__main__":
    unittest.main()
