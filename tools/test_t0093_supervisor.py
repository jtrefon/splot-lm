"""Focused tests for the T0093 independent supervisor (no torch/MPS needed)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from t0093_supervisor import (ProgressError, ProgressMonitor, TelemetryError,
                              baseline, evaluate_sample, parse_swapusage,
                              parse_vm_stat, terminate_group,
                              verify_pin_manifest)

MIB = 1024 ** 2
GIB = 1024 ** 3


def telemetry(**overrides):
    value = {
        "available_bytes": 8 * GIB,
        "page_size": 16384,
        "pageouts": 100,
        "swapouts": 100,
        "swap_total_bytes": 4 * GIB,
        "swap_used_bytes": 1 * GIB,
        "swap_free_bytes": 3 * GIB,
        "swap_used_fraction": 0.25,
        "memorystatus_level": 60,
        "memorystatus_vm_pressure_level": 1,
    }
    value.update(overrides)
    return value


def limits(**overrides):
    value = {
        "reserve_bytes": 3 * GIB,
        "admission_available_bytes": 6 * GIB,
        "min_memorystatus": 25,
        "preflight_swap_used_bytes": 1 * GIB,
        "max_swap_growth_bytes": 1 * GIB,
        "max_swap_used_bytes": 0,
        "max_rss_bytes": 4 * GIB,
        "max_footprint_mb": 6000,
        "mps_cap_bytes": 5 * GIB,
        "cache_cap_bytes": 2 * GIB,
        "max_pageout_bytes_s": 8 * MIB,
        "max_swapout_bytes_s": 8 * MIB,
        "pageout_window_s": 30.0,
    }
    value.update(overrides)
    return value


class SwapTests(unittest.TestCase):
    def test_parse_swapusage_units(self):
        value = parse_swapusage(
            "vm.swapusage: total = 4096.00M  used = 2794.94M  "
            "free = 1301.06M  (encrypted)")
        self.assertEqual(value["total_bytes"], 4096 * MIB)
        self.assertEqual(value["used_bytes"], round(2794.94 * MIB))
        self.assertEqual(value["free_bytes"], round(1301.06 * MIB))
        self.assertAlmostEqual(value["used_fraction"], 2794.94 / 4096)

    def test_parse_swapusage_kilobytes_and_gigabytes(self):
        value = parse_swapusage(
            "total = 1.5G  used = 512K  free = 1536.00M")
        self.assertEqual(value["total_bytes"], round(1.5 * GIB))
        self.assertEqual(value["used_bytes"], 512 * 1024)

    def test_parse_swapusage_valid_zero(self):
        value = parse_swapusage("total = 0.00M  used = 0.00M  free = 0.00M")
        self.assertEqual(value["total_bytes"], 0)
        self.assertEqual(value["used_fraction"], 0.0)

    def test_parse_swapusage_rejects_bad_input(self):
        for text in ("", "used = 1M free = 1M",
                     "total = 4M used = 1M free = 1M",
                     "total = -1M used = 0M free = 0M",
                     "total = 4M used = 1M"):
            with self.assertRaises(TelemetryError):
                parse_swapusage(text)


class VmStatTests(unittest.TestCase):
    TEXT = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 100.\nPages inactive: 200.\n"
            "Pages speculative: 50.\nPages purgeable: 10.\n"
            "Pageouts: 1000.\nSwapouts: 2000.\n")

    def test_parse(self):
        value = parse_vm_stat(self.TEXT)
        self.assertEqual(value["page_size"], 16384)
        self.assertEqual(value["available_bytes"], 350 * 16384)
        self.assertEqual(value["pageouts"], 1000)
        self.assertEqual(value["swapouts"], 2000)
        self.assertEqual(value["purgeable_pages"], 10)

    def test_missing_field_fails_closed(self):
        text = self.TEXT.replace("Pageouts: 1000.\n", "")
        with self.assertRaises(TelemetryError):
            parse_vm_stat(text)

    def test_negative_counter_fails_closed(self):
        text = self.TEXT.replace("Pageouts: 1000.", "Pageouts: -1.")
        with self.assertRaises(TelemetryError):
            parse_vm_stat(text)

    def test_missing_header_fails_closed(self):
        with self.assertRaises(TelemetryError):
            parse_vm_stat("Pages free: 1.\nPages inactive: 1.\n"
                          "Pages speculative: 1.\nPageouts: 1.\n"
                          "Swapouts: 1.\n")


class ProgressTests(unittest.TestCase):
    def payload(self, seq, done=1, stage="prefill", run_id="run", pid=7):
        return {"run_id": run_id, "pid": pid, "heartbeat_seq": seq,
                "stage": stage, "done": done, "total": 10, "rung": 4096}

    def test_monotonic_sequence_and_progress(self):
        monitor = ProgressMonitor("run", 0.0)
        self.assertEqual(
            monitor.update(self.payload(1), 1.0, {7}), ("prefill", 4096, 1, 10))
        self.assertEqual(
            monitor.update(self.payload(2, done=2), 2.0, {7}),
            ("prefill", 4096, 2, 10))
        self.assertIsNone(monitor.violation(
            3.0, startup_timeout=10, heartbeat_timeout=5,
            progress_timeout=5))

    def test_unchanged_file_accepted_but_changed_payload_rejected(self):
        monitor = ProgressMonitor("run", 0.0)
        monitor.update(self.payload(1), 1.0, {7})
        # A re-read of the same atomic file is normal and does not reset the
        # watchdog.
        self.assertEqual(monitor.update(self.payload(1), 2.0, {7}),
                         ("prefill", 4096, 1, 10))
        with self.assertRaises(ProgressError):
            monitor.update(self.payload(1, done=2), 3.0, {7})
        with self.assertRaises(ProgressError):
            monitor.update(self.payload(0), 4.0, {7})

    def test_foreign_run_or_pid_rejected(self):
        monitor = ProgressMonitor("run", 0.0)
        with self.assertRaises(ProgressError):
            monitor.update(self.payload(1, run_id="other"), 1.0, {7})
        with self.assertRaises(ProgressError):
            monitor.update(self.payload(1, pid=9), 1.0, {7})

    def test_missing_initial_heartbeat_is_bounded(self):
        monitor = ProgressMonitor("run", 0.0)
        self.assertIsNone(monitor.violation(
            1.0, startup_timeout=5, heartbeat_timeout=5, progress_timeout=5))
        self.assertEqual(monitor.violation(
            6.0, startup_timeout=5, heartbeat_timeout=5,
            progress_timeout=5), "no initial worker heartbeat")

    def test_sequence_advance_does_not_reset_progress_stall(self):
        monitor = ProgressMonitor("run", 0.0)
        monitor.update(self.payload(1, done=1), 1.0, {7})
        monitor.update(self.payload(2, done=1), 2.0, {7})
        monitor.update(self.payload(3, done=1), 9.0, {7})
        self.assertEqual(monitor.violation(
            10.0, startup_timeout=5, heartbeat_timeout=5,
            progress_timeout=4), "worker progress stalled")
        # A real progress change clears the stall.
        monitor.update(self.payload(4, done=2), 11.0, {7})
        self.assertIsNone(monitor.violation(
            12.0, startup_timeout=5, heartbeat_timeout=5,
            progress_timeout=4))

    def test_heartbeat_stale(self):
        monitor = ProgressMonitor("run", 0.0)
        monitor.update(self.payload(1), 1.0, {7})
        self.assertEqual(monitor.violation(
            7.0, startup_timeout=5, heartbeat_timeout=5,
            progress_timeout=100), "worker heartbeat stale")


class PolicyTests(unittest.TestCase):
    def sample(self, **overrides):
        value = {"t": 10.0, "telemetry": telemetry(), "rss_bytes": 1 * GIB,
                 "mps_driver_bytes": 1 * GIB, "cache_bytes": 1 * GIB}
        value.update(overrides)
        return value

    def test_clean_sample(self):
        history = []
        self.assertEqual(evaluate_sample(self.sample(), limits(), history), [])

    def test_in_run_reserve_does_not_double_count_envelope(self):
        # Admission was envelope + reserve; once running, the envelope has
        # already been spent and only the reserve remains as the hard floor.
        history = []
        self.assertEqual(evaluate_sample(
            self.sample(telemetry=telemetry(available_bytes=4 * GIB)),
            limits(), history), [])
        self.assertIn("available host memory below reserve",
                      evaluate_sample(self.sample(
                          telemetry=telemetry(available_bytes=2 * GIB)),
                          limits(), history))

    def test_missing_telemetry_fails_closed(self):
        history = []
        self.assertEqual(evaluate_sample(
            self.sample(telemetry=None), limits(), history),
            ["host telemetry unavailable"])

    def test_reserve_pressure_and_caps(self):
        history = []
        violations = evaluate_sample(self.sample(
            telemetry=telemetry(available_bytes=1 * GIB,
                                memorystatus_level=10,
                                memorystatus_vm_pressure_level=2,
                                swap_used_bytes=3 * GIB),
            rss_bytes=9 * GIB, mps_driver_bytes=9 * GIB,
            cache_bytes=9 * GIB), limits(), history)
        self.assertIn("available host memory below reserve", violations)
        self.assertIn("memory pressure level below floor", violations)
        self.assertIn("macOS memory pressure is not normal", violations)
        self.assertIn("swap usage growth above cap", violations)
        self.assertIn("process-group RSS above cap", violations)
        self.assertIn("MPS driver memory above cap", violations)
        self.assertIn("cache bytes above cap", violations)

    def test_owner_stop(self):
        history = []
        self.assertIn("owner stop requested", evaluate_sample(
            self.sample(owner_stop=True), limits(), history))

    def test_top_footprint_cap_and_missing_footprint(self):
        history = []
        self.assertIn("process footprint above cap", evaluate_sample(
            self.sample(footprint_checked=True, footprint_mb=7000),
            limits(), history))
        self.assertIn("process footprint telemetry unavailable",
                      evaluate_sample(
                          self.sample(footprint_checked=True,
                                      footprint_mb=None),
                          limits(), history))

    def test_sustained_pageout_rate(self):
        history = [(0.0, 100, 0)]
        sample = self.sample(t=31.0, telemetry=telemetry(pageouts=100 + 20000))
        violations = evaluate_sample(sample, limits(), history)
        self.assertIn("sustained pageout rate above cap", violations)
        self.assertGreater(sample["pageout_rate_bytes_s"], 8 * MIB)

    def test_sustained_swapout_rate(self):
        history = [(0.0, 0, 100)]
        sample = self.sample(t=31.0, telemetry=telemetry(swapouts=100 + 20000))
        violations = evaluate_sample(sample, limits(), history)
        self.assertIn("sustained swapout rate above cap", violations)

    def test_baseline_stable(self):
        # Mock host telemetry so the contract is testable on Linux CI too.
        with patch("t0093_supervisor.read_telemetry",
                   return_value=telemetry()):
            value = baseline(0.2, 0.05,
                             limits(admission_available_bytes=0))
        self.assertIn("available_min_bytes", value)
        self.assertIn("swap_growth_bytes", value)


class PinTests(unittest.TestCase):
    def test_manifest_roundtrip_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("alpha")
            digest = hashlib.sha256(b"alpha").hexdigest()
            manifest = root / "pin.json"
            manifest.write_text(json.dumps({"files": {"a.txt": digest}}))
            self.assertEqual(verify_pin_manifest(manifest, root),
                             {"a.txt": digest})
            (root / "a.txt").write_text("changed")
            with self.assertRaises(TelemetryError):
                verify_pin_manifest(manifest, root)

    def test_manifest_rejects_missing_and_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "pin.json"
            manifest.write_text(json.dumps({"files": {"missing": "0" * 64}}))
            with self.assertRaises(TelemetryError):
                verify_pin_manifest(manifest, root)
            manifest.write_text(json.dumps({"files": {"../x": "0" * 64}}))
            with self.assertRaises(TelemetryError):
                verify_pin_manifest(manifest, root)


class ProcessGroupTests(unittest.TestCase):
    def test_owned_group_and_child_termination(self):
        script = (
            "import subprocess,sys,time\n"
            "subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
            "time.sleep(60)\n")
        process = subprocess.Popen([sys.executable, "-c", script],
                                   start_new_session=True)
        try:
            time.sleep(0.5)
            from t0093_supervisor import read_process_group
            group = read_process_group(process.pid, process.pid)
            self.assertGreaterEqual(len(group["pids"]), 2)
            self.assertGreater(group["rss_bytes"], 0)
            result = terminate_group(process.pid, grace=2.0)
            self.assertTrue(result["exited"])
            process.wait(timeout=5)
            time.sleep(0.3)
            after = read_process_group(process.pid)
            self.assertFalse(after["alive"])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == "__main__":
    unittest.main(verbosity=2)
