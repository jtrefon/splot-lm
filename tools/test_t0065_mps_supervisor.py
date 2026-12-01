"""T0065 tests: fresh subprocess wiring, live gates and progress caps. No torch."""
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path

from t0063_mps_launcher import GIB, MPSContract, compute_watermark
from t0063_supervisor import HostSample
from t0065_mps_supervisor import (T0065Error, T0065Launch, MPSProgressGuard,
                                  probe_recommended, run_supervised,
                                  smoke_limits, validate_launch,
                                  with_recommended)

MIB = 1024 ** 2


def contract(**kw):
    values = dict(
        task_id="T0065", issue="#206", owner_authorization="owner-T0065",
        owner_approved=True, device="mps", model_family="splot-mtp",
        checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64,
        dataset_sha256="c" * 64, panel_id="synthetic-9", panel_domains=9,
        batch=1, seq_len=128, steps=4, vocab=256, seed=42,
        cap_bytes=1 * GIB, recommended_max_working_set_bytes=8 * GIB,
        watermark_ratio=compute_watermark(1 * GIB, 8 * GIB),
        low_watermark_ratio=0.05, cpu_max_rss_bytes=2 * GIB,
        start_available_bytes=6 * GIB, min_available_bytes=4 * GIB,
        arms=1, arm_wall_s=60.0, validation_reserve_s=30.0,
        checkpoint_reserve_s=20.0, cleanup_reserve_s=10.0, window_s=180.0)
    values.update(kw)
    return MPSContract(**values)


class FakeHost:
    def __init__(self, available=10 * GIB, pressure=True, swap=0):
        self.available = available
        self.pressure = pressure
        self.swap = swap

    def sample(self):
        return HostSample(time.monotonic(), 16 * GIB, self.available,
                          self.pressure, 1 if self.pressure else 2, self.swap,
                          0.0, "fake", "fake", 60.0)


FAKE_WORKER = r'''import argparse,json,pathlib,sys,time
p=argparse.ArgumentParser()
p.add_argument("--mode"); p.add_argument("--contract"); p.add_argument("--progress")
p.add_argument("--attestation"); p.add_argument("--result")
a=p.parse_args()
def w(path,obj):
    q=pathlib.Path(path); t=q.with_suffix(q.suffix+".tmp")
    t.write_text(json.dumps(obj)); t.replace(q)
def hb(stage,**kw):
    d={"stage":stage,"updated_monotonic":time.monotonic()}; d.update(kw); w(a.progress,d)
c=json.loads(pathlib.Path(a.contract).read_text())
hb("start",rss_bytes=1000000)
if a.mode=="probe":
    w(a.attestation,{"torch_version":"fake","recommended_max_working_set_bytes":8*1024**3,"high_watermark_ratio":0.05})
    w(a.result,{"status":"completed","recommended_max_working_set_bytes":8*1024**3,"torch_version":"fake"})
    hb("probe_done",rss_bytes=1000000)
    sys.exit(0)
att={"torch_version":"fake","recommended_max_working_set_bytes":c["recommended_max_working_set_bytes"],"high_watermark_ratio":c["watermark_ratio"],"low_watermark_ratio":c["low_watermark_ratio"],"driver_allocated_memory":0,"current_allocated_memory":0,"rss_bytes":1000000}
w(a.attestation,att)
hb("step_1",mps_driver=0,mps_current=0,rss_bytes=1000000)
res={"status":"completed","steps":4,"seq_len":128,"parameter_count":1000,"losses":[1.0,0.9,0.8,0.7],"validation_loss":0.6,"checkpoint_sha256":"d"*64,"driver_allocated_memory":0,"current_allocated_memory":0,"rss_bytes":1000000}
w(a.result,res)
hb("completed",mps_driver=0,mps_current=0,rss_bytes=1000000)
'''


def make_launch(tmp, **contract_kw):
    worker = Path(tmp) / "worker.py"
    worker.write_text(FAKE_WORKER)
    digest = hashlib.sha256(worker.read_bytes()).hexdigest()
    return T0065Launch(task_id="T0065", issue="#206",
                       owner_authorization="owner-T0065",
                       worker_path=str(worker), worker_sha256=digest,
                       synthetic_fixture_sha256="e" * 64,
                       contract=contract(**contract_kw), execute=True)


class ContractTests(unittest.TestCase):
    def test_t0065_caps_and_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ({"cap_bytes": 2 * GIB,
                         "watermark_ratio": compute_watermark(2 * GIB, 8 * GIB)},
                        {"cpu_max_rss_bytes": 3 * GIB},
                        {"window_s": 181.0},
                        {"arms": 2}):
                with self.assertRaises(Exception):
                    validate_launch(make_launch(tmp, **bad))

    def test_worker_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            launch = make_launch(tmp)
            bad = T0065Launch(**{**asdict(launch), "worker_sha256": "0" * 64})
            with self.assertRaises(Exception):
                validate_launch(bad)

    def test_with_recommended_recomputes_watermark(self):
        c = contract()
        updated = with_recommended(c, 16 * GIB)
        self.assertAlmostEqual(updated.watermark_ratio, 1 / 16)
        with self.assertRaises(Exception):
            with_recommended(c, 512 * MIB)

    def test_progress_guard_rejects_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            path.write_text(json.dumps({"stage": "step_1", "updated_monotonic": time.monotonic(),
                                        "mps_driver": 2 * GIB, "mps_current": 0,
                                        "rss_bytes": 1 * MIB}))
            guard = MPSProgressGuard(smoke_limits(), 1 * GIB, telemetry=FakeHost())
            ok, reason, stage = guard._heartbeat(path, time.monotonic())
            self.assertFalse(ok)
            self.assertEqual(reason, "mps_driver_cap")
            self.assertEqual(stage, "step_1")


class SubprocessTests(unittest.TestCase):
    def test_blocked_preflight_does_not_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            launch = make_launch(tmp)
            result = run_supervised(launch, out, host_telemetry=FakeHost(available=3 * GIB))
            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["launched"])

    def test_actual_fresh_subprocess_and_result_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            launch = make_launch(tmp)
            result = run_supervised(launch, out, host_telemetry=FakeHost())
            self.assertEqual(result["status"], "completed", result)
            self.assertTrue(result["launched"])
            self.assertIsNotNone(result["supervisor"]["pid"])
            self.assertEqual(result["supervisor"]["cleanup"]["remaining"], 0)
            self.assertTrue((out / "contract.json").is_file())
            self.assertTrue((out / "supervisor.jsonl").is_file())

    def test_probe_reads_recommended_before_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker.py"
            worker.write_text(FAKE_WORKER)
            digest = hashlib.sha256(worker.read_bytes()).hexdigest()
            out = Path(tmp) / "probe"
            result = probe_recommended(str(worker), digest, 1 * GIB, out,
                                       host_telemetry=FakeHost(), execute=True)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(result["recommended_max_working_set_bytes"], 8 * GIB)

    def test_execute_false_blocks_without_popen(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            launch = make_launch(tmp)
            result = run_supervised(launch, out, host_telemetry=FakeHost(),
                                    execute=False)
            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["launched"])


if __name__ == "__main__":
    unittest.main()
