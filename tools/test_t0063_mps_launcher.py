"""Mocked MPS-contract tests. No torch, MPS, Metal or model is imported/called."""
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

from t0063_mps_launcher import (GIB, MAX_MPS_CAP, MPSContract, MPSContractError,
                                attest_mps, build_env, compute_watermark,
                                evaluate_mps_contract, launch_mps_worker,
                                orchestrate_mps_arms)
from t0063_supervisor import HostSample


class FakeMPS:
    def __init__(self, recommended=8 * GIB, driver=0, current=0, setter=True):
        self.recommended = recommended
        self.driver = driver
        self.current = current
        self.fraction = None
        self.setter = setter

    def recommended_max_memory(self):
        return self.recommended

    def set_per_process_memory_fraction(self, fraction):
        if not self.setter:
            raise AttributeError("unsupported")
        if not (0 < fraction < 1):
            raise ValueError("fraction out of range")
        self.fraction = fraction

    def driver_allocated_memory(self):
        return self.driver

    def current_allocated_memory(self):
        return self.current


class FakeBackends:
    def __init__(self, built=True, available=True):
        self.mps = type("MPSBackend", (), {
            "is_built": lambda self: built,
            "is_available": lambda self: available})()


class FakeTorch:
    def __init__(self, built=True, available=True, **kw):
        self.__version__ = "fake-0"
        self.backends = FakeBackends(built=built, available=available)
        self.mps = FakeMPS(**kw)


def contract(**kw):
    values = dict(
        task_id="T0063", issue="#201", owner_authorization="owner-T0063",
        owner_approved=True, device="mps", model_family="splot-mtp",
        checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64,
        dataset_sha256="c" * 64, panel_id="heldout-9", panel_domains=9,
        batch=1, seq_len=128, steps=8, vocab=32768, seed=42,
        cap_bytes=4 * GIB, recommended_max_working_set_bytes=8 * GIB,
        watermark_ratio=0.5, low_watermark_ratio=0.4,
        cpu_max_rss_bytes=2 * GIB, start_available_bytes=6 * GIB,
        min_available_bytes=4 * GIB, arms=1, arm_wall_s=60.0,
        validation_reserve_s=30.0, checkpoint_reserve_s=20.0,
        cleanup_reserve_s=10.0, window_s=300.0)
    values.update(kw)
    return MPSContract(**values)


def host(available=10 * GIB, pressure=True, swap=0):
    return HostSample(0.0, 16 * GIB, available, pressure, 1, swap, 0.0,
                      "fake", "fake", 60.0)


class ContractTests(unittest.TestCase):
    def test_watermark_is_computed_from_recommended_working_set(self):
        self.assertAlmostEqual(compute_watermark(4 * GIB, 8 * GIB), 0.5)
        with self.assertRaises(Exception):
            compute_watermark(4 * GIB, 4 * GIB)
        with self.assertRaises(Exception):
            compute_watermark(0, 8 * GIB)

    def test_valid_contract_allowed_statically(self):
        decision = evaluate_mps_contract(contract(), host())
        self.assertTrue(decision["allowed"], decision)
        self.assertEqual(decision["combined_reserved_bytes"], 6 * GIB)

    def test_invalid_contracts_block(self):
        for bad in ({"owner_approved": False}, {"panel_domains": 7},
                    {"cap_bytes": MAX_MPS_CAP + 1, "watermark_ratio": 0.5},
                    {"watermark_ratio": 0.4}, {"fallback_cpu": True},
                    {"unlimited_allocator": True}, {"fresh_child_per_arm": False},
                    {"seq_len": 512}, {"steps": 32}, {"batch": 2},
                    {"arms": 2, "arm_wall_s": 200.0}):
            decision = evaluate_mps_contract(contract(**bad), host())
            self.assertFalse(decision["allowed"], bad)

    def test_host_gates_block(self):
        self.assertFalse(evaluate_mps_contract(contract(), host(available=5 * GIB))["allowed"])
        self.assertFalse(evaluate_mps_contract(contract(), host(pressure=False))["allowed"])

    def test_env_set_before_import_and_fallback_disabled(self):
        seen = {}
        c = contract()
        def loader():
            seen.update(os.environ)
            return FakeTorch()
        old = dict(os.environ)
        try:
            result = launch_mps_worker(c, lambda t, a: {"ok": True}, host_sample=host(),
                                       base_env={"PYTORCH_ENABLE_MPS_FALLBACK": "0"},
                                       torch_loader=loader)
        finally:
            os.environ.clear(); os.environ.update(old)
        self.assertEqual(result["status"], "completed")
        self.assertAlmostEqual(float(seen["PYTORCH_MPS_HIGH_WATERMARK_RATIO"]), 0.5)
        self.assertEqual(seen["PYTORCH_ENABLE_MPS_FALLBACK"], "0")
        self.assertEqual(result["attestation"]["per_process_fraction"], 0.5)

    def test_fallback_env_rejected(self):
        with self.assertRaises(Exception):
            build_env(contract(), {"PYTORCH_ENABLE_MPS_FALLBACK": "1"})

    def test_mismatch_and_unsupported_allocator_denied_before_worker(self):
        called = []
        def worker(t, a):
            called.append(True)
            return {}
        for fake in (FakeTorch(recommended=12 * GIB),
                     FakeTorch(setter=False),
                     FakeTorch(driver=5 * GIB),
                     FakeTorch(built=False),
                     FakeTorch(available=False)):
            with self.assertRaises(Exception):
                launch_mps_worker(contract(), worker, host_sample=host(),
                                  base_env={}, torch_loader=lambda fake=fake: fake)
        self.assertEqual(called, [])

    def test_invalid_contract_does_not_import_torch(self):
        imported = []
        def loader():
            imported.append(True)
            return FakeTorch()
        result = launch_mps_worker(contract(owner_approved=False), lambda t, a: {},
                                   host_sample=host(), torch_loader=loader)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(imported, [])

    def test_worker_exception_propagates_after_attestation(self):
        def boom(t, a):
            raise RuntimeError("worker failed")
        with self.assertRaises(RuntimeError):
            launch_mps_worker(contract(), boom, host_sample=host(),
                              base_env={}, torch_loader=lambda: FakeTorch())

    def test_fresh_torch_per_arm(self):
        made = []
        def factory(index):
            fake = FakeTorch()
            made.append(fake)
            return fake
        result = orchestrate_mps_arms(contract(arms=2, window_s=400.0),
                                      lambda t, a: {"arm": id(t)},
                                      host_sample=host(), torch_loader_factory=factory)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(made), 2)
        self.assertIsNot(made[0], made[1])
        self.assertEqual(len(result["arms"]), 2)

    def test_attestation_records_effective_cap(self):
        c = contract(cap_bytes=3 * GIB, recommended_max_working_set_bytes=9 * GIB,
                     watermark_ratio=compute_watermark(3 * GIB, 9 * GIB),
                     low_watermark_ratio=0.2)
        env = build_env(c, {})
        att = attest_mps(FakeTorch(recommended=9 * GIB), c, env)
        self.assertEqual(att["cap_bytes"], 3 * GIB)
        self.assertAlmostEqual(att["per_process_fraction"], 1 / 3)
        self.assertEqual(att["fallback_env"], "0")


if __name__ == "__main__":
    unittest.main()
