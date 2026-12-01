"""T0063 future MPS launch wrapper. Default BLOCKED; no torch import in tests.

This module encodes the reviewed preconditions for a later, separately authorised
MPS qualification.  Importing it does not import torch and does not allocate
anything.  ``evaluate_mps_contract`` is fail-closed: a valid static contract is
only permission to prepare a launch, never permission to execute one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2
MAX_MPS_CAP = 4 * GIB
MAX_CPU_RSS = 2 * GIB
MIN_START_AVAILABLE = 6 * GIB
MIN_RUN_AVAILABLE = 4 * GIB
HEX = set("0123456789abcdef")


class MPSContractError(ValueError):
    pass


def _num(value, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise MPSContractError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise MPSContractError(f"{name} must be finite")
    return value


def _hash(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - HEX:
        raise MPSContractError(f"{name} must be a 64-character hex digest")


def compute_watermark(cap_bytes: int, recommended_max_working_set_bytes: int) -> float:
    cap = _num(cap_bytes, "cap_bytes")
    recommended = _num(recommended_max_working_set_bytes, "recommended_max_working_set_bytes")
    if recommended <= 0:
        raise MPSContractError("recommended max working set must be positive")
    ratio = cap / recommended
    if not (0 < ratio < 1):
        raise MPSContractError("high watermark must be strictly between 0 and 1")
    return ratio


@dataclass(frozen=True)
class MPSContract:
    task_id: str
    issue: str
    owner_authorization: str
    owner_approved: bool
    device: str
    model_family: str
    checkpoint_sha256: str
    tokenizer_sha256: str
    dataset_sha256: str
    panel_id: str
    panel_domains: int
    batch: int
    seq_len: int
    steps: int
    vocab: int
    seed: int
    cap_bytes: int
    recommended_max_working_set_bytes: int
    watermark_ratio: float
    low_watermark_ratio: float
    cpu_max_rss_bytes: int
    start_available_bytes: int
    min_available_bytes: int
    arms: int
    arm_wall_s: float
    validation_reserve_s: float
    checkpoint_reserve_s: float
    cleanup_reserve_s: float
    window_s: float
    fresh_child_per_arm: bool = True
    fallback_cpu: bool = False
    unlimited_allocator: bool = False
    allow_subprocess: bool = False
    allow_session_change: bool = False

    def validate(self) -> None:
        if not self.task_id.startswith("T") or not self.issue or not self.owner_authorization:
            raise MPSContractError("task/issue/owner authorisation identity missing")
        if not self.owner_approved:
            raise MPSContractError("owner approval missing")
        if self.device != "mps":
            raise MPSContractError("device must be mps")
        if not self.model_family:
            raise MPSContractError("model family missing")
        for name in ("checkpoint_sha256", "tokenizer_sha256", "dataset_sha256"):
            _hash(getattr(self, name), name)
        if not self.panel_id or int(self.panel_domains) < 8:
            raise MPSContractError("panel identity or >=8 domains missing")
        if int(self.batch) != 1:
            raise MPSContractError("bounded smoke requires batch=1")
        if int(self.seq_len) not in (128, 256):
            raise MPSContractError("bounded smoke requires seq_len 128 or 256")
        if not (4 <= int(self.steps) <= 16):
            raise MPSContractError("bounded smoke requires 4..16 steps")
        if int(self.vocab) <= 0 or int(self.seed) < 0:
            raise MPSContractError("vocab/seed invalid")
        cap = _num(self.cap_bytes, "cap_bytes")
        if not (0 < cap <= MAX_MPS_CAP):
            raise MPSContractError("MPS cap must be in (0,4 GiB]")
        recommended = _num(self.recommended_max_working_set_bytes,
                           "recommended_max_working_set_bytes")
        if recommended <= 0:
            raise MPSContractError("recommended max working set missing")
        expected = compute_watermark(cap, recommended)
        if abs(_num(self.watermark_ratio, "watermark_ratio") - expected) > 1e-9:
            raise MPSContractError("watermark does not match cap/recommended working set")
        low = _num(self.low_watermark_ratio, "low_watermark_ratio")
        if not (0 < low < expected):
            raise MPSContractError("low watermark must be positive and below high watermark")
        if not (0 < int(self.cpu_max_rss_bytes) <= MAX_CPU_RSS):
            raise MPSContractError("CPU RSS cap must be in (0,2 GiB]")
        if int(self.start_available_bytes) < MIN_START_AVAILABLE:
            raise MPSContractError("start available must be >=6 GiB")
        if int(self.min_available_bytes) < MIN_RUN_AVAILABLE:
            raise MPSContractError("run available must be >=4 GiB")
        if int(self.arms) < 1:
            raise MPSContractError("at least one arm required")
        if not self.fresh_child_per_arm:
            raise MPSContractError("fresh child per arm required")
        if self.fallback_cpu or self.unlimited_allocator:
            raise MPSContractError("CPU fallback and unlimited allocator are forbidden")
        if self.allow_subprocess or self.allow_session_change:
            raise MPSContractError("worker escape/session changes are forbidden")
        arm = _num(self.arm_wall_s, "arm_wall_s")
        validation = _num(self.validation_reserve_s, "validation_reserve_s")
        checkpoint = _num(self.checkpoint_reserve_s, "checkpoint_reserve_s")
        cleanup = _num(self.cleanup_reserve_s, "cleanup_reserve_s")
        window = _num(self.window_s, "window_s")
        if min(arm, validation, checkpoint, cleanup, window) <= 0:
            raise MPSContractError("budget values must be positive")
        prospective = int(self.arms) * arm + validation + checkpoint + cleanup
        if prospective > window:
            raise MPSContractError("prospective all-arm budget exceeds window")
        if window > 3600:
            raise MPSContractError("window exceeds 1 hour")


def evaluate_mps_contract(contract: MPSContract, host_sample=None) -> dict:
    blockers = []
    try:
        contract.validate()
    except MPSContractError as exc:
        return {"allowed": False, "blockers": [f"contract:{exc}"], "contract": asdict(contract)}
    if host_sample is not None:
        if host_sample.available_bytes < contract.start_available_bytes:
            blockers.append("start_available_below_contract")
        if host_sample.available_bytes < contract.min_available_bytes:
            blockers.append("run_available_below_contract")
        if not host_sample.pressure_normal:
            blockers.append("host_pressure_not_normal")
        if host_sample.swap_used_bytes > 3 * GIB:
            blockers.append("swap_above_limit")
    combined = contract.cap_bytes + contract.cpu_max_rss_bytes
    if combined > 6 * GIB:
        blockers.append("combined_cpu_mps_footprint_above_6GiB")
    return {"allowed": not blockers, "blockers": blockers,
            "contract": asdict(contract), "combined_reserved_bytes": combined}


def build_env(contract: MPSContract, base=None) -> dict:
    """Build the allocator environment before any torch import."""
    contract.validate()
    env = dict(os.environ if base is None else base)
    fallback = env.get("PYTORCH_ENABLE_MPS_FALLBACK", "0").lower()
    if fallback not in ("0", "false", ""):
        raise MPSContractError("PYTORCH_ENABLE_MPS_FALLBACK must be disabled")
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = format(contract.watermark_ratio, ".17g")
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = format(contract.low_watermark_ratio, ".17g")
    # Not a torch variable; the child records it and attests the real cap.
    env["SPLOT_MPS_CAP_BYTES"] = str(int(contract.cap_bytes))
    env["SPLOT_MPS_RECOMMENDED_BYTES"] = str(int(contract.recommended_max_working_set_bytes))
    return env


def _load_torch(loader):
    if loader is not None:
        return loader()
    import importlib
    return importlib.import_module("torch")


def attest_mps(torch_module, contract: MPSContract, env: dict) -> dict:
    """Child-side attestation after import and before model allocation."""
    version = str(getattr(torch_module, "__version__", "unknown"))
    backends = getattr(torch_module, "backends", None)
    mps_backend = getattr(backends, "mps", None)
    if mps_backend is None or not getattr(mps_backend, "is_built", lambda: False)():
        raise MPSContractError("torch MPS backend not built")
    if not getattr(mps_backend, "is_available", lambda: False)():
        raise MPSContractError("torch MPS backend unavailable")
    mps = getattr(torch_module, "mps", None)
    if mps is None:
        raise MPSContractError("torch.mps missing")
    recommended = int(getattr(mps, "recommended_max_memory", lambda: 0)())
    if recommended <= 0:
        raise MPSContractError("recommended_max_memory unavailable")
    if recommended != contract.recommended_max_working_set_bytes:
        raise MPSContractError("recommended max working set mismatch")
    expected = compute_watermark(contract.cap_bytes, recommended)
    if abs(float(env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"]) - expected) > 1e-9:
        raise MPSContractError("effective environment watermark mismatch")
    setter = getattr(mps, "set_per_process_memory_fraction", None)
    if not callable(setter):
        raise MPSContractError("set_per_process_memory_fraction unsupported; fail closed")
    fraction = contract.cap_bytes / recommended
    setter(fraction)
    driver = int(getattr(mps, "driver_allocated_memory", lambda: 0)())
    current = int(getattr(mps, "current_allocated_memory", lambda: 0)())
    if driver < 0 or current < 0:
        raise MPSContractError("negative MPS allocation telemetry")
    if driver > contract.cap_bytes or current > contract.cap_bytes:
        raise MPSContractError("MPS allocation exceeds declared cap")
    if env.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise MPSContractError("MPS fallback environment not disabled")
    return {
        "torch_version": version,
        "mps_built": True,
        "mps_available": True,
        "recommended_max_working_set_bytes": recommended,
        "high_watermark_ratio": expected,
        "low_watermark_ratio": contract.low_watermark_ratio,
        "per_process_fraction": fraction,
        "driver_allocated_memory": driver,
        "current_allocated_memory": current,
        "fallback_env": env.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "cap_bytes": contract.cap_bytes,
    }


def launch_mps_worker(contract: MPSContract, worker, *, host_sample=None,
                      base_env=None, torch_loader=None) -> dict:
    """Validate -> set env -> import -> attest -> call worker. No torch by default."""
    decision = evaluate_mps_contract(contract, host_sample)
    if not decision["allowed"]:
        return {"status": "blocked", "decision": decision, "attestation": None}
    env = build_env(contract, base_env)
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        torch_module = _load_torch(torch_loader)
        attestation = attest_mps(torch_module, contract, env)
        result = worker(torch_module, attestation)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return {"status": "completed", "decision": decision,
            "attestation": attestation, "worker_result": result}


def orchestrate_mps_arms(contract: MPSContract, worker, *, host_sample=None,
                         torch_loader_factory=None) -> dict:
    """One fresh validated launch per arm; no shared torch module or state."""
    decision = evaluate_mps_contract(contract, host_sample)
    if not decision["allowed"]:
        return {"status": "blocked", "decision": decision, "arms": []}
    arms = []
    for index in range(contract.arms):
        loader = (lambda: torch_loader_factory(index)) if torch_loader_factory else None
        arms.append(launch_mps_worker(contract, worker, host_sample=host_sample,
                                      torch_loader=loader))
        if arms[-1]["status"] != "completed":
            return {"status": "stopped", "decision": decision, "arms": arms}
    return {"status": "completed", "decision": decision, "arms": arms}


def child_main(argv=None):
    parser = argparse.ArgumentParser(description="future bounded MPS child")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--attestation", type=Path, required=True)
    parser.add_argument("--worker-module", required=True)
    args = parser.parse_args(argv)
    data = json.loads(args.contract.read_text())
    contract = MPSContract(**data)
    decision = evaluate_mps_contract(contract)
    if not decision["allowed"]:
        print(json.dumps({"status": "blocked", "decision": decision}, sort_keys=True))
        return 2
    env = build_env(contract)
    os.environ.update(env)
    torch_module = _load_torch(None)
    attestation = attest_mps(torch_module, contract, env)
    args.attestation.write_text(json.dumps(attestation, indent=2, sort_keys=True) + "\n")
    # A reviewed worker module is imported only after attestation.
    import importlib
    module = importlib.import_module(args.worker_module)
    module.run(torch_module, contract, attestation)
    return 0


if __name__ == "__main__":
    raise SystemExit(child_main())
