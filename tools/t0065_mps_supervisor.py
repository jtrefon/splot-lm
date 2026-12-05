"""T0065 parent: bind T0063 supervisor to a fresh, hash-pinned MPS worker.

The parent never imports torch. It performs live host preflight, writes a
hash-pinned child contract, launches one fresh process through the hardened
supervisor, and validates the child's attestation/result. Probe mode reads the
installed recommended working set before the smoke contract is built.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from t0063_mps_launcher import (GIB, MIB, MPSContract, build_env,
                                compute_watermark, evaluate_mps_contract)
from t0063_supervisor import (GroupTelemetry, HostTelemetry, Limits, Supervisor,
                              WorkerContract)

MAX_T0065_CAP = 1 * GIB
MAX_T0065_CPU_RSS = 2 * GIB
MAX_T0065_COMBINED = 3 * GIB
MAX_T0065_WINDOW = 180.0


class T0065Error(ValueError):
    pass


def _hex(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - set("0123456789abcdef"):
        raise T0065Error(f"{name} must be a 64-character hex digest")


def smoke_limits(deadline_s=170.0) -> Limits:
    return Limits(deadline_s=deadline_s, task_window_s=180.0, sample_s=0.25,
                  max_owned_rss_bytes=MAX_T0065_CPU_RSS,
                  min_available_bytes=4 * GIB, start_available_bytes=6 * GIB,
                  max_swap_used_bytes=3 * GIB, max_swap_growth_bytes=512 * MIB,
                  heartbeat_timeout_s=1.0, heartbeat_grace_s=2.0, grace_s=2.0,
                  max_output_bytes=1 * MIB, max_log_bytes=4 * MIB,
                  max_scratch_bytes=512 * MIB)


@dataclass(frozen=True)
class T0065Launch:
    task_id: str
    issue: str
    owner_authorization: str
    worker_path: str
    worker_sha256: str
    synthetic_fixture_sha256: str
    contract: MPSContract
    execute: bool = False


def validate_launch(launch: T0065Launch) -> None:
    launch.contract.validate()
    if not launch.task_id.startswith("T") or not launch.issue or not launch.owner_authorization:
        raise T0065Error("task/issue/owner authorization missing")
    _hex(launch.worker_sha256, "worker_sha256")
    _hex(launch.synthetic_fixture_sha256, "synthetic_fixture_sha256")
    if not Path(launch.worker_path).is_file():
        raise T0065Error("worker path missing")
    if hashlib.sha256(Path(launch.worker_path).read_bytes()).hexdigest() != launch.worker_sha256:
        raise T0065Error("worker hash mismatch")
    c = launch.contract
    if c.cap_bytes > MAX_T0065_CAP:
        raise T0065Error("T0065 MPS cap may not exceed 1 GiB")
    if c.cpu_max_rss_bytes > MAX_T0065_CPU_RSS:
        raise T0065Error("T0065 CPU RSS may not exceed 2 GiB")
    if c.cap_bytes + c.cpu_max_rss_bytes > MAX_T0065_COMBINED:
        raise T0065Error("combined declared footprint may not exceed 3 GiB")
    if c.arms != 1 or not c.fresh_child_per_arm:
        raise T0065Error("exactly one fresh child is required")
    if c.start_available_bytes < 6 * GIB or c.min_available_bytes < 4 * GIB:
        raise T0065Error("host gates may not be lowered")
    if c.window_s > MAX_T0065_WINDOW:
        raise T0065Error("T0065 smoke window may not exceed 180 s")
    prospective = c.arm_wall_s + c.validation_reserve_s + c.checkpoint_reserve_s + c.cleanup_reserve_s
    if prospective > c.window_s:
        raise T0065Error("smoke budget exceeds 180 s window")


class MPSProgressGuard(Supervisor):
    """Supervisor that also validates child MPS telemetry in the heartbeat."""

    def __init__(self, limits, cap_bytes, *, device="mps", **kwargs):
        super().__init__(limits, **kwargs)
        self.cap_bytes = int(cap_bytes)
        if device not in ("cpu", "mps"):
            raise ValueError("device must be cpu or mps")
        self.device = device

    def _heartbeat_state(self, path, now, expected_pid=None):
        ok, reason, stage, progress = super()._heartbeat_state(
            path, now, expected_pid=expected_pid)
        if not ok:
            return ok, reason, stage, progress
        if self.device != "mps":
            return True, None, stage, progress
        if self.limits.completion_driven:
            if stage != "benchmark":
                return True, None, stage, progress
        elif stage in (None, "start", "probe_done"):
            return True, None, stage, progress
        try:
            payload = json.loads(Path(path).read_text())
        except Exception:
            return False, "progress_invalid", stage, progress
        if payload.get("mps_error") is not None:
            return False, "mps_sample_error", stage, progress
        for key, limit in (("mps_driver", self.cap_bytes),
                           ("mps_current", self.cap_bytes),
                           ("rss_bytes", MAX_T0065_CPU_RSS)):
            value = payload.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                return False, f"{key}_invalid", stage, progress
            if value > limit:
                return False, f"{key}_cap", stage, progress
        stamp = payload.get("mps_sample_monotonic",
                            payload.get("updated_monotonic"))
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            return False, "mps_sample_timestamp_invalid", stage, progress
        if stamp > now + 0.25:
            return False, "mps_sample_timestamp_future", stage, progress
        staleness = getattr(self.limits, "mps_sample_staleness_s", 2.5)
        if now - stamp > staleness:
            return False, "mps_sample_stale", stage, progress
        return True, None, stage, progress


def with_recommended(contract: MPSContract, recommended: int) -> MPSContract:
    if not isinstance(recommended, int) or recommended <= contract.cap_bytes:
        raise T0065Error("recommended working set must be above cap")
    watermark = compute_watermark(contract.cap_bytes, recommended)
    return replace(contract, recommended_max_working_set_bytes=recommended,
                   watermark_ratio=watermark,
                   low_watermark_ratio=min(0.5, watermark / 2))


def _worker_args(mode, contract_path, progress, attestation, result):
    return ["--mode", mode, "--contract", str(contract_path),
            "--progress", str(progress), "--attestation", str(attestation),
            "--result", str(result)]


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception as exc:
        raise T0065Error(f"worker output missing/invalid: {Path(path).name}") from exc


def _validate_result(result: dict, contract: MPSContract) -> None:
    if result.get("status") != "completed":
        raise T0065Error("worker did not complete")
    if int(result.get("steps", 0)) != 4 or int(result.get("seq_len", 0)) != 128:
        raise T0065Error("worker shape mismatch")
    if int(result.get("parameter_count", 10 ** 9)) > 1_000_000:
        raise T0065Error("worker parameter cap exceeded")
    for key, limit in (("driver_allocated_memory", contract.cap_bytes),
                       ("current_allocated_memory", contract.cap_bytes),
                       ("rss_bytes", MAX_T0065_CPU_RSS)):
        value = result.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise T0065Error(f"result {key} invalid")
        if value > limit:
            raise T0065Error(f"result {key} exceeds cap")
    for loss in result.get("losses", []):
        if not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise T0065Error("nonfinite loss in result")
    if not math.isfinite(float(result.get("validation_loss", "nan"))):
        raise T0065Error("nonfinite validation loss")
    if len(result.get("checkpoint_sha256", "")) != 64:
        raise T0065Error("checkpoint hash missing")


def run_supervised(launch: T0065Launch, out_dir: Path, *,
                   host_telemetry=None, group_telemetry=None,
                   execute=None) -> dict:
    """Preflight, then launch one fresh worker. No parent torch import."""
    validate_launch(launch)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise T0065Error("output directory must be empty")
    telemetry = host_telemetry or HostTelemetry()
    guard = MPSProgressGuard(smoke_limits(), launch.contract.cap_bytes,
                             telemetry=telemetry,
                             group_telemetry=group_telemetry or GroupTelemetry())
    pre = guard.preflight()
    if not pre["allowed"]:
        return {"status": "blocked", "reason": pre["blockers"],
                "preflight": pre, "launched": False}
    if execute is None:
        execute = launch.execute
    if not execute:
        return {"status": "blocked", "reason": ["execute_not_authorized"],
                "preflight": pre, "launched": False}
    contract_path = out_dir / "contract.json"
    progress = out_dir / "progress.json"
    attestation = out_dir / "attestation.json"
    result_path = out_dir / "result.json"
    payload = asdict(launch.contract)
    payload.update({"task_id": launch.task_id, "issue": launch.issue,
                    "owner_authorization": launch.owner_authorization,
                    "worker_sha256": launch.worker_sha256,
                    "synthetic_fixture_sha256": launch.synthetic_fixture_sha256,
                    "limits": asdict(smoke_limits())})
    contract_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    env = build_env(launch.contract)
    worker = WorkerContract(task_id=launch.task_id, worker_path=launch.worker_path,
                            worker_sha256=launch.worker_sha256, device="mps",
                            worker_args=tuple(_worker_args(
                                "smoke", contract_path, progress, attestation,
                                result_path)))
    run = guard.run_contract(worker, cwd=out_dir, env=env,
                             stdout_path=out_dir / "stdout.txt",
                             stderr_path=out_dir / "stderr.txt",
                             log_path=out_dir / "supervisor.jsonl",
                             progress_path=progress,
                             scratch_dir=out_dir)
    output = {"status": "blocked" if run["status"] != "completed" else "completed",
              "supervisor": run, "launched": True, "preflight": pre}
    if run["status"] != "completed":
        output["reason"] = run.get("reason")
        return output
    try:
        attestation_data = _read_json(attestation)
        result = _read_json(result_path)
        _validate_result(result, launch.contract)
        if attestation_data.get("torch_version") is None:
            raise T0065Error("torch version missing from attestation")
        if abs(float(attestation_data["high_watermark_ratio"]) -
               launch.contract.watermark_ratio) > 1e-9:
            raise T0065Error("attested watermark mismatch")
        if int(attestation_data["recommended_max_working_set_bytes"]) != \
                launch.contract.recommended_max_working_set_bytes:
            raise T0065Error("attested recommended working set mismatch")
    except Exception as exc:
        output.update({"status": "failed", "reason": str(exc)})
        return output
    output.update({"attestation": attestation_data, "result": result})
    return output


def probe_recommended(worker_path: str, worker_sha256: str, cap_bytes: int,
                      out_dir: Path, *, host_telemetry=None,
                      execute=False) -> dict:
    """Read recommended working set in a fresh child, before the smoke contract."""
    if hashlib.sha256(Path(worker_path).read_bytes()).hexdigest() != worker_sha256:
        raise T0065Error("probe worker hash mismatch")
    if not (0 < cap_bytes <= MAX_T0065_CAP):
        raise T0065Error("probe cap invalid")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise T0065Error("probe output directory must be empty")
    guard = MPSProgressGuard(smoke_limits(30.0), cap_bytes,
                             telemetry=host_telemetry or HostTelemetry(),
                             group_telemetry=GroupTelemetry())
    pre = guard.preflight()
    if not pre["allowed"]:
        return {"status": "blocked", "reason": pre["blockers"], "preflight": pre}
    if not execute:
        return {"status": "blocked", "reason": ["execute_not_authorized"],
                "preflight": pre}
    contract_path = out_dir / "probe-contract.json"
    progress = out_dir / "progress.json"
    attestation = out_dir / "attestation.json"
    result_path = out_dir / "result.json"
    contract_path.write_text(json.dumps({"cap_bytes": cap_bytes}, sort_keys=True) + "\n")
    env = {"PYTORCH_ENABLE_MPS_FALLBACK": "0",
           "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.05",
           "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.04",
           "SPLOT_MPS_CAP_BYTES": str(cap_bytes)}
    worker = WorkerContract(task_id="T0065-probe", worker_path=worker_path,
                            worker_sha256=worker_sha256, device="mps",
                            worker_args=tuple(_worker_args(
                                "probe", contract_path, progress, attestation,
                                result_path)))
    run = guard.run_contract(worker, cwd=out_dir, env=env,
                             stdout_path=out_dir / "stdout.txt",
                             stderr_path=out_dir / "stderr.txt",
                             log_path=out_dir / "supervisor.jsonl",
                             progress_path=progress, scratch_dir=out_dir)
    if run["status"] != "completed":
        return {"status": "blocked", "reason": run.get("reason"),
                "supervisor": run, "preflight": pre}
    result = _read_json(result_path)
    recommended = int(result.get("recommended_max_working_set_bytes", 0))
    if recommended <= cap_bytes:
        return {"status": "blocked", "reason": ["recommended_below_cap"],
                "supervisor": run, "probe": result}
    return {"status": "completed", "recommended_max_working_set_bytes": recommended,
            "supervisor": run, "probe": result}
