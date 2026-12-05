#!/usr/bin/env python3
"""T0090 attempt-005 independent owned-process supervisor.

Launches one hash-pinned benchmark worker in a new process group, enforces host
availability/pressure, swap growth, owned RSS, heartbeat, owner-stop and (on
MPS) the declared per-process allocator fraction. Records process RSS HWM and
device heartbeat samples as samples, never as true peaks or host-wide
causation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataclasses import dataclass
from t0063_supervisor import (GroupTelemetry, HostTelemetry, Supervisor,
                              WorkerContract)  # noqa: E402
from t0065_mps_supervisor import MPSProgressGuard  # noqa: E402


def _write(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, target)


def _pageouts():
    try:
        out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True,
                             text=True, timeout=2, check=True).stdout
    except Exception:
        return None
    result = {}
    for line in out.splitlines():
        if line.startswith("Pageouts:"):
            result["pageouts"] = int(line.split(":", 1)[1].strip().rstrip("."))
        elif line.startswith("Swapouts:"):
            result["swapouts"] = int(line.split(":", 1)[1].strip().rstrip("."))
    return result or None


@dataclass(frozen=True)
class WorkloadLimits:
    deadline_s: float | None
    task_window_s: float | None
    sample_s: float
    max_sample_wall_s: float
    max_sample_staleness_s: float
    max_owned_rss_bytes: int
    min_available_bytes: int
    start_available_bytes: int
    max_swap_used_bytes: int
    max_swap_growth_bytes: int
    max_rss_growth_bytes_per_s: int
    heartbeat_timeout_s: float
    heartbeat_grace_s: float
    grace_s: float
    max_output_bytes: int
    max_log_bytes: int
    max_scratch_bytes: int
    completion_driven: bool
    progress_stall_s: float
    max_pageout_growth: int
    mps_sample_staleness_s: float

    def validate(self):
        if self.completion_driven is not True:
            raise ValueError("T0090/006 supervisor must be completion-driven")
        if self.deadline_s is not None or self.task_window_s is not None:
            raise ValueError("no elapsed deadline or task window is permitted")
        if not (0 < self.progress_stall_s <= 3600):
            raise ValueError("progress stall threshold invalid")
        if not (0 < self.sample_s <= 1):
            raise ValueError("sample interval invalid")
        if not (0 < self.max_sample_wall_s <= 1):
            raise ValueError("max sample wall invalid")
        if not (0 < self.max_sample_staleness_s <= 2):
            raise ValueError("max sample staleness invalid")
        if not (0 < self.max_owned_rss_bytes <= 2 * GIB):
            raise ValueError("owned RSS cap must be in (0,2 GiB]")
        if not (0 < self.min_available_bytes
                < self.start_available_bytes):
            raise ValueError("host availability reserves invalid")
        if self.max_swap_used_bytes <= 0 or self.max_swap_growth_bytes <= 0:
            raise ValueError("swap limits invalid")
        if self.max_rss_growth_bytes_per_s <= 0:
            raise ValueError("RSS growth limit invalid")
        if not (0 < self.heartbeat_timeout_s <= 30):
            raise ValueError("heartbeat timeout invalid")
        if not (0 <= self.heartbeat_grace_s <= 10
                and 0 <= self.grace_s <= 10):
            raise ValueError("grace invalid")
        if not (0 < self.max_output_bytes <= 16 * MIB
                and 0 < self.max_log_bytes <= 16 * MIB
                and 0 < self.max_scratch_bytes <= 512 * MIB):
            raise ValueError("output/log/scratch limits invalid")
        if type(self.max_pageout_growth) is not int \
                or self.max_pageout_growth < 0:
            raise ValueError("pageout growth policy invalid")
        if not (0 < self.mps_sample_staleness_s <= 10):
            raise ValueError("MPS sample staleness invalid")


def _limits(args):
    reserve = int(args.reserve_gb * GIB)
    prospective = int(args.prospective_gb * GIB)
    limits = WorkloadLimits(
        deadline_s=None, task_window_s=None, sample_s=0.5,
        max_sample_wall_s=1.0, max_sample_staleness_s=1.0,
        max_owned_rss_bytes=int(args.max_rss_gb * GIB),
        min_available_bytes=int(args.min_gb * GIB),
        start_available_bytes=prospective + reserve,
        max_swap_used_bytes=int(9 * GIB),
        max_swap_growth_bytes=int(512 * MIB),
        max_rss_growth_bytes_per_s=int(2 * GIB),
        heartbeat_timeout_s=15.0, heartbeat_grace_s=5.0, grace_s=2.0,
        max_output_bytes=2 * MIB, max_log_bytes=4 * MIB,
        max_scratch_bytes=512 * MIB,
        completion_driven=True,
        progress_stall_s=float(args.stall_s),
        max_pageout_growth=int(args.max_pageout_growth),
        mps_sample_staleness_s=2.5)
    limits.validate()
    return limits


def _clear_stale(contract):
    removed = []
    for key in ("progress_path", "result_path"):
        path = Path(contract[key])
        if path.exists():
            path.unlink()
            removed.append(path.name)
    return removed


def run(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = json.loads(Path(args.contract).read_text())
    required = {"task_id", "issue", "device", "cap_bytes", "benchmark_args",
                "result_path", "progress_path"}
    if not isinstance(contract, dict) or not required <= set(contract):
        raise ValueError("invalid worker contract")
    if contract["device"] != args.device:
        raise ValueError("supervisor/contract device mismatch")
    stale_files = _clear_stale(contract)
    worker = Path(args.worker)
    worker_sha = hashlib.sha256(worker.read_bytes()).hexdigest()
    limits = _limits(args)
    guard = MPSProgressGuard(limits, int(contract["cap_bytes"]),
                             device=contract["device"],
                             telemetry=HostTelemetry(),
                             group_telemetry=GroupTelemetry())
    start = time.monotonic()
    page_start = _pageouts()
    preflight = guard.preflight()
    result = {"schema": "splot-T0090-supervisor-v2",
              "task_id": contract["task_id"], "issue": contract["issue"],
              "device": contract["device"], "worker": str(worker),
              "worker_sha256": worker_sha, "limits": limits.__dict__,
              "mps_cap_bytes": int(contract["cap_bytes"]),
              "preflight": preflight, "launched": False,
              "host_samples_scope":
                  "supervisor interval, not causal attribution",
              "stale_files_removed": stale_files,
              "pageouts_start": page_start}
    if not preflight["allowed"]:
        result.update({"status": "blocked", "reason": preflight["blockers"],
                       "wall_seconds": time.monotonic() - start})
        _write(out_dir / "supervised.json", result)
        return result
    worker_contract = WorkerContract(
        task_id=contract["task_id"], worker_path=str(worker),
        worker_sha256=worker_sha, device=contract["device"],
        worker_args=("--contract", str(Path(args.contract).resolve())))
    run_result = guard.run_contract(
        worker_contract, cwd=Path.cwd(), log_path=out_dir / "supervisor.jsonl",
        progress_path=Path(contract["progress_path"]),
        owner_stop_path=Path(args.owner_stop) if args.owner_stop else None,
        stdout_path=out_dir / "worker.stdout.txt",
        stderr_path=out_dir / "worker.stderr.txt", scratch_dir=out_dir)
    page_end = _pageouts()
    worker_result = None
    result_path = Path(contract["result_path"])
    if result_path.is_file():
        try:
            worker_result = json.loads(result_path.read_text())
        except Exception:
            worker_result = {"status": "invalid_result"}
    status = "completed" if run_result.get("status") == "completed" \
        and worker_result and worker_result.get("status") == "completed" \
        else "failed"
    result.update({
        "status": status, "launched": True, "supervisor": run_result,
        "worker_result": worker_result, "wall_seconds":
        time.monotonic() - start, "pageouts_end": page_end,
        "pageouts_delta": (
            page_end["pageouts"] - page_start["pageouts"]
            if page_end and page_start and "pageouts" in page_end
            and "pageouts" in page_start else None),
        "swapouts_delta": (
            page_end["swapouts"] - page_start["swapouts"]
            if page_end and page_start and "swapouts" in page_end
            and "swapouts" in page_start else None),
    })
    _write(out_dir / "supervised.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--cap-gb", type=float, default=3.0)
    parser.add_argument("--max-rss-gb", type=float, default=2.0)
    parser.add_argument("--prospective-gb", type=float, default=1.5)
    parser.add_argument("--reserve-gb", type=float, default=1.0)
    parser.add_argument("--min-gb", type=float, default=1.0)
    parser.add_argument("--stall-s", type=float, default=600.0)
    parser.add_argument("--max-pageout-growth", type=int, default=4096)
    parser.add_argument("--owner-stop")
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except Exception as exc:
        result = {"schema": "splot-T0090-supervisor-v2",
                  "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        _write(Path(args.out_dir) / "supervised.json", result)
    print(json.dumps({"status": result.get("status"),
                      "reason": result.get("reason")}, indent=2))
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
