#!/usr/bin/env python3
"""Independent owned-process supervisor for the T0093 long-context worker.

The supervisor does not import torch.  It launches one hash-pinned worker in a
new session/process group, samples host availability, owned RSS, MPS driver
memory from the worker heartbeat, swap/pageouts and progress staleness, and
terminates only the owned process group on a cap, pressure, stall or owner-stop
violation.  Polling is defence in depth, not OS-wide containment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _sysctl(name):
    try:
        return int(subprocess.check_output(["sysctl", "-n", name],
                                           text=True).strip())
    except Exception:
        return None


def _vm_stat():
    try:
        text = subprocess.check_output(["/usr/bin/vm_stat"], text=True,
                                       timeout=2)
    except Exception:
        return None
    values = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().rstrip(".")
        try:
            values[key.strip()] = int(value)
        except ValueError:
            continue
    page = _sysctl("hw.pagesize") or 4096
    free = (values.get("Pages free", 0)
            + values.get("Pages inactive", 0)
            + values.get("Pages speculative", 0)) * page
    return {
        "available_bytes": free,
        "pageouts": values.get("Pageouts"),
        "swapouts": values.get("Swapouts"),
        "swap_used_bytes": values.get("Swapouts", 0) * page,
    }


def _rss(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)],
                                      text=True, timeout=1).strip()
        return int(out) * 1024 if out else None
    except Exception:
        return None


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--worker-args", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--max-rss-gb", type=float, default=8.0)
    parser.add_argument("--min-available-gb", type=float, default=1.5)
    parser.add_argument("--mps-cap-gb", type=float, default=7.0)
    parser.add_argument("--heartbeat-timeout", type=float, default=300.0)
    parser.add_argument("--owner-stop", default=None)
    parser.add_argument("--poll", type=float, default=1.0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = Path(args.progress)
    for path in (progress_path,):
        if path.exists():
            path.unlink()
    worker = Path(args.worker)
    if not worker.is_file():
        raise SystemExit("worker missing")
    worker_sha = hashlib.sha256(worker.read_bytes()).hexdigest()
    memory_level = _sysctl("kern.memorystatus_level")
    vm = _vm_stat()
    preflight = {
        "worker": str(worker),
        "worker_sha256": worker_sha,
        "memorystatus_level": memory_level,
        "vm_stat": vm,
        "max_rss_bytes": int(args.max_rss_gb * GIB),
        "min_available_bytes": int(args.min_available_gb * GIB),
        "mps_cap_bytes": int(args.mps_cap_gb * GIB),
        "heartbeat_timeout_s": args.heartbeat_timeout,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if vm is None or vm["available_bytes"] < preflight["min_available_bytes"]:
        preflight["status"] = "blocked"
        preflight["reason"] = "insufficient available host memory"
        _write(out / "supervised.json", preflight)
        return 1
    command = [sys.executable, str(worker), *shlex.split(args.worker_args)]
    env = dict(os.environ)
    root = worker.parents[1]
    env["PYTHONPATH"] = os.pathsep.join(
        str(root / path) for path in ("src", "tools", "tools/rep"))
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    stdout_path = out / "worker.stdout.txt"
    stderr_path = out / "worker.stderr.txt"
    log_path = out / "supervisor.jsonl"
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        process = subprocess.Popen(command, cwd=worker.parents[1], env=env,
                                   stdout=stdout, stderr=stderr,
                                   start_new_session=True)
    started = time.monotonic()
    samples = []
    max_rss = 0
    max_mps = 0
    last_progress = None
    last_progress_time = None
    violation = None
    while process.poll() is None:
        now = time.monotonic()
        rss = _rss(process.pid) or 0
        max_rss = max(max_rss, rss)
        progress = _read_json(progress_path)
        if progress is not None:
            last_progress = progress
            last_progress_time = now
            driver = progress.get("mps_driver") or 0
            max_mps = max(max_mps, driver)
            if driver > preflight["mps_cap_bytes"]:
                violation = f"MPS driver {driver} > cap"
        vm_now = _vm_stat()
        sample = {
            "t": round(now - started, 3),
            "rss_bytes": rss,
            "available_bytes": None if vm_now is None
            else vm_now["available_bytes"],
            "memorystatus_level": _sysctl("kern.memorystatus_level"),
            "mps_driver_bytes": None if progress is None
            else progress.get("mps_driver"),
            "progress_age_s": None if last_progress_time is None
            else now - last_progress_time,
            "stage": None if progress is None else progress.get("stage"),
        }
        samples.append(sample)
        with log_path.open("a") as handle:
            handle.write(json.dumps(sample, sort_keys=True,
                                    allow_nan=False) + "\n")
        if rss > preflight["max_rss_bytes"]:
            violation = f"RSS {rss} > cap"
        if vm_now is not None \
                and vm_now["available_bytes"] < preflight["min_available_bytes"]:
            violation = "available host memory below reserve"
        if last_progress_time is not None \
                and now - last_progress_time > args.heartbeat_timeout:
            violation = "worker progress heartbeat stale"
        if args.owner_stop and Path(args.owner_stop).exists():
            violation = "owner stop requested"
        if violation:
            break
        time.sleep(args.poll)
    if violation:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    exit_code = process.wait()
    final_vm = _vm_stat()
    result = dict(preflight)
    result.update({
        "status": "completed" if exit_code == 0 and not violation else "failed",
        "exit_code": exit_code,
        "violation": violation,
        "wall_seconds": time.monotonic() - started,
        "max_rss_bytes": max_rss,
        "max_mps_driver_bytes": max_mps,
        "final_vm_stat": final_vm,
        "samples": len(samples),
        "last_progress": last_progress,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    _write(out / "supervised.json", result)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
