#!/usr/bin/env python3
"""Generic bounded supervisor for T0106 stage workers."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))
import t0100_eval as t0
import t0102_eval as t2

CAP_RSS = 5 * 1024**3
CAP_MPS = 3 * 1024**3
MIN_MEMORY = 30
MIN_DISK = 20 * 1000**3
MAX_SWAP_GROWTH = 512 * 1024**2


def terminate(proc, grace=15.0):
    if proc.poll() is not None:
        return {"already_exited": True, "exit_code": proc.returncode}
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return {"already_exited": True, "exit_code": proc.returncode}
    until = time.time() + grace
    while time.time() < until:
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    forced = False
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        forced = True
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    orphan = False
    try:
        os.kill(proc.pid, 0)
        orphan = proc.poll() is None
    except OSError:
        orphan = False
    return {"already_exited": False, "forced_kill": forced,
            "exit_code": proc.returncode, "orphan": orphan}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--label", default="stage")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "telemetry.jsonl").unlink(missing_ok=True)
    (work / "supervisor.json").unlink(missing_ok=True)
    baseline_swap = t0.swap_used_bytes()
    start = t0.sample_host(baseline_swap=baseline_swap)
    start["phase"] = "pre_spawn"
    t0.append_jsonl(work / "telemetry.jsonl", start)
    if t0.resource_failure({**start, "swap_baseline_bytes": baseline_swap}):
        t2.write_json(work / "supervisor.json", {
            "status": "blocked", "reason": "pre_spawn_resource_gate",
            "sample": start})
        return 2
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})
    log = (work / "worker.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(command, cwd=str(ROOT), env=env,
                            stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    log.close()
    stopped = None
    samples = 0
    last_heartbeat = time.time()
    try:
        while proc.poll() is None:
            if time.time() >= args.deadline:
                stopped = "deadline"
                break
            heartbeat = None
            path = work / "heartbeat.json"
            if path.is_file():
                try:
                    heartbeat = t2.read_json(path)
                    last_heartbeat = time.time()
                except Exception:
                    pass
            sample = t0.sample_host(proc.pid, baseline_swap)
            sample["phase"] = "running"
            if heartbeat:
                sample["heartbeat_stage"] = heartbeat.get("stage")
                sample["heartbeat_rows"] = heartbeat.get("rows")
            sample["elapsed_s"] = time.time() - start["ts"]
            t0.append_jsonl(work / "telemetry.jsonl", sample)
            samples += 1
            reason = t0.resource_failure(sample)
            if reason:
                stopped = reason
                break
            if time.time() - last_heartbeat > 240.0:
                stopped = "stale_heartbeat"
                break
            time.sleep(min(5.0, max(0.2, args.deadline - time.time())))
    finally:
        termination = None
        if stopped is not None:
            termination = terminate(proc)
        else:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                termination = terminate(proc)
        final = t0.sample_host(None, baseline_swap)
        final["phase"] = "final"
        t0.append_jsonl(work / "telemetry.jsonl", final)
        rows = t2.read_jsonl(work / "telemetry.jsonl")
        supervisor = {
            "schema": "splot-T0106-supervisor-v1",
            "stage": args.label,
            "status": ("complete" if stopped is None
                       and proc.returncode == 0 else "blocked"),
            "stop_reason": stopped,
            "worker_exit_code": proc.returncode,
            "samples": samples,
            "min_memory_level": min(
                (row.get("memory_level") for row in rows
                 if row.get("memory_level") is not None), default=None),
            "max_swap_used_bytes": max(
                (row.get("swap_used_bytes") or 0 for row in rows), default=0),
            "max_child_rss_bytes": max(
                (row.get("child_rss_bytes") or 0 for row in rows), default=0),
            "max_mps_driver_bytes": max(
                (row.get("mps_driver_bytes") or 0 for row in rows), default=0),
            "min_disk_free_bytes": min(
                (row.get("disk_free_bytes") or MIN_DISK for row in rows),
                default=None),
            "termination": termination,
            "deadline": args.deadline,
            "deadline_utc": t2.utc(args.deadline),
            "finished_utc": t2.utc(),
        }
        t2.write_json(work / "supervisor.json", supervisor)
    return 0 if supervisor["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
