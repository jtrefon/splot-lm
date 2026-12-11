#!/usr/bin/env python3
"""T0099 bounded independent supervisor for the actual training process.

Starts the owned trainer in a new process group, samples live host/process
telemetry, and stops the owned group on a genuine resource or liveness
violation.  It never touches unrelated processes, never restarts by itself and
never changes model code or data.  A stop is recorded with its cause so the
operator can resume from the last atomic checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

TELEMETRY_SCHEMA = "splot-T0099-supervisor-telemetry-v1"
REPORT_SCHEMA = "splot-T0099-supervisor-report-v1"


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")


def sysctl_int(name):
    try:
        value = subprocess.run(["sysctl", "-n", name], capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return int(value)
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def swap_used_bytes():
    try:
        text = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True,
                              text=True, timeout=10).stdout
        # Parse "used = 2131.38M".
        parts = text.split("used =")
        if len(parts) < 2:
            return None
        value = parts[1].strip().split()[0]
        return int(float(value.rstrip("M")) * 1024 * 1024)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def process_rss_bytes(pid):
    try:
        text = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                              capture_output=True, text=True,
                              timeout=10).stdout.strip()
        return int(text) * 1024 if text else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def heartbeat_age(path):
    if not path.is_file():
        return None, None
    try:
        value = json.loads(path.read_text())
        return time.time() - path.stat().st_mtime, value
    except (OSError, ValueError):
        return None, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--rss-cap-bytes", type=int, default=7 * 1024 ** 3)
    parser.add_argument("--swap-cap-bytes",
                        type=int, default=5 * 1024 ** 3)
    parser.add_argument("--memory-level-min", type=int, default=20)
    parser.add_argument("--disk-free-min", type=int, default=20 * 1024 ** 3)
    parser.add_argument("--heartbeat-timeout", type=float, default=1800.0)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--grace", type=float, default=90.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not args.command:
        parser.error("a command is required after --")
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    telemetry_path = run_root / "supervisor-telemetry.jsonl"
    heartbeat_path = run_root / "heartbeat.json"
    started = time.time()
    log_path = run_root / "supervisor-child.log"
    with log_path.open("wb") as log_handle:
        child = subprocess.Popen(command, stdout=log_handle,
                                 stderr=subprocess.STDOUT,
                                 start_new_session=True)
    stop_reason = None
    samples = 0
    last_progress = None
    try:
        while child.poll() is None:
            now = time.time()
            memory_level = sysctl_int("kern.memorystatus_level")
            swap = swap_used_bytes()
            rss = process_rss_bytes(child.pid)
            free = shutil.disk_usage(run_root).free
            age, heartbeat = heartbeat_age(heartbeat_path)
            row = {
                "schema": TELEMETRY_SCHEMA,
                "unix": round(now, 3),
                "elapsed_seconds": round(now - started, 1),
                "child_pid": child.pid,
                "memory_level": memory_level,
                "swap_used_bytes": swap,
                "rss_bytes": rss,
                "disk_free_bytes": free,
                "heartbeat_age_seconds": None if age is None else round(age, 1),
                "heartbeat": heartbeat,
            }
            if heartbeat is not None:
                last_progress = heartbeat.get("cumulative_content_tokens")
            append_jsonl(telemetry_path, row)
            samples += 1
            print(json.dumps({
                "heartbeat": "supervisor",
                "elapsed_s": row["elapsed_seconds"],
                "memory_level": memory_level,
                "rss_mb": None if rss is None else round(rss / 1048576, 1),
                "swap_mb": None if swap is None else round(swap / 1048576, 1),
                "progress": last_progress,
            }, separators=(",", ":")), flush=True)
            reasons = []
            if memory_level is not None and memory_level < args.memory_level_min:
                reasons.append("memory_level")
            if swap is not None and swap > args.swap_cap_bytes:
                reasons.append("swap_cap")
            if rss is not None and rss > args.rss_cap_bytes:
                reasons.append("rss_cap")
            if free < args.disk_free_min:
                reasons.append("disk_free")
            if age is None:
                if now - started > args.heartbeat_timeout:
                    reasons.append("heartbeat_missing")
            elif age > args.heartbeat_timeout:
                reasons.append("heartbeat_stale")
            if reasons:
                stop_reason = {"reasons": reasons, "at_elapsed_seconds":
                               round(now - started, 1),
                               "telemetry": row}
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        stop_reason = {"reasons": ["operator_interrupt"],
                       "at_elapsed_seconds": round(time.time() - started, 1)}
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                child.terminate()
            deadline = time.time() + args.grace
            while child.poll() is None and time.time() < deadline:
                time.sleep(1.0)
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    child.kill()
        try:
            exit_code = child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            exit_code = None
    report = {
        "schema": REPORT_SCHEMA,
        "command": command,
        "started_unix": round(started, 3),
        "finished_unix": round(time.time(), 3),
        "elapsed_seconds": round(time.time() - started, 1),
        "child_exit_code": exit_code,
        "stop_reason": stop_reason,
        "samples": samples,
        "caps": {
            "rss_cap_bytes": args.rss_cap_bytes,
            "swap_cap_bytes": args.swap_cap_bytes,
            "memory_level_min": args.memory_level_min,
            "disk_free_min": args.disk_free_min,
            "heartbeat_timeout_seconds": args.heartbeat_timeout,
        },
        "last_progress_cumulative_tokens": last_progress,
        "telemetry": telemetry_path.name,
        "child_log": log_path.name,
    }
    write_json(run_root / "supervisor.json", report)
    print(json.dumps({key: report[key] for key in
                      ("child_exit_code", "stop_reason", "samples",
                       "elapsed_seconds",
                       "last_progress_cumulative_tokens")}, indent=1))
    return 0 if stop_reason is None and exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
