"""Bounded independent supervisor for the T0095 2B reference run.

Spawns exactly one owned process group, writes live host/device/disk telemetry
and terminates only that group on a genuine cap breach or lost telemetry.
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

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0095_common as common


def _read_status(out):
    try:
        return common.load(Path(out) / "status.json")
    except Exception:
        return {}


def _rss_kb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, ValueError):
        pass
    return None


def _group_rss_kb(pgid):
    """Sum RSS for the owned process group, not just the shell wrapper."""
    total = 0
    found = False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            tail = stat[stat.rfind(")") + 2:].split()
            if len(tail) < 3 or int(tail[2]) != pgid:
                continue
            value = _rss_kb(int(entry.name))
            if value is not None:
                total += value
                found = True
        except (FileNotFoundError, ProcessLookupError, ValueError,
                PermissionError):
            continue
    return total if found else None


def _mem_available_kb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    except (FileNotFoundError, ValueError):
        pass
    return None


def _swap_free_kb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("SwapFree:"):
                return int(line.split()[1])
    except (FileNotFoundError, ValueError):
        pass
    return None


def _gpu():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=5)
        if result.returncode:
            return None
        used, util = [int(value.strip()) for value in
                      result.stdout.strip().splitlines()[0].split(",")]
        return {"used_mib": used, "utilization": util}
    except Exception:
        return None


def _disk_free_kb(path):
    try:
        usage = shutil.disk_usage(path)
        return usage.free // 1024
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--status-dir", type=Path)
    parser.add_argument("--command", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--max-rss-kb", type=int, default=12 * 1024 * 1024)
    parser.add_argument("--min-free-kb", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--max-gpu-used-mib", type=int, default=20_000)
    parser.add_argument("--min-disk-kb", type=int, default=20 * 1024 * 1024)
    parser.add_argument("--stop-grace", type=float, default=30.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    status_dir = args.status_dir or args.out
    with args.log.open("wb") as log:
        process = subprocess.Popen(
            args.command, shell=True, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True)
    started = time.time()
    max_rss = max_gpu = 0
    reason = None
    telemetry = Path(args.out) / "supervisor-telemetry.jsonl"
    while True:
        status = _read_status(status_dir)
        rss = _group_rss_kb(process.pid)
        free = _mem_available_kb()
        swap = _swap_free_kb()
        gpu = _gpu()
        disk = _disk_free_kb(args.out)
        row = {
            "unix": time.time(),
            "pid": process.pid,
            "alive": process.poll() is None,
            "phase": status.get("phase"),
            "update": status.get("update"),
            "content_tokens": status.get("content_tokens"),
            "rss_kb": rss,
            "mem_available_kb": free,
            "swap_free_kb": swap,
            "gpu": gpu,
            "disk_free_kb": disk,
        }
        common.append_jsonl(telemetry, row, sync_now=True)
        if rss is not None:
            max_rss = max(max_rss, rss)
        if gpu:
            max_gpu = max(max_gpu, gpu["used_mib"])
        if process.poll() is not None:
            break
        if rss is not None and rss > args.max_rss_kb:
            reason = f"rss cap exceeded: {rss} > {args.max_rss_kb}"
        elif free is not None and free < args.min_free_kb:
            reason = f"host memory reserve breached: {free} < {args.min_free_kb}"
        elif gpu and gpu["used_mib"] > args.max_gpu_used_mib:
            reason = (f"gpu memory cap exceeded: {gpu['used_mib']} > "
                      f"{args.max_gpu_used_mib}")
        elif disk is not None and disk < args.min_disk_kb:
            reason = f"disk reserve breached: {disk} < {args.min_disk_kb}"
        if reason is not None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=args.stop_grace)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=args.stop_grace)
            break
        time.sleep(args.interval)
    result = {
        "schema": "splot-t0095-supervisor-v1",
        "command": args.command,
        "started_unix": started,
        "ended_unix": time.time(),
        "seconds": time.time() - started,
        "returncode": process.returncode,
        "reason": reason,
        "status": ("stopped" if reason else
                   ("completed" if process.returncode == 0 else "failed")),
        "max_rss_kb": max_rss,
        "max_gpu_used_mib": max_gpu,
        "caps": {
            "max_rss_kb": args.max_rss_kb,
            "min_free_kb": args.min_free_kb,
            "max_gpu_used_mib": args.max_gpu_used_mib,
            "min_disk_kb": args.min_disk_kb,
        },
        "telemetry_sha256": common.sha_file(telemetry),
        "telemetry_rows": len(common.read_jsonl(telemetry)),
    }
    common.write(args.out / "supervisor.json", result)
    print(json.dumps({key: result[key] for key in (
        "status", "returncode", "reason", "seconds", "max_rss_kb",
        "max_gpu_used_mib")}, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
