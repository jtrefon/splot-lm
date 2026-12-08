"""Completion-driven supervisor for one T0090/009 learning arm.

Owns exactly one process group, records host/GPU/disk telemetry, stops only the
owned group on a real cap breach, loss of telemetry or stalled progress, and
never imposes an elapsed-time deadline.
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

import t0092_common as common


def _read_status(path):
    try:
        return common.load(Path(path) / "status.json")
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


def _meminfo():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            values[key] = int(parts[0])
    return values


def _gpu():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True)
        line = out.stdout.strip().splitlines()[0]
        used, utilization = [item.strip() for item in line.split(",")[:2]]
        return {"used_mib": int(used), "utilization_pct": int(utilization)}
    except Exception:
        return None


def _disk_free_kb(path):
    try:
        return shutil.disk_usage(path).free // 1024
    except OSError:
        return None


def _kill_group(process, grace):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=grace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--status-dir", required=True, type=Path)
    parser.add_argument("--command", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--max-rss-kb", type=int, default=12 * 1024 * 1024)
    parser.add_argument("--min-free-kb", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--max-gpu-used-mib", type=int, default=20_000)
    parser.add_argument("--min-disk-kb", type=int, default=20 * 1024 * 1024)
    parser.add_argument("--stall-seconds", type=float, default=1800.0)
    parser.add_argument("--stop-grace", type=float, default=30.0)
    parser.add_argument("--owner-stop", type=Path)
    args = parser.parse_args()
    if args.stall_seconds <= 0:
        raise SystemExit("stall threshold must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("wb") as log:
        process = subprocess.Popen(
            args.command, shell=True, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True)
    started = time.time()
    max_rss = max_gpu = 0
    last_progress = started
    last_update = None
    last_content = None
    reason = None
    telemetry = args.out / "supervisor-telemetry.jsonl"
    while True:
        status = _read_status(args.status_dir)
        rss = _group_rss_kb(process.pid)
        mem = _meminfo()
        free = mem.get("MemAvailable", 0) * 1024
        swap_total = mem.get("SwapTotal", 0) * 1024
        swap_free = mem.get("SwapFree", 0) * 1024
        gpu = _gpu()
        disk = _disk_free_kb(args.out)
        update = status.get("update")
        content = status.get("content_tokens")
        if update is not None and (update != last_update
                                   or content != last_content):
            last_progress = time.time()
            last_update = update
            last_content = content
        row = {
            "unix": time.time(),
            "pid": process.pid,
            "alive": process.poll() is None,
            "phase": status.get("phase"),
            "update": update,
            "content_tokens": content,
            "rss_kb": rss,
            "mem_available_kb": free // 1024 if free else None,
            "swap_total_kb": swap_total // 1024 if swap_total else 0,
            "swap_free_kb": swap_free // 1024 if swap_free else 0,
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
        if args.owner_stop is not None and args.owner_stop.exists():
            reason = "owner stop requested"
        elif rss is not None and rss > args.max_rss_kb:
            reason = f"rss cap exceeded: {rss} > {args.max_rss_kb}"
        elif free and free < args.min_free_kb * 1024:
            reason = f"host memory reserve breached: {free} < {args.min_free_kb * 1024}"
        elif gpu and gpu["used_mib"] > args.max_gpu_used_mib:
            reason = (f"gpu memory cap exceeded: {gpu['used_mib']} > "
                      f"{args.max_gpu_used_mib}")
        elif disk is not None and disk < args.min_disk_kb:
            reason = f"disk reserve breached: {disk} < {args.min_disk_kb}"
        elif time.time() - last_progress > args.stall_seconds:
            reason = (f"progress stalled for {time.time() - last_progress:.0f}s "
                      f"> {args.stall_seconds:.0f}s")
        if reason is not None:
            _kill_group(process, args.stop_grace)
            break
        time.sleep(args.interval)
    result = {
        "schema": "splot-t0090-learning-supervisor-v1",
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
            "stall_seconds": args.stall_seconds,
            "completion_driven": True,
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
