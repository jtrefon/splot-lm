#!/usr/bin/env python3
"""Tiny bounded process-tree fixture worker for T0107 Stage A tests.

The worker writes a fresh run_id handshake and strictly advancing heartbeat.
It never allocates memory or disk pressure; it only sleeps briefly, creates a
bounded nested child/grandchild or demonstrates an orphan/stale heartbeat.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t0107_supervisor as sup  # noqa: E402


def _write_pid(path, pid, role):
    sup.write_json_atomic(path, {"pid": int(pid), "role": role,
                                 "utc": sup.utc()})


def _run_child(mode, duration, work, script):
    if mode == "sleep":
        time.sleep(duration)
        return 0
    if mode == "nested-child":
        grandchild = subprocess.Popen(
            [sys.executable, str(script), "--child", "sleep",
             "--duration", str(max(0.05, duration * 0.8))])
        _write_pid(work / "nested-pids.json", os.getpid(), "child")
        time.sleep(duration)
        grandchild.wait(timeout=5)
        return 0
    if mode == "orphan-child":
        grandchild = subprocess.Popen(
            [sys.executable, str(script), "--child", "sleep",
             "--duration", str(duration)])
        (work / "orphan-pid.txt").write_text(
            f"{grandchild.pid}\n", encoding="utf-8")
        time.sleep(0.05)
        return 0
    raise SystemExit("unknown child mode: " + str(mode))


def _heartbeat_loop(work, run_id, duration, interval, stage="running",
                    sequence_start=0, static_only=False):
    started = time.time()
    sequence = sequence_start
    first = sup.write_heartbeat(work, run_id, sequence, stage=stage,
                                now=started)
    if static_only:
        # Deliberately rewrite the same timestamp/sequence to prove mtime
        # changes and file existence are not treated as liveness.
        while time.time() - started < duration:
            sup.write_json_atomic(Path(work) / "heartbeat.json", first)
            time.sleep(interval)
        return sequence
    while time.time() - started < duration:
        time.sleep(interval)
        sequence += 1
        sup.write_heartbeat(work, run_id, sequence, stage=stage)
    return sequence


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="complete")
    parser.add_argument("--duration", type=float, default=0.6)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--child", default=None)
    parser.add_argument("--nested", action="store_true")
    args = parser.parse_args(argv)
    if args.child:
        work = Path(os.environ["SPLOT_T0107_WORK"])
        return _run_child(args.child, args.duration, work, Path(__file__))
    run_id = os.environ.get("SPLOT_T0107_RUN_ID")
    work_value = os.environ.get("SPLOT_T0107_WORK")
    if not run_id or not work_value:
        raise SystemExit("missing supervisor handshake environment")
    work = Path(work_value)
    work.mkdir(parents=True, exist_ok=True)
    if args.mode == "no-handshake":
        time.sleep(args.duration)
        return 0
    sup.write_handshake(work, run_id, os.getpid())
    if args.mode == "rapid":
        sup.write_heartbeat(work, run_id, 0, stage="rapid")
        return 0
    if args.mode == "stale":
        _heartbeat_loop(work, run_id, args.duration, args.interval,
                        stage="stale", static_only=True)
        return 0
    if args.mode == "orphan":
        sup.write_heartbeat(work, run_id, 0, stage="orphan-spawn")
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()),
             "--child", "orphan-child", "--duration", "15"])
        child.wait(timeout=5)
        return 0
    if args.mode == "complete":
        child = None
        if args.nested:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()),
                 "--child", "nested-child",
                 "--duration", str(max(0.1, args.duration * 0.8))])
        _heartbeat_loop(work, run_id, args.duration, args.interval,
                        stage="complete")
        if child is not None:
            child.wait(timeout=5)
        return 0
    raise SystemExit("unknown fixture mode: " + str(args.mode))


if __name__ == "__main__":
    raise SystemExit(main())
