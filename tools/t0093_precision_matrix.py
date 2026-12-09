#!/usr/bin/env python3
"""Run a predeclared T0093 precision fidelity matrix one workload at a time.

The driver never runs cells in parallel and never retries a cell: each cell is
one independent supervised process.  A blocked or failed cell is preserved and
the driver continues with the next predeclared cell.  Retrying a cell requires a
new explicit plan and a materially changed host headroom or resource
remediation, per the reviewed task.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def _run_cell(cell, base, pin_manifest, args):
    tag = cell["tag"]
    run_dir = base / tag
    supervisor_path = run_dir / "supervisor" / "supervised.json"
    if supervisor_path.exists():
        previous = json.loads(supervisor_path.read_text())
        return {"tag": tag, "status": "skipped-existing",
                "previous_status": previous.get("status"),
                "violation": previous.get("violation")}
    out = run_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    worker_args = (
        f"--out {out} --progress {run_dir / 'progress.json'} "
        f"--length {cell['length']} --workload {cell['workload']} "
        f"--seed {cell['seed']} --repeat {cell['repeat']} "
        f"--dtypes {cell['dtypes']} --policy {cell['policy']} "
        f"--device {args.device} --chunk-size 1024 --page-size 2048 "
        f"--query-tile 384 --key-tile 1024 --moe-dispatch dense "
        f"--implicit-positions --inplace-softmax --split-embedding")
    command = [
        sys.executable, str(ROOT / "tools/t0093_supervisor.py"),
        "--out", str(run_dir / "supervisor"),
        "--worker", str(ROOT / "tools/t0093_fidelity.py"),
        "--worker-args", worker_args,
        "--progress", str(run_dir / "progress.json"),
        "--pin-manifest", str(pin_manifest),
        "--envelope-gb", str(cell.get("envelope_gb", 2.0)),
        "--reserve-gb", str(args.reserve_gb),
        "--max-footprint-mb", str(args.max_footprint_mb),
        "--max-rss-gb", str(args.max_rss_gb),
        "--mps-cap-gb", str(args.mps_cap_gb),
        "--cache-cap-gb", str(args.cache_cap_gb),
        "--footprint-every", "5",
        "--poll", "1.0",
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True)
    elapsed = time.monotonic() - started
    (run_dir / "driver.stdout.txt").write_text(completed.stdout)
    (run_dir / "driver.stderr.txt").write_text(completed.stderr)
    if supervisor_path.exists():
        data = json.loads(supervisor_path.read_text())
        return {
            "tag": tag, "status": data.get("status"),
            "violation": data.get("violation"),
            "violations": data.get("violations"),
            "max_footprint_mb": data.get("max_footprint_mb"),
            "max_rss_bytes": data.get("max_rss_bytes"),
            "max_mps_driver_bytes": data.get("max_mps_driver_bytes"),
            "wall_seconds": data.get("wall_seconds"),
            "driver_seconds": elapsed,
            "exit_code": completed.returncode,
        }
    return {"tag": tag, "status": "failed-no-supervisor",
            "error": completed.stderr[-2000:],
            "driver_seconds": elapsed,
            "exit_code": completed.returncode}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--base-out", required=True)
    parser.add_argument("--pin-manifest", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--reserve-gb", type=float, default=2.5)
    parser.add_argument("--max-footprint-mb", type=float, default=6000.0)
    parser.add_argument("--max-rss-gb", type=float, default=6.0)
    parser.add_argument("--mps-cap-gb", type=float, default=6.0)
    parser.add_argument("--cache-cap-gb", type=float, default=1.0)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text())
    cells = plan["cells"] if isinstance(plan, dict) else plan
    base = Path(args.base_out)
    log_path = Path(args.log)
    results = []
    for index, cell in enumerate(cells, 1):
        print(f"[{index}/{len(cells)}] {cell['tag']}", flush=True)
        result = _run_cell(cell, base, Path(args.pin_manifest), args)
        results.append(result)
        with log_path.open("a") as handle:
            handle.write(json.dumps(result, sort_keys=True,
                                    allow_nan=False) + "\n")
        print(f"  -> {result['status']} {result.get('violation') or ''}",
              flush=True)
    _write(Path(args.base_out) / "matrix-driver-summary.json", {
        "schema": "splot-T0093-precision-matrix-driver-v1",
        "plan": str(Path(args.plan)),
        "cells": len(cells),
        "results": results,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
