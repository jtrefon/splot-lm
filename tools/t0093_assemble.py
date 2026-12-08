#!/usr/bin/env python3
"""Assemble T0093 evidence from completed frontier/supervisor runs.

Evidence-only helper: it does not change the tested implementation.  It merges
per-rung frontier JSONs, records supervisor telemetry, writes environment.json,
copies the sanitized tested-source CPU log and invokes the study finalizer.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import platform
import re
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t0093_study as study  # noqa: E402


def _write(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def _sanitize(text: str) -> str:
    text = re.sub(r"/Users/[^/\s]+", "<home>", text)
    text = re.sub(r"/private/var/[^\s]+", "<tmp>", text)
    text = re.sub(r"/tmp/[^\s]+", "<tmp>", text)
    hostname = socket.gethostname()
    username = getpass.getuser()
    if hostname:
        text = text.replace(hostname, "<host>")
    if username:
        text = text.replace(username, "<user>")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--oracles-dir", default=None)
    parser.add_argument("--fidelity-dir", default=None)
    parser.add_argument("--source-ci", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--full-cpu-exit", type=int, default=0)
    parser.add_argument("--dtype", default="fp8")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for source in (args.oracles_dir, args.fidelity_dir):
        if not source:
            continue
        directory = Path(source)
        for name in ("preservation.json", "codec-oracle.json",
                     "attention-oracle.json", "rope-oracle.json",
                     "causal-transactions.json", "actual-model-parity.json",
                     "quant-fidelity.json", "packed-memory.json",
                     "device-backend.json", "learned-context.json"):
            path = directory / name
            if path.exists():
                (out / name).write_bytes(path.read_bytes())
    run_dirs = [Path(value) for value in args.runs.split(",") if value]
    rungs = {}
    supervisors = []
    for run in run_dirs:
        aggregate = run / f"frontier-{args.dtype}.json"
        if aggregate.exists():
            data = json.loads(aggregate.read_text())
            for record in data.get("rungs", []):
                rungs[record["rung"]] = record
        for path in run.glob(f"frontier-{args.dtype}-*.json"):
            data = json.loads(path.read_text())
            rungs[data["rung"]] = data
        supervised = run / "supervised.json"
        if supervised.exists():
            value = json.loads(supervised.read_text())
            value["run_dir"] = run.name
            supervisors.append(value)
    ordered = [rungs[key] for key in sorted(rungs)]
    merged = {
        "schema": "splot-T0093-frontier-merged-v1",
        "dtype": args.dtype,
        "device": "mps",
        "rungs": ordered,
        "max_verified_length": max((row["rung"] for row in ordered
                                    if row.get("status") == "passed"),
                                   default=0),
        "status": "passed" if ordered and all(
            row.get("status") == "passed" for row in ordered) else "failed",
        "supervisors": supervisors,
        "wall_seconds": sum(row.get("wall_seconds", 0) for row in ordered),
    }
    _write(out / f"frontier-{args.dtype}.json", merged)
    for row in ordered:
        _write(out / f"frontier-{args.dtype}-{row['rung']}.json", row)
    _write(out / "long-context-frontier.json", {
        "schema": "splot-T0093-frontier-evidence-v1",
        "dtype": args.dtype,
        "merged": merged,
        "supervisors": supervisors,
        "conditional_stretch": {
            "2097152": {
                "status": "not_run",
                "reason": (
                    "Measured 256K and 512K/1M quadratic growth and the "
                    "shared-host memory envelope did not admit a safe 2M run "
                    "in this session; no allocation-only claim is made."),
            },
            "4194304": {
                "status": "not_run",
                "reason": "Depends on the unrun 2M rung.",
            },
        },
    })
    _write(out / "supervised.json", {
        "schema": "splot-T0093-supervisor-evidence-v1",
        "runs": supervisors,
    })
    ci_text = _sanitize(Path(args.source_ci).read_text(
        encoding="utf-8", errors="replace"))
    (out / "full-cpu-ci.txt").write_text(ci_text, encoding="utf-8")
    scripts = re.search(r"CPU scripts: (\d+)", ci_text)
    reports = re.search(r"REP reports: (\d+)", ci_text)
    _write(out / "environment.json", {
        "schema": "splot-T0093-environment-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "T0093",
        "attempt": 1,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "branch": "research/T0093-ultralong-kv",
        "python": sys.version.split()[0],
        "torch": __import__("torch").__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "mps_available": bool(__import__("torch").backends.mps.is_available()),
        "mps_used": True,
        "cuda_available": bool(__import__("torch").cuda.is_available()),
        "memorystatus_level": int(__import__("subprocess").check_output(
            ["sysctl", "-n", "kern.memorystatus_level"], text=True)),
        "full_cpu": {
            "exit_code": args.full_cpu_exit,
            "scripts": int(scripts.group(1)) if scripts else None,
            "rep_reports": int(reports.group(1)) if reports else None,
            "evidence": "full-cpu-ci.txt",
        },
        "config": study.CONFIG,
    })
    _write(out / "learned-context.json", study.learned_context())
    _write(out / "privacy-check.json", study.privacy_scan(out))
    result = study.finalize(out, args.task_commit, args.source_commit,
                            args.full_cpu_exit, out, out)
    print(json.dumps({"status": result["status"],
                      "checks": {key: value["status"]
                                 for key, value in result["checks"].items()}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
