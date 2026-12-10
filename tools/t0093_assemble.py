#!/usr/bin/env python3
"""Assemble T0093/002 evidence from supervised frontier and fidelity runs.

Evidence-only helper: it does not change the tested implementation.  It merges
per-rung frontier JSONs, keeps qualified/BF16/diagnostic maxima distinct,
records supervisor telemetry, writes environment/metrics files, sanitises
local paths and invokes the study finalizer.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t0093_study as study  # noqa: E402

FRONTIER = re.compile(r"frontier-([a-z0-9]+)-([0-9]+)\.json$")


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def _sanitize_text(text: str) -> str:
    text = re.sub(r"/Users/[^/\s]+", "<home>", text)
    text = re.sub(r"/private/var/[^\s\"']+", "<tmp>", text)
    text = re.sub(r"/tmp/[^\s\"']+", "<tmp>", text)
    hostname = socket.gethostname()
    username = getpass.getuser()
    if hostname:
        text = text.replace(hostname, "<host>")
    if username:
        text = text.replace(username, "<user>")
    return text


def _sanitize(value):
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value)
    return value


def _read(path: Path):
    return json.loads(path.read_text())


def _downsample(samples, limit=60):
    if not isinstance(samples, list) or len(samples) <= limit:
        return samples
    chosen = {0, len(samples) - 1}
    step = (len(samples) - 1) / max(limit - 1, 1)
    for index in range(limit):
        chosen.add(round(index * step))
    for index, sample in enumerate(samples):
        if sample.get("violations"):
            chosen.add(index)
    return [samples[index] for index in sorted(chosen)]


def _frontier(run_dirs):
    runs = {}
    supervisors = []
    for directory in run_dirs:
        for path in sorted(directory.glob("**/frontier-*.json")):
            match = FRONTIER.match(path.name)
            if not match:
                continue
            dtype, rung = match.group(1), int(match.group(2))
            data = _read(path)
            entry = runs.setdefault(dtype, {"dtype": dtype, "rungs": {}})
            entry["rungs"][rung] = data
        for supervised in sorted(directory.glob("**/supervised.json")):
            value = _read(supervised)
            value["run_dir"] = directory.name
            value["samples_raw_count"] = len(value.get("samples", []))
            value["samples"] = _downsample(value.get("samples", []))
            supervisors.append(value)
    merged = {}
    for dtype, entry in runs.items():
        rungs = [entry["rungs"][key] for key in sorted(entry["rungs"])]
        passed = [row for row in rungs if row.get("status") == "passed"]
        merged[dtype] = {
            "dtype": dtype,
            "rungs": rungs,
            "max_verified_length": max(
                (row["rung"] for row in passed), default=0),
            "status": "passed" if rungs and all(
                row.get("status") == "passed" for row in rungs) else "failed",
            "wall_seconds": sum(row.get("wall_seconds", 0) for row in rungs),
        }
    max_verified = {dtype: value["max_verified_length"]
                    for dtype, value in merged.items()}
    return merged, max_verified, supervisors


def _arm_dtype(arm):
    if not arm:
        return None
    for prefix in ("fp8", "int8", "int4", "bf16", "fp32"):
        if arm.startswith(prefix):
            return prefix
    return arm


def _frontier_evidence(merged, max_verified, supervisors, diagnostic,
                       qualified_arms, conditional=None,
                       frontier_diagnostic_arm=None,
                       long_fidelity=None):
    diagnostic_arm = (frontier_diagnostic_arm
                      or diagnostic.get("capacity_diagnostic_arm")
                      or diagnostic.get("selected_arm"))
    diagnostic_dtype = _arm_dtype(diagnostic_arm)
    all_rungs = [rung for entry in merged.values()
                 for rung in entry.get("rungs", [])]
    for rung in all_rungs:
        if not rung.get("fidelity_arm"):
            rung["fidelity_arm"] = rung.get("dtype")
    qualified_passed = [
        rung for rung in all_rungs
        if rung.get("status") == "passed"
        and rung.get("fidelity_arm") in qualified_arms]
    qualified_max = max((rung.get("rung", 0) for rung in qualified_passed),
                        default=0)
    oracle_qualified = [
        rung for rung in qualified_passed if rung.get("oracle_passed")]
    oracle_validated_max = max(
        (rung.get("rung", 0) for rung in oracle_qualified), default=0)
    diagnostic_rungs = [
        rung for rung in all_rungs
        if rung.get("fidelity_arm") == diagnostic_arm
        or (diagnostic_arm is None
            and rung.get("dtype") == diagnostic_dtype)]
    diagnostic_max = max(
        (rung.get("rung", 0) for rung in diagnostic_rungs
         if rung.get("status") == "passed"), default=0)
    diagnostic_label = ("QUALIFIED" if diagnostic_arm in qualified_arms
                        else "UNQUALIFIED-FIDELITY")
    bf16_max = max(
        (rung.get("rung", 0) for rung in all_rungs
         if rung.get("dtype") == "bf16"
         and rung.get("status") == "passed"), default=0)
    actual_capacity_max = max(
        (rung.get("rung", 0) for rung in all_rungs
         if rung.get("status") == "passed"), default=0)
    paired_max = (long_fidelity or {}).get("max_passed_length", 0)
    default_conditional = {
        "bf16_524288": {
            "status": "not_run",
            "reason": "BF16 512K cache plus the measured overhead does "
                      "not fit the host admission envelope with reserve.",
        },
        "bf16_1048576": {
            "status": "not_run",
            "reason": "BF16 1M cache plus the measured overhead does not "
                      "fit the host admission envelope with reserve.",
        },
        "fp8_2097152": {
            "status": "not_run",
            "reason": "Measured 1M envelope and quadratic growth do not "
                      "admit a safe 2M admission on this host.",
        },
        "fp8_4194304": {
            "status": "not_run",
            "reason": "Depends on the unrun 2M rung and exceeds the "
                      "measured host envelope.",
        },
    }
    return {
        "schema": "splot-T0093-frontier-evidence-v3",
        "device": "mps",
        "runs": merged,
        "max_verified": max_verified,
        "actual_capacity_max": actual_capacity_max,
        "qualified_arms": list(qualified_arms),
        "qualified_max": qualified_max,
        "oracle_validated_max": oracle_validated_max,
        "oracle_checked_rungs": [
            {"rung": rung.get("rung"),
             "fidelity_arm": rung.get("fidelity_arm"),
             "passed": bool(rung.get("oracle_passed"))}
            for rung in all_rungs if rung.get("oracle_prefill") is not None],
        "max_paired_fidelity_context": paired_max,
        "diagnostic_arm": diagnostic_arm,
        "diagnostic_label": diagnostic_label,
        "diagnostic_max": diagnostic_max,
        "bf16_max": bf16_max,
        "status": "passed" if (qualified_max >= 1048576
                               and oracle_validated_max >= 1048576)
        else "blocked",
        "supervisors": supervisors,
        "conditional_stretch": (conditional if conditional is not None
                                else default_conditional),
    }


def _resource_safety(supervisors, prior=None):
    violations = []
    for run in supervisors:
        if run.get("status") != "completed":
            violations.append({
                "run_id": run.get("run_id"),
                "violation": run.get("violation"),
                "violations": run.get("violations"),
            })
    blocked_prior = []
    if prior:
        blocked_prior = [attempt for attempt in prior.get("attempts", [])
                         if attempt.get("cause")]
    return {
        "schema": "splot-T0093-resource-safety-v2",
        "runs": supervisors,
        "run_count": len(supervisors),
        "max_rss_bytes": max(
            (run.get("max_rss_bytes") or 0 for run in supervisors),
            default=0),
        "max_mps_driver_bytes": max(
            (run.get("max_mps_driver_bytes") or 0 for run in supervisors),
            default=0),
        "max_cache_bytes": max(
            (run.get("max_cache_bytes") or 0 for run in supervisors),
            default=0),
        "max_footprint_mb": max(
            (run.get("max_footprint_mb") or 0 for run in supervisors),
            default=0),
        "violations": violations,
        "prior_failures": prior,
        "blocked_prior_attempts": blocked_prior,
        "all_passed": bool(supervisors) and not violations
        and not blocked_prior,
    }


def _metrics(merged, fidelity, supervisors, long_fidelity=None):
    rows = []
    for dtype, entry in sorted(merged.items()):
        for rung in entry["rungs"]:
            rows.append({
                "section": "frontier", "dtype": dtype,
                "rung": rung.get("rung"), "status": rung.get("status"),
                "fidelity_arm": rung.get("fidelity_arm"),
                "model_seed": rung.get("model_seed"),
                "prefill_seconds": rung.get("prefill_seconds"),
                "decode_seconds": rung.get("decode_seconds"),
                "cache_bytes": rung.get("cache_bytes"),
                "logical_bytes": (rung.get("cache_accounting") or {}).get(
                    "logical_bytes"),
                "slab_slack_bytes": (rung.get("cache_accounting") or {}).get(
                    "slab_slack_bytes"),
                "mps_driver_bytes": rung.get("mps_driver_bytes"),
                "process_rss_bytes": rung.get("process_rss_bytes"),
                "capacity": rung.get("capacity"),
                "oracle_passed": rung.get("oracle_passed"),
                "counters": rung.get("counters"),
            })
    for row in (fidelity or {}).get("rows", []):
        rows.append({
            "section": "fidelity",
            "length": row.get("length"), "workload": row.get("workload"),
            "seed": row.get("seed"), "repeat": row.get("repeat"),
            "arm": row.get("arm"), "passed": row.get("passed"),
            "attention_nrmse": row.get("attention_nrmse"),
            "attention_min_cosine": row.get("attention_min_cosine"),
            "logit_nrmse": row.get("logit_nrmse"),
            "storage_ratio": row.get("storage_ratio"),
            "seconds": row.get("seconds"),
        })
    for row in (long_fidelity or {}).get("rows", []):
        rows.append({
            "section": "fidelity-long",
            "length": row.get("length"), "workload": row.get("workload"),
            "seed": row.get("seed"), "repeat": row.get("repeat"),
            "arm": row.get("arm"), "passed": row.get("passed"),
            "attention_nrmse": row.get("attention_nrmse"),
            "attention_min_cosine": row.get("attention_min_cosine"),
            "logit_nrmse": row.get("logit_nrmse"),
            "storage_ratio": row.get("storage_ratio"),
            "seconds": row.get("seconds"),
        })
    for run in supervisors:
        rows.append({
            "section": "supervisor", "run_id": run.get("run_id"),
            "status": run.get("status"),
            "wall_seconds": run.get("wall_seconds"),
            "max_rss_bytes": run.get("max_rss_bytes"),
            "max_mps_driver_bytes": run.get("max_mps_driver_bytes"),
            "max_cache_bytes": run.get("max_cache_bytes"),
            "sample_count": run.get("sample_count"),
            "violation": run.get("violation"),
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frontier-runs", required=True,
                        help="comma-separated supervised run directories")
    parser.add_argument("--oracles-dir", default=None)
    parser.add_argument("--fidelity-dir", default=None)
    parser.add_argument("--footprint-dir", default=None)
    parser.add_argument("--precision-dir", default=None)
    parser.add_argument("--source-ci", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--full-cpu-exit", type=int, default=0)
    parser.add_argument("--pin-manifest", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--execution-log", default=None)
    parser.add_argument("--attempt", type=int, default=3)
    parser.add_argument("--branch", default="research/T0093-attempt-003")
    parser.add_argument("--limitations", default=None,
                        help="JSON file containing a limitations list")
    parser.add_argument("--conditional-status", default=None,
                        help="JSON object for conditional stretch statuses")
    parser.add_argument("--frontier-diagnostic-arm", default=None,
                        help="fixed diagnostic arm for capacity runs")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for source in (args.oracles_dir, args.fidelity_dir):
        if not source:
            continue
        directory = Path(source)
        for path in sorted(directory.glob("*.json")):
            if path.name in ("progress.json",):
                continue
            _write(out / path.name, _sanitize(_read(path)))
    footprint_runs = []
    if args.footprint_dir:
        for path in sorted(Path(args.footprint_dir).glob("**/footprint-*.json")):
            value = _sanitize(_read(path))
            footprint_runs.append(value)
            _write(out / path.name, value)
    precision_runs = []
    if args.precision_dir:
        for path in sorted(Path(args.precision_dir).glob(
                "**/precision-*.json")):
            value = _sanitize(_read(path))
            precision_runs.append(value)
            _write(out / path.name, value)
    if args.fidelity_dir:
        for path in sorted(Path(args.fidelity_dir).glob(
                "**/fidelity-*.json")):
            _write(out / path.name, _sanitize(_read(path)))
    run_dirs = [Path(value) for value in args.frontier_runs.split(",")
                if value]
    merged, max_verified, supervisors = _frontier(run_dirs)
    fidelity = _read(out / "quant-fidelity.json") \
        if (out / "quant-fidelity.json").exists() else {}
    long_fidelity = _read(out / "long-context-fidelity.json") \
        if (out / "long-context-fidelity.json").exists() else {}
    diagnostic = _read(out / "engineering-diagnostic.json") \
        if (out / "engineering-diagnostic.json").exists() else {}
    qualified_arms = fidelity.get("qualified_arms", [])
    conditional = _read(Path(args.conditional_status)) \
        if args.conditional_status else None
    frontier = _frontier_evidence(merged, max_verified, supervisors,
                                  diagnostic, qualified_arms, conditional,
                                  frontier_diagnostic_arm=args.frontier_diagnostic_arm,
                                  long_fidelity=long_fidelity)
    prior = _read(out / "prior-failures.json") \
        if (out / "prior-failures.json").exists() else None
    _write(out / "long-context-frontier.json", _sanitize(frontier))
    policy_checks = [
        rung.get("policy_check_after") for entry in merged.values()
        for rung in entry.get("rungs", [])
        if rung.get("policy_check_after")]
    if policy_checks:
        longest = max(policy_checks,
                      key=lambda value: value.get("expected_length") or 0)
        _write(out / "policy-verification.json", _sanitize({
            "schema": "splot-T0093-policy-verification-summary-v1",
            "runs": policy_checks,
            "longest": longest,
            "all_passed": all(value.get("all_passed")
                              for value in policy_checks),
        }))
    if args.footprint_dir or not (out / "footprint-attribution.json").exists():
        _write(out / "footprint-attribution.json", _sanitize({
            "schema": "splot-T0093-footprint-attribution-v1",
            "runs": footprint_runs,
        }))
    if args.precision_dir or not (out / "precision-diagnosis.json").exists():
        _write(out / "precision-diagnosis.json", _sanitize({
            "schema": "splot-T0093-precision-diagnosis-v1",
            "runs": precision_runs,
        }))
    _write(out / "resource-safety.json",
           _sanitize(_resource_safety(supervisors, prior)))
    _write(out / "supervised.json", _sanitize({
        "schema": "splot-T0093-supervisor-evidence-v2",
        "runs": supervisors,
    }))
    metrics = _metrics(merged, fidelity, supervisors,
                       long_fidelity=long_fidelity)
    with (out / "metrics.jsonl").open("w") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False)
                         + "\n")
    ci_text = _sanitize_text(Path(args.source_ci).read_text(
        encoding="utf-8", errors="replace"))
    (out / "full-cpu-ci.txt").write_text(ci_text, encoding="utf-8")
    scripts = re.search(r"CPU scripts: (\d+)", ci_text)
    reports = re.search(r"REP reports: (\d+)", ci_text)
    pin_sha = None
    if args.pin_manifest:
        pin_sha = hashlib.sha256(
            Path(args.pin_manifest).read_bytes()).hexdigest()
    weight_digests = sorted({
        entry["rungs"][0].get("weight_digest")
        for entry in merged.values()
        if entry.get("rungs")
        and entry["rungs"][0].get("weight_digest")})
    _write(out / "environment.json", _sanitize({
        "schema": "splot-T0093-environment-v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "T0093",
        "attempt": args.attempt,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "branch": args.branch,
        "host_guard_mb": 6144,
        "supervisor_reserve_gib": 2.5,
        "python": sys.version.split()[0],
        "torch": __import__("torch").__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "mps_available": bool(__import__("torch").backends.mps.is_available()),
        "mps_used": True,
        "cuda_available": bool(__import__("torch").cuda.is_available()),
        "memorystatus_level": int(subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_level"], text=True)),
        "full_cpu": {
            "exit_code": args.full_cpu_exit,
            "scripts": int(scripts.group(1)) if scripts else None,
            "rep_reports": int(reports.group(1)) if reports else None,
            "evidence": "full-cpu-ci.txt",
        },
        "config": study.CONFIG,
        "weight_digests": weight_digests,
        "pin_manifest_sha256": pin_sha,
    }))
    if not (out / "learned-context.json").exists():
        _write(out / "learned-context.json", study.learned_context())
    if not (out / "device-backend.json").exists():
        _write(out / "device-backend.json", study.device_backend("mps"))
    for name, source in (("summary.md", args.summary),
                         ("execution.log", args.execution_log)):
        if source:
            text = _sanitize_text(Path(source).read_text(
                encoding="utf-8", errors="replace"))
            (out / name).write_text(text, encoding="utf-8")
    _write(out / "privacy-check.json", study.privacy_scan(out))
    result = study.finalize(out, args.task_commit, args.source_commit,
                            args.full_cpu_exit, out, out,
                            attempt=args.attempt,
                            limitations=(json.loads(Path(args.limitations).read_text())
                                         if args.limitations else None))
    print(json.dumps({"status": result["status"],
                      "checks": {key: value["status"]
                                 for key, value in result["checks"].items()}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
