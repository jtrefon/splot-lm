#!/usr/bin/env python3
"""Aggregate T0093 paired fidelity runs into a per-cell gate matrix.

The gate is evaluated per (length, workload, seed) cell and never pooled.  A
codec is qualified only when every required cell has the predeclared repeat
count and every measured row passes attention nRMSE, per-head cosine, final
logit nRMSE, finiteness and the physical BF16-relative storage bound.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

REQUIRED_LENGTHS = (4096, 16384)
REQUIRED_WORKLOADS = ("uniform", "mixed", "outlier")
REQUIRED_SEEDS = (42, 43, 44)
MIN_SELECTION_REPEATS = 3
ATTENTION_NRMSE_MAX = 0.10
ATTENTION_COSINE_MIN = 0.99
LOGIT_NRMSE_MAX = 0.10
STORAGE_RATIO_MAX = 0.60
CANDIDATE_ARMS = ("fp8g64", "fp8g32", "fp8g16", "int8g64", "int8g32",
                  "int8g16")


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def load_supervisors(directory: Path):
    failures = []
    for path in sorted(Path(directory).glob("**/supervised.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if data.get("status") != "completed":
            failures.append({
                "file": path.parent.name,
                "status": "failed",
                "error": data.get("violation") or data.get("reason")
                or "supervisor did not complete",
                "length": data.get("last_progress", {}).get("rung")
                if data.get("last_progress") else None,
                "workload": None,
                "seed": None,
                "repeat": None,
            })
    return failures


def load_runs(directory: Path):
    runs = []
    for path in sorted(Path(directory).glob("**/fidelity-*.json")):
        data = json.loads(path.read_text())
        if data.get("schema") != "splot-T0093-fidelity-v2":
            continue
        if data.get("status") != "passed":
            runs.append({"file": path.name, "status": "failed",
                         "error": data.get("error"),
                         "length": data.get("length"),
                         "workload": data.get("workload"),
                         "seed": data.get("seed"),
                         "repeat": data.get("repeat")})
            continue
        data["file"] = path.name
        runs.append(data)
    return runs


def _row(run, arm, record):
    gate = record.get("gate", {})
    return {
        "file": run["file"],
        "length": run["length"],
        "workload": run["workload"],
        "seed": run["seed"],
        "repeat": run["repeat"],
        "repeat_kind": run.get("repeat_kind"),
        "arm": arm,
        "dtype": record["spec"]["dtype"],
        "group_size": record["spec"]["group_size"],
        "scale_dtype": record["spec"]["scale_dtype"],
        "passed": bool(gate.get("passed")),
        "attention_nrmse": gate.get("attention_nrmse"),
        "attention_position_nrmse": gate.get("attention_position_nrmse"),
        "attention_min_cosine": gate.get("attention_min_cosine"),
        "attention_position_min_cosine": gate.get(
            "attention_position_min_cosine"),
        "logit_nrmse": gate.get("logit_nrmse"),
        "storage_ratio": gate.get("storage_ratio"),
        "finite": gate.get("finite"),
        "seconds": record.get("seconds"),
        "cache_bytes": record.get("cache_bytes"),
        "bf16_cache_bytes": run.get("arms", {}).get(
            "bf16", {}).get("cache_bytes"),
        "counters": record.get("counters"),
    }


def build_matrix(runs, supervisor_failures=None, *, required_lengths=REQUIRED_LENGTHS,
                 required_workloads=REQUIRED_WORKLOADS,
                 required_seeds=REQUIRED_SEEDS, selection_seed=42,
                 selection_repeats=MIN_SELECTION_REPEATS, arm_filter=None,
                 holdout_seed=None, holdout_arms=()):
    rows = []
    failed_runs = [run for run in runs if run.get("status") == "failed"]
    failed_runs.extend(supervisor_failures or [])
    for run in runs:
        if run.get("status") == "failed":
            continue
        for arm, record in run.get("arms", {}).items():
            if arm == "bf16":
                continue
            rows.append(_row(run, arm, record))
    if arm_filter:
        rows = [row for row in rows if row["arm"] in arm_filter]
    cells = {}
    for row in rows:
        key = (row["length"], row["workload"], row["seed"])
        cells.setdefault((row["arm"], key), []).append(row)
    arms = sorted({row["arm"] for row in rows})
    summary = {}
    qualified = []
    holdout_arms = set(holdout_arms)
    for arm in arms:
        seeds = list(required_seeds)
        if holdout_seed is not None and arm in holdout_arms:
            seeds.append(holdout_seed)
        required = [(length, workload, seed)
                    for length in required_lengths
                    for workload in required_workloads
                    for seed in seeds]
        arm_rows = [row for row in rows if row["arm"] == arm]
        per_cell = {}
        complete = True
        all_passed = True
        for cell in required:
            values = cells.get((arm, cell), [])
            minimum = (selection_repeats if cell[2] == selection_seed else 1)
            present = len({value["repeat"] for value in values}) >= minimum
            passed = bool(values) and all(value["passed"] for value in values)
            complete = complete and present
            all_passed = all_passed and passed
            per_cell[f"{cell[0]}/{cell[1]}/s{cell[2]}"] = {
                "rows": len(values),
                "repeats": sorted({value["repeat"] for value in values}),
                "required_repeats": minimum,
                "present": present,
                "passed": passed,
            }
        storage_ok = all(
            (row["storage_ratio"] is not None
             and row["storage_ratio"] <= STORAGE_RATIO_MAX)
            for row in arm_rows)
        arm_qualified = complete and all_passed and storage_ok
        if arm_qualified:
            qualified.append(arm)
        summary[arm] = {
            "rows": len(arm_rows),
            "required_seeds": seeds,
            "cells": per_cell,
            "complete": complete,
            "all_measured_rows_passed": all_passed,
            "storage_ok": storage_ok,
            "qualified": arm_qualified,
            "worst_attention_nrmse": max(
                (row["attention_nrmse"] for row in arm_rows
                 if row["attention_nrmse"] is not None),
                default=None),
            "worst_position_attention_nrmse": max(
                (row["attention_position_nrmse"] for row in arm_rows
                 if row["attention_position_nrmse"] is not None),
                default=None),
            "worst_logit_nrmse": max(
                (row["logit_nrmse"] for row in arm_rows
                 if row["logit_nrmse"] is not None),
                default=None),
            "min_attention_cosine": min(
                (row["attention_min_cosine"] for row in arm_rows
                 if row["attention_min_cosine"] is not None),
                default=None),
            "min_position_attention_cosine": min(
                (row["attention_position_min_cosine"] for row in arm_rows
                 if row["attention_position_min_cosine"] is not None),
                default=None),
            "max_storage_ratio": max(
                (row["storage_ratio"] for row in arm_rows
                 if row["storage_ratio"] is not None),
                default=None),
            "mean_logit_nrmse": statistics.fmean(
                row["logit_nrmse"] for row in arm_rows
                if row["logit_nrmse"] is not None)
            if any(row["logit_nrmse"] is not None for row in arm_rows)
            else None,
            "mean_seconds": statistics.fmean(
                row["seconds"] for row in arm_rows
                if row["seconds"] is not None)
            if any(row["seconds"] is not None for row in arm_rows)
            else None,
        }
    measured_failure = any(not row["passed"] for row in rows)
    if qualified:
        status = "passed"
    elif measured_failure:
        status = "failed"
    else:
        status = "blocked"
    if qualified:
        fp8 = [arm for arm in qualified if arm.startswith("fp8")]
        pool = fp8 or [arm for arm in qualified if arm.startswith("int8")]
        selected = sorted(
            pool,
            key=lambda arm: (
                summary[arm]["max_storage_ratio"] or 1.0,
                summary[arm]["worst_logit_nrmse"] or 1.0,
                summary[arm]["mean_seconds"] or float("inf")))[0]
        selection = {"arm": selected, "label": "QUALIFIED",
                     "reason": "all required cells passed"}
    else:
        selected = "fp8g64" if "fp8g64" in summary else (
            arms[0] if arms else None)
        selection = {
            "arm": selected,
            "label": "UNQUALIFIED-FIDELITY",
            "reason": (
                "No FP8/INT8 arm passed every required 4K/16K workload and "
                "seed cell; the reviewed engineering-only diagnostic lane "
                "uses original FP8 group64. No quality claim is made."),
        }
    return {
        "schema": "splot-T0093-fidelity-matrix-v2",
        "runs": len(runs),
        "failed_runs": failed_runs,
        "weight_digests": sorted({
            run.get("weight_digest") for run in runs
            if run.get("weight_digest")}),
        "config_sha256": sorted({
            run.get("config_sha256") for run in runs
            if run.get("config_sha256")}),
        "rows": rows,
        "required_cells": [
            {"length": length, "workload": workload, "seed": seed}
            for length in required_lengths
            for workload in required_workloads
            for seed in required_seeds],
        "holdout": {
            "seed": holdout_seed,
            "arms": sorted(holdout_arms),
        },
        "thresholds": {
            "attention_nrmse_max": ATTENTION_NRMSE_MAX,
            "attention_cosine_min": ATTENTION_COSINE_MIN,
            "logit_nrmse_max": LOGIT_NRMSE_MAX,
            "storage_ratio_max": STORAGE_RATIO_MAX,
            "min_selection_repeats": selection_repeats,
        },
        "summary": summary,
        "qualified_arms": qualified,
        "gate": {
            "status": status,
            "qualified": bool(qualified),
            "measured_failure": measured_failure,
        },
        "selection": selection,
    }


def packed_memory(runs, arm_filter=None):
    rows = []
    for run in runs:
        if run.get("status") == "failed":
            continue
        arms = run.get("arms", {})
        reference = arms.get("bf16", {}).get("cache_bytes")
        for arm, record in arms.items():
            if arm == "bf16":
                continue
            if arm_filter and arm not in arm_filter:
                continue
            rows.append({
                "length": run["length"],
                "workload": run["workload"],
                "seed": run["seed"],
                "repeat": run["repeat"],
                "arm": arm,
                "dtype": record["spec"]["dtype"],
                "group_size": record["spec"]["group_size"],
                "scale_dtype": record["spec"]["scale_dtype"],
                "cache_bytes": record["cache_bytes"],
                "bytes_per_token": record["cache_bytes"] / run["length"],
                "bf16_cache_bytes": reference,
                "ratio_to_bf16": (
                    record["cache_bytes"] / reference
                    if reference else None),
            })
    summary = {}
    for row in rows:
        key = (row["length"], row["arm"])
        summary.setdefault(key, []).append(row)
    summary_rows = []
    for (length, arm), values in sorted(summary.items()):
        summary_rows.append({
            "length": length,
            "arm": arm,
            "cache_bytes_median": statistics.median(
                value["cache_bytes"] for value in values),
            "bytes_per_token": statistics.median(
                value["bytes_per_token"] for value in values),
            "ratio_to_bf16_max": max(
                value["ratio_to_bf16"] for value in values
                if value["ratio_to_bf16"] is not None),
        })
    qualified = [row for row in summary_rows
                 if row["arm"].startswith(("int8", "fp8"))]
    return {
        "schema": "splot-T0093-packed-memory-v2",
        "rows": rows,
        "summary": summary_rows,
        "fp8_under_60_percent": all(
            row["ratio_to_bf16_max"] <= STORAGE_RATIO_MAX
            for row in summary_rows if row["arm"] != "bf16"),
        "qualified_under_60_percent": bool(qualified) and all(
            row["ratio_to_bf16_max"] <= STORAGE_RATIO_MAX
            for row in qualified),
    }


def _matrix_rows(runs, arm_filter=None):
    rows = []
    for run in runs:
        if run.get("status") == "failed":
            continue
        for arm, record in run.get("arms", {}).items():
            if arm == "bf16":
                continue
            if arm_filter and arm not in arm_filter:
                continue
            rows.append(_row(run, arm, record))
    return rows


def long_context_matrix(runs, *, lengths=(32768, 65536, 131072),
                        seeds=(45, 46),
                        workloads=REQUIRED_WORKLOADS):
    """Evaluate the paired-fidelity extension separately from 4K/16K.

    A length is qualified only when every predeclared (workload, seed) cell is
    present and passes.  No cell is pooled and a shorter qualification is never
    promoted to a longer context.
    """
    rows = _matrix_rows(runs)
    arms = sorted({row["arm"] for row in rows})
    summary = {}
    ordered = sorted(lengths)
    for arm in arms:
        arm_rows = [row for row in rows if row["arm"] == arm]
        per_length = {}
        contiguous = 0
        all_complete = True
        any_measured_failure = False
        previous_passed = True
        for length in ordered:
            cells = {}
            for workload in workloads:
                for seed in seeds:
                    values = [row for row in arm_rows
                              if row["length"] == length
                              and row["workload"] == workload
                              and row["seed"] == seed]
                    present = bool(values)
                    passed = present and all(value["passed"] for value in values)
                    cells[f"{workload}/s{seed}"] = {
                        "rows": len(values),
                        "present": present,
                        "passed": passed,
                    }
                    all_complete = all_complete and present
                    any_measured_failure = any_measured_failure or (
                        present and not passed)
            complete = all(item["present"] for item in cells.values())
            passed = complete and all(item["passed"]
                                      for item in cells.values())
            storage_ok = all(
                (row["storage_ratio"] is not None
                 and row["storage_ratio"] <= STORAGE_RATIO_MAX)
                for row in arm_rows if row["length"] == length)
            per_length[str(length)] = {
                "cells": cells,
                "complete": complete,
                "passed": bool(passed and storage_ok),
                "worst_attention_nrmse": max(
                    (row["attention_nrmse"] for row in arm_rows
                     if row["length"] == length
                     and row["attention_nrmse"] is not None),
                    default=None),
                "min_attention_cosine": min(
                    (row["attention_min_cosine"] for row in arm_rows
                     if row["length"] == length
                     and row["attention_min_cosine"] is not None),
                    default=None),
                "worst_logit_nrmse": max(
                    (row["logit_nrmse"] for row in arm_rows
                     if row["length"] == length
                     and row["logit_nrmse"] is not None),
                    default=None),
                "max_storage_ratio": max(
                    (row["storage_ratio"] for row in arm_rows
                     if row["length"] == length
                     and row["storage_ratio"] is not None),
                    default=None),
            }
            if passed and storage_ok and previous_passed:
                contiguous = length
            if not (passed and storage_ok):
                previous_passed = False
        summary[arm] = {
            "rows": len(arm_rows),
            "lengths": per_length,
            "complete": all_complete,
            "max_passed_length": contiguous,
            "measured_failure": any_measured_failure,
        }
    complete = bool(summary) and all(item["complete"]
                                     for item in summary.values())
    measured_failure = any(item["measured_failure"]
                           for item in summary.values())
    max_passed = max((item["max_passed_length"]
                      for item in summary.values()), default=0)
    status = "failed" if measured_failure else (
        "passed" if max_passed == max(lengths) else "blocked")
    return {
        "schema": "splot-T0093-long-fidelity-v1",
        "runs": len(runs),
        "failed_runs": [run for run in runs
                        if run.get("status") == "failed"],
        "lengths": list(lengths),
        "seeds": list(seeds),
        "workloads": list(workloads),
        "rows": rows,
        "summary": summary,
        "max_passed_length": max_passed,
        "gate": {
            "status": status,
            "complete": complete,
            "measured_failure": measured_failure,
        },
        "thresholds": {
            "attention_nrmse_max": ATTENTION_NRMSE_MAX,
            "attention_cosine_min": ATTENTION_COSINE_MIN,
            "logit_nrmse_max": LOGIT_NRMSE_MAX,
            "storage_ratio_max": STORAGE_RATIO_MAX,
        },
    }


def engineering_diagnostic(matrix, capacity_diagnostic_arm="fp8g64"):
    selection = matrix["selection"]
    qualified = matrix["qualified_arms"]
    capacity_label = ("QUALIFIED" if capacity_diagnostic_arm in qualified
                      else "UNQUALIFIED-FIDELITY")
    return {
        "schema": "splot-T0093-engineering-diagnostic-v2",
        "fidelity_gate_status": matrix["gate"]["status"],
        "qualified_arms": qualified,
        "fidelity_selection": selection,
        "capacity_diagnostic_arm": capacity_diagnostic_arm,
        "capacity_diagnostic_label": capacity_label,
        # Keep the legacy keys pointing at the capacity lane, not at a
        # shorter-context fidelity selection.
        "selected_arm": capacity_diagnostic_arm,
        "label": capacity_label,
        "reason": (
            "The capacity lane is reported separately from the paired "
            "fidelity selection. FP8 diagnostic capacity is "
            "UNQUALIFIED-FIDELITY unless that exact arm passed every "
            "required fidelity cell."),
        "frontier_claim": (
            "Actual contiguous capacity only; not a qualified quantisation "
            "option, not trained quality and not quality-equivalent context."
            if capacity_label == "UNQUALIFIED-FIDELITY"
            else "Qualified paired-fidelity codec for actual contiguous "
                 "capacity."),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--long-runs", default=None)
    parser.add_argument("--capacity-diagnostic-arm", default="fp8g64")
    parser.add_argument("--arms", default=None,
                        help="comma-separated target arm filter")
    parser.add_argument("--required-seeds", default="42,43,44")
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--selection-repeats", type=int,
                        default=MIN_SELECTION_REPEATS)
    parser.add_argument("--holdout-seed", type=int, default=None)
    parser.add_argument("--holdout-arms", default=None,
                        help="comma-separated arms that also require holdout")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(Path(args.runs))
    arm_filter = (set(value for value in args.arms.split(",") if value)
                  if args.arms else None)
    holdout_arms = (set(value for value in args.holdout_arms.split(",") if value)
                    if args.holdout_arms else set())
    matrix = build_matrix(
        runs, load_supervisors(Path(args.runs)),
        required_seeds=tuple(int(value) for value in
                             args.required_seeds.split(",") if value),
        selection_seed=args.selection_seed,
        selection_repeats=args.selection_repeats,
        arm_filter=arm_filter, holdout_seed=args.holdout_seed,
        holdout_arms=holdout_arms)
    _write(out / "quant-fidelity.json", matrix)
    _write(out / "packed-memory.json", packed_memory(runs, arm_filter))
    _write(out / "engineering-diagnostic.json",
           engineering_diagnostic(
               matrix, capacity_diagnostic_arm=args.capacity_diagnostic_arm))
    if args.long_runs:
        long_runs = load_runs(Path(args.long_runs))
        long_matrix = long_context_matrix(long_runs)
        _write(out / "long-context-fidelity.json", long_matrix)
        _write(out / "packed-memory-long.json",
               packed_memory(long_runs, arm_filter))
    print(json.dumps({
        "runs": matrix["runs"],
        "gate": matrix["gate"],
        "qualified": matrix["qualified_arms"],
        "selection": matrix["selection"],
        "long_gate": (long_matrix["gate"]
                      if args.long_runs else None),
        "max_passed_length": (long_matrix["max_passed_length"]
                              if args.long_runs else None),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
