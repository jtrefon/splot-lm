#!/usr/bin/env python3
"""T0094 development calibration, holdout matrix and gate assembly."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import torch  # noqa: E402

from t0094_policy import CALIBRATION_GRID, UACRConfig  # noqa: E402
from t0094_traces import (aggregate, evaluate, make_trace,  # noqa: E402
                          run_arm, run_reference)

HOLDOUT = (43, 44, 46)
POLICIES = ("sliding", "random", "h2o_like", "quest_evict", "uacr",
             "uacr_token")


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _read(path: Path):
    return json.loads(path.read_text())


def _p95(values):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1,
                max(0, int(math.ceil(0.95 * len(ordered))) - 1))
    return ordered[index]


def calibrate(out_path: Path, lengths=(1024, 4096), fractions=(0.5, 0.25)):
    from t0094_traces import FAMILIES
    traces = {}
    for family in FAMILIES:
        for length in lengths:
            trace = make_trace(family, length, 42)
            traces[(family, length)] = (trace, run_reference(trace))
    results = []
    started = time.perf_counter()
    for index, config in enumerate(CALIBRATION_GRID):
        recall_values, fmm_values, rows = [], [], []
        family_recall, family_fmm = {}, {}
        for (family, length), (trace, reference) in traces.items():
            for fraction in fractions:
                arm = run_arm(trace, "uacr", fraction, config=config,
                              seed=42)
                arm_rows = evaluate(trace, reference, arm, "uacr", fraction)
                informative = [row for row in arm_rows
                               if row["informativeness"]]
                for row in informative:
                    if row["planted_recall"] is not None:
                        recall_values.append(row["planted_recall"])
                        family_recall.setdefault(family, []).append(
                            row["planted_recall"])
                    fmm_values.append(row["fmm_mean"])
                    family_fmm.setdefault(family, []).append(row["fmm_mean"])
                rows.append({"family": family, "length": length,
                             "fraction": fraction,
                             "aggregate": aggregate(arm_rows)})
        mean_recall = sum(recall_values) / max(len(recall_values), 1)
        mean_fmm = sum(fmm_values) / max(len(fmm_values), 1)
        results.append({
            "config": config.as_tuple(),
            "mean_recall": mean_recall,
            "mean_fmm": mean_fmm,
            "worst_fmm": max(fmm_values) if fmm_values else 0.0,
            "p95_fmm": _p95(fmm_values),
            "family_recall": {key: sum(value) / len(value)
                              for key, value in family_recall.items()},
            "family_fmm": {key: sum(value) / len(value)
                           for key, value in family_fmm.items()},
            "groups": rows,
            "elapsed_seconds": 0.0,
        })
        print(f"calibration {index + 1}/{len(CALIBRATION_GRID)} "
              f"config={config.as_tuple()} recall={mean_recall:.3f} "
              f"fmm={mean_fmm:.4f} [{time.perf_counter() - started:.0f}s]",
              flush=True)
    eligible = [item for item in results if item["mean_fmm"] <= 0.05]
    if not eligible:
        eligible = results
    selected = max(eligible, key=lambda item: (
        item["mean_recall"], -item["mean_fmm"], -item["worst_fmm"],
        tuple(-value for value in item["config"])))
    payload = {
        "schema": "splot-T0094-dev-calibration-v1",
        "seed": 42, "lengths": list(lengths),
        "fractions": list(fractions),
        "selection_rule": ("maximize mean planted recall subject to "
                           "mean future-missed-mass <= 0.05; tie-break lower "
                           "mean FMM, lower worst FMM, lexicographic"),
        "grid_size": len(results),
        "results": results,
        "selected": selected,
        "selected_config": dict(zip(
            ("a_value", "b_uncertainty", "c_recent", "d_recurrence",
             "e_salience", "half_life"), selected["config"])),
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write(out_path, payload)
    print("selected", selected["config"], "recall", selected["mean_recall"],
          "fmm", selected["mean_fmm"], flush=True)
    return payload


def _worker_command(worker: Path, args, out: Path):
    command = [sys.executable, str(worker), "--family", args.family,
               "--length", str(args.length), "--seed", str(args.seed),
               "--policies", ",".join(args.policies),
               "--budgets", ",".join(str(item) for item in args.budgets),
               "--page-size", str(args.page_size), "--out", str(out)]
    for name, value in args.config.items():
        command.extend(["--" + name.replace("_", "-"), str(value)])
    return command


def matrix(worker: Path, scratch: Path, out_dir: Path, config: dict,
           with_quest: bool = True):
    from t0094_traces import FAMILIES
    runs = []
    scratch.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    def run(family, length, seed, policies, budgets, page_size=128):
        out = scratch / f"worker-{family}-{length}-{seed}-{page_size}.json"
        log = out.with_suffix(".log")
        args = argparse.Namespace(family=family, length=length, seed=seed,
                                  policies=list(policies),
                                  budgets=list(budgets), page_size=page_size,
                                  config=config)
        command = _worker_command(worker, args, out)
        with log.open("w") as handle:
            process = subprocess.run(command, cwd=ROOT, env={
                **os.environ, "PYTHONPATH": os.pathsep.join(
                    (str(ROOT / "src"), str(ROOT / "tools"))),
                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "PYTHONUNBUFFERED": "1"}, stdout=handle,
                stderr=subprocess.STDOUT, timeout=1800)
        if process.returncode:
            raise RuntimeError(f"worker failed {family} {length} {seed}: "
                               f"{log}")
        runs.append(_read(out))
    for family in FAMILIES:
        for seed in (42,) + HOLDOUT:
            run(family, 1024, seed, POLICIES, (1.0, 0.75, 0.5, 0.25))
        for seed in (42,) + HOLDOUT:
            budgets = (0.5, 0.25) if seed != 42 else (1.0, 0.75, 0.5, 0.25)
            run(family, 4096, seed, POLICIES, budgets)
    # Page-size sensitivity.
    for page_size in (64, 128, 256, 1024):
        run("delayed_rare_key", 1024, 43, ("sliding", "uacr"), (0.5,),
            page_size=page_size)
        run("topic_switch_aba", 1024, 43, ("sliding", "uacr"), (0.5,),
            page_size=page_size)
    # Precision-demotion diagnostic, no new storage tier.
    for seed in (42, 43):
        for family in ("delayed_rare_key", "cross_topic_composition"):
            run(family, 1024, seed, ("uacr_demote", "sliding_demote"),
                (0.5,))
    # Quest resident comparison at matched compute (100% memory).
    if with_quest:
        for seed in (42, 43):
            for family in ("delayed_rare_key", "topic_switch_aba"):
                run(family, 1024, seed, ("quest_resident",), (0.5, 0.25))
    groups = []
    for run_data in runs:
        for group in run_data["groups"]:
            group = dict(group)
            group.update({"family": run_data["family"],
                          "length": run_data["length"],
                          "seed": run_data["seed"],
                          "chunk_size": run_data["chunk_size"],
                          "worker_probes": run_data["probes"],
                          "worker_plant_positions":
                              run_data["plant_positions"]})
            groups.append(group)
    payload = {
        "schema": "splot-T0094-utility-matrix-v1",
        "config": config, "seeds": [42] + list(HOLDOUT),
        "policies": list(POLICIES), "groups": groups,
        "runs": [{"family": item["family"], "length": item["length"],
                  "seed": item["seed"], "page_size": item["page_size"],
                  "reference_seconds": item["reference_seconds"],
                  "total_seconds": item["total_seconds"],
                  "worst_rows": item["worst_rows"]} for item in runs],
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write(out_dir / "utility-matrix.json", payload)
    return payload


def gates(payload, out_dir: Path):
    holdout = [group for group in payload["groups"]
               if group["seed"] in HOLDOUT]
    selected = {}
    for group in holdout:
        key = (group["fraction"], group["policy"])
        selected.setdefault(key, []).append(group)
    summary = {}
    for fraction in (1.0, 0.75, 0.5, 0.25):
        summary[str(fraction)] = {}
        for policy in POLICIES:
            items = selected.get((fraction, policy), [])
            if not items:
                continue
            fmm_values = [value for item in items
                          for value in item.get("fmm_values", [])]
            recall_values = [value for item in items
                             for value in item.get("recall_values", [])]
            summary[str(fraction)][policy] = {
                "groups": len(items),
                "mean_recall": (sum(recall_values) / len(recall_values)
                                if recall_values else None),
                "mean_fmm": (sum(fmm_values) / len(fmm_values)
                             if fmm_values else None),
                "p95_fmm": _p95(fmm_values),
                "worst_fmm": max(fmm_values) if fmm_values else None,
                "mean_output_nrmse": sum(
                    item["aggregate"]["output_nrmse_mean"]
                    for item in items) / len(items),
                "within_cap_all": all(item["within_cap"] for item in items),
                "admissible_all": all(item["admissible_all"]
                                      for item in items),
            }
    gates = {}
    for fraction in (0.5, 0.25):
        entry = summary[str(fraction)]
        arms = {}
        for name in ("uacr", "uacr_token"):
            candidate = entry.get(name)
            sliding = entry.get("sliding")
            random = entry.get("random")
            if not candidate:
                arms[name] = {"status": "not_run"}
                continue
            checks = {
                "rare_recall": candidate["mean_recall"] is not None
                and candidate["mean_recall"] >= 0.95,
                "relative_recall_sliding": sliding is not None
                and candidate["mean_recall"] >= sliding["mean_recall"],
                "relative_recall_random": random is not None
                and candidate["mean_recall"] >= random["mean_recall"],
                "relative_fmm_sliding": sliding is not None
                and candidate["mean_fmm"] <= sliding["mean_fmm"],
                "relative_fmm_random": random is not None
                and candidate["mean_fmm"] <= random["mean_fmm"],
                "p95_fmm": candidate["p95_fmm"] <= 0.05,
                "worst_fmm": candidate["worst_fmm"] <= 0.10,
                "budget_parity": candidate["within_cap_all"],
            }
            arms[name] = {
                "status": "passed" if all(checks.values()) else "failed",
                "checks": checks, "candidate": candidate,
                "sliding": sliding, "random": random,
            }
        gates[str(fraction)] = {
            "page_arm": arms["uacr"],
            "compacted_arm": arms["uacr_token"],
            "status": ("passed" if arms["uacr_token"].get("status") == "passed"
                       else "failed"),
        }
    cross_doc = [group["aggregate"]["cross_doc_mass_worst"]
                 for group in holdout
                 if group["family"] == "multi_document"]
    gates["cross_document"] = {
        "status": "passed" if cross_doc and max(cross_doc) <= 1e-6
        else "failed" if cross_doc else "not_run",
        "worst_mass": max(cross_doc) if cross_doc else None,
    }
    page_parity = {}
    for group in payload["groups"]:
        if group["policy"] not in POLICIES or group.get("caps") is None:
            continue
        key = (group["family"], group["length"], group["seed"],
               group["fraction"])
        page_parity.setdefault(key, set()).add(tuple(group["caps"]))
    gates["cap_parity"] = {
        "status": "passed" if all(len(value) <= 1
                                  for value in page_parity.values())
        else "failed",
        "inconsistent": [list(key) for key, value in page_parity.items()
                         if len(value) > 1],
    }
    _write(out_dir / "utility-gates.json",
           {"schema": "splot-T0094-utility-gates-v1", "summary": summary,
            "gates": gates,
            "holdout_seeds": list(HOLDOUT),
            "calibration_seed": 42})
    _write(out_dir / "cost-accounting.json", {
        "schema": "splot-T0094-cost-accounting-v1",
        "groups": [{"family": group["family"], "length": group["length"],
                    "seed": group["seed"], "fraction": group["fraction"],
                    "policy": group["policy"],
                    "selection_seconds": group["selection_seconds"],
                    "prefill_seconds": group["prefill_seconds"],
                    "attended_keys_mean": group["attended_keys_mean"],
                    "resident_max": group["resident_max"],
                    "cap_max": group["cap_max"],
                    "evicted_pages": group["evicted_pages"],
                    "demoted_pages": group["demoted_pages"],
                    "arm_seconds": group["arm_seconds"]}
                   for group in payload["groups"]],
    })
    main_groups = [group for group in payload["groups"]
                   if group["policy"] in POLICIES]
    diagnostic_groups = [group for group in payload["groups"]
                         if group["policy"] not in POLICIES]
    _write(out_dir / "full-budget-parity.json", {
        "schema": "splot-T0094-full-budget-parity-v1",
        "all_within_cap": all(group["within_cap"]
                              for group in main_groups),
        "all_admissible": all(group["admissible_all"]
                              for group in main_groups),
        "diagnostic_within_cap": all(group["within_cap"]
                                     for group in diagnostic_groups),
        "diagnostic_inadmissible": [
            {"family": group["family"], "length": group["length"],
             "seed": group["seed"], "fraction": group["fraction"],
             "policy": group["policy"],
             "decisions": group["inadmissible_decisions"]}
            for group in diagnostic_groups
            if not group["admissible_all"]],
        "diagnostic_policy": "demotion arms are a separate precision diagnostic; infeasible cap decisions are recorded, not substituted",
        "violations": [{"family": group["family"],
                        "length": group["length"],
                        "seed": group["seed"],
                        "fraction": group["fraction"],
                        "policy": group["policy"],
                        "resident_max": group["resident_max"],
                        "cap_max": group["cap_max"]}
                       for group in payload["groups"]
                       if not group["within_cap"]],
        "inadmissible": [{"family": group["family"],
                          "length": group["length"],
                          "seed": group["seed"],
                          "fraction": group["fraction"],
                          "policy": group["policy"],
                          "decisions": group["inadmissible_decisions"]}
                         for group in payload["groups"]
                         if not group["admissible_all"]],
    })
    return gates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "matrix", "gates"),
                        required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--worker", default=str(ROOT / "tools" /
                                                "t0094_worker.py"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    if args.mode == "calibrate":
        calibrate(Path(args.out))
    elif args.mode == "matrix":
        calibration = _read(Path(args.out))
        config = calibration["selected_config"]
        payload = matrix(Path(args.worker), Path(args.scratch),
                         Path(args.out_dir), config)
        gates(payload, Path(args.out_dir))
    else:
        payload = _read(Path(args.out_dir) / "utility-matrix.json")
        gates(payload, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
