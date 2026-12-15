#!/usr/bin/env python3
"""T0096 development calibration, frozen holdout matrix and gates.

Development seed 52 selects the salience/recency coefficients.  The selected
configuration is frozen and applied unchanged to unseen holdout seeds 61/62/63.
No outcome-dependent retuning is performed.  The full BF16 cache is the quality
reference; budgets are fractions of the qualified mixed INT8/BF16 layout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import torch  # noqa: E402

import t0096_preregister as pre  # noqa: E402
from t0094_policy import UACRConfig  # noqa: E402
from t0094_traces import make_trace, run_reference  # noqa: E402
from t0096_traces import (aggregate, evaluate, run_full_bf16_reference,  # noqa: E402
                          run_precision_arm, run_quest_resident)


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
    return ordered[min(len(ordered) - 1,
                       max(0, int(math.ceil(0.95 * len(ordered))) - 1))]


def _configs():
    return [UACRConfig(a_value=pre.FIXED["a_value"],
                       b_uncertainty=pre.FIXED["b_uncertainty"],
                       c_recent=recent,
                       d_recurrence=pre.FIXED["d_recurrence"],
                       e_salience=salience,
                       half_life=pre.FIXED["half_life"])
            for recent in pre.RECENT_GRID for salience in pre.SALIENCE_GRID]


def _cached_references(seeds, lengths, families, writer=None):
    cache = {}
    started = time.perf_counter()
    for seed in seeds:
        for family in families:
            for length in lengths:
                trace = make_trace(family, length, seed)
                bf16 = run_full_bf16_reference(trace)
                mixed = run_reference(trace)
                cache[(seed, family, length)] = (trace, bf16, mixed)
                if writer:
                    writer(f"reference {seed}/{family}/{length}",
                           time.perf_counter() - started)
    return cache


def calibrate(out_path: Path):
    configs = _configs()
    references = _cached_references(
        pre.DEV_SEEDS, pre.LENGTHS, pre.FAMILIES,
        writer=lambda label, seconds: print(label, f"{seconds:.0f}s",
                                            flush=True))
    results = []
    started = time.perf_counter()
    for index, config in enumerate(configs):
        recall_values, fmm_values, rows = [], [], []
        for family in pre.FAMILIES:
            for length in pre.LENGTHS:
                trace, bf16, _mixed = references[(pre.DEV_SEEDS[0], family,
                                                  length)]
                for fraction in pre.FRACTIONS:
                    arm = run_precision_arm(
                        trace, "demote_evict", fraction, config=config,
                        seed=pre.DEV_SEEDS[0])
                    arm_rows = evaluate(trace, bf16, arm, "demote_evict",
                                        fraction)
                    informative = [row for row in arm_rows
                                   if row["informativeness"]]
                    for row in informative:
                        if row["planted_recall"] is not None:
                            recall_values.append(row["planted_recall"])
                        fmm_values.append(row["fmm_mean"])
                    rows.append({"family": family, "length": length,
                                 "fraction": fraction,
                                 "aggregate": aggregate(arm_rows)})
        mean_recall = sum(recall_values) / max(len(recall_values), 1)
        mean_fmm = sum(fmm_values) / max(len(fmm_values), 1)
        results.append({
            "config": list(config.as_tuple()),
            "mean_recall": mean_recall, "mean_fmm": mean_fmm,
            "worst_fmm": max(fmm_values) if fmm_values else 0.0,
            "p95_fmm": _p95(fmm_values), "groups": rows})
        print(f"calibration {index + 1}/{len(configs)} "
              f"config={config.as_tuple()} recall={mean_recall:.3f} "
              f"fmm={mean_fmm:.4f} [{time.perf_counter() - started:.0f}s]",
              flush=True)
    eligible = [item for item in results if item["mean_fmm"] <= 0.05]
    pool = eligible or results
    selected = max(pool, key=lambda item: (
        item["mean_recall"], -item["mean_fmm"], -item["worst_fmm"],
        tuple(-value for value in item["config"])))
    payload = {
        "schema": "splot-T0096-dev-calibration-v1",
        "preregistration_sha256": "",
        "development_seed": pre.DEV_SEEDS[0],
        "lengths": list(pre.LENGTHS), "fractions": list(pre.FRACTIONS),
        "grid_size": len(results), "results": results,
        "selected": selected,
        "selected_config": dict(zip(
            ("a_value", "b_uncertainty", "c_recent", "d_recurrence",
             "e_salience", "half_life"), selected["config"])),
        "selection_rule": pre.SELECTION_RULE,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write(out_path, payload)
    print("selected", selected["config"], "recall", selected["mean_recall"],
          "fmm", selected["mean_fmm"], flush=True)
    return payload


def matrix(out_dir: Path, config: dict):
    groups = []
    runs = []
    started = time.perf_counter()
    seeds = (pre.DEV_SEEDS[0],) + tuple(pre.HOLDOUT_SEEDS)
    for seed in seeds:
        for family in pre.FAMILIES:
            for length in pre.LENGTHS:
                trace = make_trace(family, length, seed)
                bf16 = run_full_bf16_reference(trace)
                mixed = run_reference(trace)
                budget_fractions = pre.FRACTIONS if (
                    seed == pre.DEV_SEEDS[0] or length == 1024
                ) else pre.PRIMARY_FRACTIONS
                for arm_name in (pre.CANDIDATE_ARMS + pre.CONTROL_ARMS):
                    for fraction in budget_fractions:
                        arm = run_precision_arm(
                            trace, arm_name, fraction, config=config,
                            seed=seed)
                        rows = evaluate(trace, bf16, arm, arm_name, fraction)
                        agg = aggregate(rows)
                        groups.append({
                            "policy": arm_name, "family": family,
                            "length": length, "seed": seed,
                            "fraction": fraction, "page_size": 128,
                            "aggregate": agg,
                            "fmm_values": [row["fmm_mean"] for row in rows],
                            "recall_values": [
                                row["planted_recall"] for row in rows
                                if row["planted_recall"] is not None],
                            "caps": arm["caps"],
                            "within_cap": arm["within_cap"],
                            "admissible_all": arm["admissible_all"],
                            "inadmissible_decisions":
                                arm["inadmissible_decisions"],
                            "resident_max": arm["resident_max"],
                            "peak_kv_bytes_max": arm["peak_kv_bytes_max"],
                            "resident_max_by_lane":
                                arm["resident_max_by_lane"],
                            "demoted_pages": arm["demoted_pages"],
                            "evicted_pages": arm["evicted_pages"],
                            "token_compacted_pages":
                                arm["token_compacted_pages"],
                            "selection_seconds": arm["selection_seconds"],
                            "prefill_seconds": arm["prefill_seconds"],
                            "attended_keys": sum(arm["attended_keys"]) / max(
                                len(arm["attended_keys"]), 1),
                            "full_mixed_bytes": arm["full_mixed_bytes"],
                            "full_bf16_bytes": arm["full_bf16_bytes"],
                            "bf16_logit_nrmse_mean":
                                agg["logit_nrmse_mean"],
                            "bf16_output_nrmse_mean":
                                agg["output_nrmse_mean"],
                        })
                ablation_runs = (
                    ("demote", pre.FRACTIONS if length == 1024
                     else pre.PRIMARY_FRACTIONS),
                    ("sensitive_demote_evict", (0.5,)))
                for arm_name, fractions in ablation_runs:
                    for fraction in fractions:
                        arm = run_precision_arm(
                            trace, arm_name, fraction, config=config,
                            seed=seed)
                        rows = evaluate(trace, bf16, arm, arm_name, fraction)
                        groups.append({
                        "policy": arm_name, "family": family,
                        "length": length, "seed": seed, "fraction": fraction,
                        "page_size": 128, "aggregate": aggregate(rows),
                        "fmm_values": [row["fmm_mean"] for row in rows],
                        "recall_values": [
                            row["planted_recall"] for row in rows
                            if row["planted_recall"] is not None],
                        "caps": arm["caps"], "within_cap": arm["within_cap"],
                        "admissible_all": arm["admissible_all"],
                        "inadmissible_decisions":
                            arm["inadmissible_decisions"],
                        "resident_max": arm["resident_max"],
                        "peak_kv_bytes_max": arm["peak_kv_bytes_max"],
                        "resident_max_by_lane": arm["resident_max_by_lane"],
                        "demoted_pages": arm["demoted_pages"],
                        "evicted_pages": arm["evicted_pages"],
                        "token_compacted_pages": arm["token_compacted_pages"],
                        "selection_seconds": arm["selection_seconds"],
                        "prefill_seconds": arm["prefill_seconds"],
                        "attended_keys": sum(arm["attended_keys"]) / max(
                            len(arm["attended_keys"]), 1),
                        "full_mixed_bytes": arm["full_mixed_bytes"],
                        "full_bf16_bytes": arm["full_bf16_bytes"],
                    })
                runs.append({"family": family, "length": length, "seed": seed,
                             "reference_seconds": bf16["seconds"],
                             "mixed_reference_seconds": mixed["seconds"],
                             "total_seconds": time.perf_counter() - started})
                print(f"matrix {seed}/{family}/{length} "
                      f"[{time.perf_counter() - started:.0f}s]", flush=True)
    # Page-size sensitivity (holdout seed 61 only).
    for page_size in pre.PAGE_SENSITIVITY:
        for family in ("delayed_rare_key", "topic_switch_aba"):
            trace = make_trace(family, 1024, pre.HOLDOUT_SEEDS[0])
            bf16 = run_full_bf16_reference(trace)
            for fraction in pre.PRIMARY_FRACTIONS:
                arm = run_precision_arm(
                    trace, "demote_evict", fraction, page_size=page_size,
                    config=config, seed=pre.HOLDOUT_SEEDS[0])
                rows = evaluate(trace, bf16, arm, "demote_evict", fraction)
                groups.append({
                    "policy": "demote_evict", "family": family, "length": 1024,
                    "seed": pre.HOLDOUT_SEEDS[0], "fraction": fraction,
                    "page_size": page_size, "aggregate": aggregate(rows),
                    "fmm_values": [row["fmm_mean"] for row in rows],
                    "recall_values": [row["planted_recall"] for row in rows
                                      if row["planted_recall"] is not None],
                    "caps": arm["caps"], "within_cap": arm["within_cap"],
                    "admissible_all": arm["admissible_all"],
                    "inadmissible_decisions": arm["inadmissible_decisions"],
                    "resident_max": arm["resident_max"],
                    "peak_kv_bytes_max": arm["peak_kv_bytes_max"],
                    "resident_max_by_lane": arm["resident_max_by_lane"],
                    "demoted_pages": arm["demoted_pages"],
                    "evicted_pages": arm["evicted_pages"],
                    "token_compacted_pages": arm["token_compacted_pages"],
                    "selection_seconds": arm["selection_seconds"],
                    "prefill_seconds": arm["prefill_seconds"],
                    "attended_keys": sum(arm["attended_keys"]) / max(
                        len(arm["attended_keys"]), 1),
                    "full_mixed_bytes": arm["full_mixed_bytes"],
                    "full_bf16_bytes": arm["full_bf16_bytes"],
                })
    # Quest resident is full storage, matched compute only.
    for family in ("delayed_rare_key", "topic_switch_aba"):
        trace = make_trace(family, 1024, pre.HOLDOUT_SEEDS[0])
        bf16 = run_full_bf16_reference(trace)
        for fraction in pre.PRIMARY_FRACTIONS:
            arm = run_quest_resident(trace, fraction)
            rows = evaluate(trace, bf16, arm, "quest_resident", fraction)
            groups.append({
                "policy": "quest_resident", "family": family, "length": 1024,
                "seed": pre.HOLDOUT_SEEDS[0], "fraction": fraction,
                "page_size": 128, "aggregate": aggregate(rows),
                "fmm_values": [row["fmm_mean"] for row in rows],
                "recall_values": [row["planted_recall"] for row in rows
                                  if row["planted_recall"] is not None],
                "caps": arm["caps"], "within_cap": True,
                "admissible_all": True, "inadmissible_decisions": [],
                "resident_max": None, "peak_kv_bytes_max": None,
                "resident_max_by_lane": None, "demoted_pages": 0,
                "evicted_pages": 0, "token_compacted_pages": 0,
                "selection_seconds": arm.get("selection_seconds", 0.0),
                "prefill_seconds": arm.get("prefill_seconds", 0.0),
                "attended_keys": sum(arm["attended_keys"]) / max(
                    len(arm["attended_keys"]), 1),
                "full_mixed_bytes": None, "full_bf16_bytes": None,
                "full_storage": True,
            })
    payload = {
        "schema": "splot-T0096-utility-matrix-v1",
        "config": dict(zip(("a_value", "b_uncertainty", "c_recent",
                            "d_recurrence", "e_salience", "half_life"),
                           config.as_tuple())),
        "seeds": [pre.DEV_SEEDS[0]] + list(pre.HOLDOUT_SEEDS),
        "development_seeds": list(pre.DEV_SEEDS),
        "holdout_seeds": list(pre.HOLDOUT_SEEDS),
        "policies": list(pre.CANDIDATE_ARMS + pre.CONTROL_ARMS
                         + pre.ABLATION_ARMS + ("quest_resident",)),
        "budget_denominator": "qualified mixed INT8/BF16 full layout",
        "groups": groups, "runs": runs,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write(out_dir / "utility-matrix.json", payload)
    return payload


def _arm_summary(items):
    fmm = [value for item in items for value in item["fmm_values"]]
    recall = [value for item in items for value in item["recall_values"]]
    return {
        "groups": len(items),
        "mean_recall": sum(recall) / len(recall) if recall else None,
        "mean_fmm": sum(fmm) / len(fmm) if fmm else None,
        "p95_fmm": _p95(fmm), "worst_fmm": max(fmm) if fmm else None,
        "mean_output_nrmse": sum(item["aggregate"]["output_nrmse_mean"]
                                 for item in items) / len(items),
        "within_cap_all": all(item["within_cap"] for item in items),
        "admissible_all": all(item["admissible_all"] for item in items),
        "inadmissible_decisions": sum(
            len(item["inadmissible_decisions"]) for item in items),
    }


def gates(payload, preregistration_sha, out_dir):
    holdout = [group for group in payload["groups"]
               if group["seed"] in pre.HOLDOUT_SEEDS
               and group["page_size"] == 128
               and not group.get("full_storage")]
    summary = {}
    for fraction in pre.FRACTIONS:
        summary[str(fraction)] = {}
        for policy in (pre.CANDIDATE_ARMS + pre.CONTROL_ARMS
                       + pre.ABLATION_ARMS):
            items = [group for group in holdout
                     if group["fraction"] == fraction
                     and group["policy"] == policy]
            if items:
                summary[str(fraction)][policy] = _arm_summary(items)
    arms = {}
    for fraction in pre.PRIMARY_FRACTIONS:
        entry = summary[str(fraction)]
        for candidate_name, control_name in (
                ("demote_evict", "evict"), ("demote_token", "evict_token")):
            candidate = entry.get(candidate_name)
            sliding = entry.get("sliding")
            random = entry.get("random")
            page_control = entry.get(control_name)
            if not candidate:
                arms[f"{candidate_name}@{fraction}"] = {"status": "not_run"}
                continue
            checks = {
                "rare_recall": candidate["mean_recall"] is not None
                and candidate["mean_recall"] >= pre.GATES["rare_recall"],
                "relative_recall_sliding": sliding is not None
                and candidate["mean_recall"] >= sliding["mean_recall"],
                "relative_recall_random": random is not None
                and candidate["mean_recall"] >= random["mean_recall"],
                "relative_fmm_sliding": sliding is not None
                and candidate["mean_fmm"] <= sliding["mean_fmm"],
                "relative_fmm_random": random is not None
                and candidate["mean_fmm"] <= random["mean_fmm"],
                "p95_fmm": candidate["p95_fmm"] <= pre.GATES["p95_fmm"],
                "worst_fmm": candidate["worst_fmm"] <= pre.GATES["worst_fmm"],
                "budget_parity": candidate["within_cap_all"]
                and candidate["admissible_all"],
            }
            precision_checks = None
            if page_control:
                precision_checks = {
                    "fmm_not_worse": candidate["mean_fmm"]
                    <= page_control["mean_fmm"],
                    "recall_not_worse": candidate["mean_recall"]
                    >= page_control["mean_recall"],
                }
            arms[f"{candidate_name}@{fraction}"] = {
                "status": "passed" if all(checks.values()) else "failed",
                "checks": checks, "candidate": candidate,
                "sliding": sliding, "random": random,
                "page_control": page_control,
                "precision_first": precision_checks,
            }
        # demote only is an ablation; record admissibility explicitly.
        demote = entry.get("demote")
        arms[f"demote@{fraction}"] = {
            "status": "admissible" if demote and demote["admissible_all"]
            else "inadmissible_or_not_run",
            "summary": demote}
    cross_doc = [group["aggregate"]["cross_doc_mass_worst"]
                 for group in holdout if group["family"] == "multi_document"]
    precision_ok = all(
        item.get("precision_first") is not None
        and all(item["precision_first"].values())
        for name, item in arms.items() if "precision_first" in item)
    gate_payload = {
        "schema": "splot-T0096-utility-gates-v1",
        "preregistration_sha256": preregistration_sha,
        "holdout_seeds": list(pre.HOLDOUT_SEEDS),
        "development_seeds": list(pre.DEV_SEEDS),
        "summary": summary, "arms": arms,
        "checks": {
            "cross_document": {
                "status": "passed" if cross_doc and max(cross_doc)
                <= pre.GATES["cross_document_mass"] else "failed"
                if cross_doc else "not_run",
                "worst_mass": max(cross_doc) if cross_doc else None},
            "precision_first_relative": {
                "status": "passed" if precision_ok else "failed"},
            "compacted_go_no_go": {
                "status": "passed" if all(
                    arms.get(f"demote_token@{fraction}", {}).get("status")
                    == "passed" for fraction in pre.PRIMARY_FRACTIONS)
                else "failed"},
            "page_go_no_go": {
                "status": "passed" if all(
                    arms.get(f"demote_evict@{fraction}", {}).get("status")
                    == "passed" for fraction in pre.PRIMARY_FRACTIONS)
                else "failed"},
        },
    }
    _write(Path(out_dir) / "utility-gates.json", gate_payload)
    return gate_payload


def parity(payload, preregistration_sha, out_dir):
    main = [group for group in payload["groups"]
            if group["policy"] in (pre.CANDIDATE_ARMS + pre.CONTROL_ARMS)
            and not group.get("full_storage")]
    diagnostics = [group for group in payload["groups"]
                   if group["policy"] in pre.ABLATION_ARMS
                   or group.get("full_storage")]
    cap_map = {}
    for group in main:
        key = (group["family"], group["length"], group["seed"],
               group["fraction"], group["page_size"])
        cap_map.setdefault(key, set()).add(tuple(group["caps"]))
    violations = [{"policy": group["policy"], "family": group["family"],
                   "length": group["length"], "seed": group["seed"],
                   "fraction": group["fraction"],
                   "resident_max": group["resident_max"],
                   "caps": group["caps"]}
                  for group in main if not group["within_cap"]]
    inadmissible = [{"policy": group["policy"], "family": group["family"],
                     "length": group["length"], "seed": group["seed"],
                     "fraction": group["fraction"],
                     "decisions": group["inadmissible_decisions"]}
                    for group in main if not group["admissible_all"]]
    output = {
        "schema": "splot-T0096-full-budget-parity-v1",
        "preregistration_sha256": preregistration_sha,
        "main_groups": len(main),
        "all_within_cap": not violations,
        "all_admissible": not inadmissible,
        "cap_inconsistent": [list(key) for key, values in cap_map.items()
                             if len(values) > 1],
        "cap_parity": all(len(values) == 1 for values in cap_map.values()),
        "violations": violations, "inadmissible": inadmissible,
        "diagnostics": [
            {"policy": group["policy"], "family": group["family"],
             "length": group["length"], "seed": group["seed"],
             "fraction": group["fraction"],
             "within_cap": group["within_cap"],
             "admissible_all": group["admissible_all"],
             "inadmissible_decisions": group["inadmissible_decisions"],
             "note": "ablation; infeasibility is recorded, not substituted"}
            for group in diagnostics],
        "accounting": (
            "retained codes, scales, positions, documents, summaries, "
            "tombstones and slack; transient re-encode scratch is reported "
            "as peak_kv_bytes_max and excluded from the retained cap"),
    }
    _write(Path(out_dir) / "full-budget-parity.json", output)
    cost = {
        "schema": "splot-T0096-cost-accounting-v1",
        "groups": [{"policy": group["policy"], "family": group["family"],
                    "length": group["length"], "seed": group["seed"],
                    "fraction": group["fraction"],
                    "page_size": group["page_size"],
                    "selection_seconds": group["selection_seconds"],
                    "prefill_seconds": group["prefill_seconds"],
                    "attended_keys_mean": group["attended_keys"],
                    "resident_max": group["resident_max"],
                    "peak_kv_bytes_max": group["peak_kv_bytes_max"],
                    "cap_max": max(group["caps"]) if group["caps"] else None,
                    "demoted_pages": group["demoted_pages"],
                    "evicted_pages": group["evicted_pages"],
                    "token_compacted_pages": group["token_compacted_pages"]}
                   for group in payload["groups"]],
        "note": "CPU wall time on a shared host; no speed claim",
    }
    _write(Path(out_dir) / "cost-accounting.json", cost)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "matrix", "gates"),
                        required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    preregistration_sha = __import__("hashlib").sha256(
        Path(args.preregistration).read_bytes()).hexdigest()
    if args.mode == "calibrate":
        value = calibrate(Path(args.out))
        value["preregistration_sha256"] = preregistration_sha
        _write(Path(args.out), value)
    elif args.mode == "matrix":
        calibration = _read(Path(args.out))
        config = UACRConfig(**calibration["selected_config"])
        payload = matrix(Path(args.out_dir), config)
        payload["preregistration_sha256"] = preregistration_sha
        _write(Path(args.out_dir) / "utility-matrix.json", payload)
        gates(payload, preregistration_sha, Path(args.out_dir))
        parity(payload, preregistration_sha, Path(args.out_dir))
    else:
        payload = _read(Path(args.out_dir) / "utility-matrix.json")
        gates(payload, preregistration_sha, Path(args.out_dir))
        parity(payload, preregistration_sha, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
