#!/usr/bin/env python3
"""T0094 bounded CPU trace worker: one family/length/seed trajectory."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from t0094_traces import (aggregate, evaluate, make_trace, run_arm,
                          run_quest_resident)
from t0094_policy import UACRConfig


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def run(args):
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    trace = make_trace(args.family, args.length, args.seed)
    reference = run_reference = None
    from t0094_traces import run_reference
    reference = run_reference(trace)
    config = UACRConfig(a_value=args.a_value, b_uncertainty=args.b_uncertainty,
                        c_recent=args.c_recent,
                        d_recurrence=args.d_recurrence,
                        e_salience=args.e_salience,
                        half_life=args.half_life)
    groups = []
    rows = []
    for fraction in args.budgets:
        for policy in args.policies:
            mode = "demote" if policy.endswith("_demote") else "evict"
            arm_started = time.perf_counter()
            if policy == "quest_resident":
                arm = run_quest_resident(trace, fraction,
                                         page_size=args.page_size)
            else:
                arm = run_arm(trace, policy, fraction,
                              page_size=args.page_size, config=config,
                              seed=args.seed, mode=mode)
            scale = arm.get("scale", 1.0)
            if scale != 1.0:
                # Demotion arms reach the same byte cap with a smaller
                # share of pages; keep the nominal fraction label.
                pass
            arm_rows = evaluate(trace, reference, arm, policy, fraction)
            rows.extend(arm_rows)
            agg = aggregate(arm_rows)
            probes = sorted(arm["probes"])
            resident = [arm["probes"][position][lane]["resident_bytes"]
                        for position in probes
                        for lane in arm["probes"][position]]
            caps = [arm["probes"][position][lane]["cap_bytes"]
                    for position in probes
                    for lane in arm["probes"][position]]
            admitted = [step.get("admissible", True) for step in arm["steps"]]
            groups.append({
                "policy": policy, "fraction": fraction, "mode": mode,
                "page_size": args.page_size,
                "aggregate": agg, "probes": probes,
                "caps": arm.get("caps"), "resident_max": max(resident),
                "cap_max": max(caps),
                "within_cap": max(resident) <= max(caps),
                "admissible_all": all(admitted) if admitted else True,
                "inadmissible_decisions": sum(1 for item in admitted
                                              if not item),
                "selection_seconds": arm.get("selection_seconds"),
                "prefill_seconds": arm.get("prefill_seconds"),
                "evicted_pages": arm.get("evicted_pages"),
                "demoted_pages": sum(len(step.get("demoted_pages", []))
                                     for step in arm["steps"]),
                "attended_keys_mean": (sum(arm.get("attended_keys", []))
                                        / max(len(arm.get("attended_keys", [])),
                                              1)),
                "row_count": len(arm_rows),
                "fmm_values": [row["fmm_mean"] for row in arm_rows
                               if row["informativeness"]],
                "output_nrmse_values": [row["nrmse"] for row in arm_rows
                                        if row["informativeness"]],
                "recall_values": [row["planted_recall"] for row in arm_rows
                                  if row["informativeness"]
                                  and row["planted_recall"] is not None],
                "arm_seconds": time.perf_counter() - arm_started,
                "blocked": arm.get("blocked"),
            })
    worst = sorted(rows, key=lambda row: row["fmm_worst"], reverse=True)[:20]
    payload = {
        "schema": "splot-T0094-trace-worker-v1",
        "family": args.family, "length": args.length, "seed": args.seed,
        "page_size": args.page_size, "chunk_size": trace["chunk_size"],
        "probes": trace["probes"], "plant_positions": trace["plant_positions"],
        "reference_seconds": reference["seconds"],
        "groups": groups,
        "worst_rows": worst,
        "total_seconds": time.perf_counter() - started,
        "config": config.as_tuple(),
    }
    _write(Path(args.out), payload)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--policies", default="sliding,random,h2o_like,uacr")
    parser.add_argument("--budgets", default="1.0,0.75,0.5,0.25")
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--a-value", type=float, default=0.5)
    parser.add_argument("--b-uncertainty", type=float, default=0.25)
    parser.add_argument("--c-recent", type=float, default=0.5)
    parser.add_argument("--d-recurrence", type=float, default=0.25)
    parser.add_argument("--e-salience", type=float, default=0.5)
    parser.add_argument("--half-life", type=float, default=512.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    args.policies = [item for item in args.policies.split(",") if item]
    args.budgets = [float(item) for item in args.budgets.split(",") if item]
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
