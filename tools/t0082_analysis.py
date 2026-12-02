"""T0082 matched 6/12/24M trajectory analysis."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

THRESHOLDS = ("6000000", "12000000", "final")
ARMS = ("I0", "I1")


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def bootstrap(values, samples=2000, seed=42):
    if not values:
        return None
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(values, k=len(values)))
             for _ in range(samples)]
    means.sort()
    return {"mean": statistics.fmean(values),
            "median": statistics.median(values),
            "ci95": [means[int(.025 * samples)], means[int(.975 * samples) - 1]],
            "n": len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("analysis output must be empty")
    runs = {arm: load(root / "arms" / arm / "run.json") for arm in ARMS}
    continuation = {arm: load(root / "arms" / arm / "continuation.json")
                    for arm in ARMS}
    diagnostics = {arm: load(root / "arms" / arm / "eval" / "diagnostics.json")
                   for arm in ARMS}
    orchestrator = load(root / "orchestrator.json")
    gate = load(root / "report" / "corpus-gate.json")
    curves = {}
    for arm in ARMS:
        curves[arm] = {}
        for tag in THRESHOLDS:
            d = diagnostics[arm]["results"][tag]
            curves[arm][tag] = {
                "step": d.get("step"),
                "full_validation_bpb": d["full_validation"]["total"]["content_bpb"],
                "full_validation_nll": d["full_validation"]["total"]["content_nll"],
                "full_validation_bytes": d["full_validation"]["total"]["content_bytes"],
                "panel_bpb": d["panel"]["ntp"]["content_bpb"],
                "panel_offset2_depth1_bpb": d["panel"]["offset2"]["depth1"]["content_bpb"],
                "panel_offset2_depth2_bpb": d["panel"]["offset2"]["depth2"]["content_bpb"],
                "panel_offset2_depth2_accuracy": d["panel"]["offset2"]["depth2"]["accuracy"],
                "panel_offset2_depth2_ece": d["panel"]["offset2"]["depth2"]["ece"],
                "r1r2_exact": d["routing"]["r1_r2"]["exact_set_rate"],
                "hidden_relative_delta": d["routing"]["hidden"]["mean_relative_delta"],
                "route_pools": d["routing"]["pools"],
            }
        curves[arm]["initial"] = {
            "full_validation_bpb": runs[arm]["validation_initial"]["total"]["content_bpb"]}
    paired = {}
    for tag in THRESHOLDS:
        a = curves["I0"][tag]["full_validation_bpb"]
        b = curves["I1"][tag]["full_validation_bpb"]
        paired[tag] = {"i0": a, "i1": b, "relative_reduction": (a - b) / a,
                       "i1_better": b < a}
        cells = []
        groups = runs["I0"]["validation_final"].get("by_group", {})
        # Full-validation group cells at the final threshold are the primary
        # paired group distribution; intermediate cells are available in raw.
        if tag == "final":
            va = diagnostics["I0"]["results"][tag]["full_validation"]
            vb = diagnostics["I1"]["results"][tag]["full_validation"]
            for name, left in va.get("by_group", {}).items():
                right = vb.get("by_group", {}).get(name)
                if not right:
                    continue
                if left.get("content_bytes", 0) < 10000 or right.get("content_bytes", 0) < 10000:
                    continue
                x, y = left["content_bpb"], right["content_bpb"]
                cells.append({"group": name, "bytes": min(left["content_bytes"],
                                                          right["content_bytes"]),
                              "relative": (x - y) / x})
            paired[tag]["group_cells"] = cells
            paired[tag]["group_bootstrap"] = bootstrap([c["relative"] for c in cells])
            dl_cells = []
            for name, left in va.get("by_domain_language", {}).items():
                right = vb.get("by_domain_language", {}).get(name)
                if not right or left.get("content_bytes", 0) < 10000 or right.get("content_bytes", 0) < 10000:
                    continue
                x, y = left["content_bpb"], right["content_bpb"]
                dl_cells.append({"cell": name, "bytes": min(left["content_bytes"],
                                                             right["content_bytes"]),
                                 "relative": (x - y) / x})
            paired[tag]["domain_language_cells"] = dl_cells
            paired[tag]["domain_language_bootstrap"] = bootstrap(
                [c["relative"] for c in dl_cells])
    slopes = {}
    for arm in ARMS:
        values = [curves[arm][tag]["full_validation_bpb"] for tag in THRESHOLDS]
        # Simple log-scale descriptive slope between 6M and 24M.
        slopes[arm] = (math.log(values[-1]) - math.log(values[0])) / math.log(4)
    summary = {
        "schema": "splot-t0082-analysis-v1",
        "thresholds": list(THRESHOLDS),
        "curves": curves,
        "paired": paired,
        "log_scale_slopes": slopes,
        "final_i1_minus_i0_relative": paired["final"]["relative_reduction"],
        "single_seed_exploratory": True,
        "candidate_or_adoption_claim": False,
        "cost": {arm: {
            "part1_wall_seconds": runs[arm]["wall_seconds"],
            "continuation_wall_seconds": continuation[arm]["wall_seconds"],
            "eval_seconds": orchestrator["arms"][arm]["eval"]["seconds"],
            "total_wall_seconds": runs[arm]["wall_seconds"] + continuation[arm]["wall_seconds"] + orchestrator["arms"][arm]["eval"]["seconds"],
            "step_seconds_sum": runs[arm]["step_seconds_sum"] + continuation[arm]["step_seconds_sum"],
            "peak_allocated_bytes": max(runs[arm]["t0082"]["process_peak_allocated_bytes"], continuation[arm]["peak_allocated_bytes"]),
            "peak_reserved_bytes": max(runs[arm]["t0082"]["process_peak_reserved_bytes"], continuation[arm]["peak_reserved_bytes"]),
            "checkpoint_stats": runs[arm]["checkpoint_stats"],
            "continuation_checkpoint_sha256": continuation[arm]["checkpoint_sha256"],
        } for arm in ARMS},
        "decision": {
            "corpus_gate_passed": gate["passed"],
            "training_completed": orchestrator["status"] == "completed",
            "descriptive_direction": ("I1 better" if paired["final"]["i1_better"]
                                      else "I0 better"),
            "note": "Single-seed engineering trajectory; no significance, architecture rejection or adoption.",
        },
        "test_blocks_read": False,
    }
    write(out / "analysis.json", summary)
    print(json.dumps({"paired": paired, "slopes": slopes,
                      "cost": summary["cost"], "gate": gate}, indent=2, default=str))


if __name__ == "__main__":
    main()
