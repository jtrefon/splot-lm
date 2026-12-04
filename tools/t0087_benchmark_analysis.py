"""Summarize the T0087 paired CUDA benchmark without changing its verdict."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def median(values):
    return statistics.median(values) if values else None


def cell_reductions(runs, context, system):
    """Recompute per model/family/language paired median reductions."""
    reductions = []
    keys = sorted({(run["size"], run["family"], run["language"])
                   for run in runs
                   if run["context"] == context and run["system"] == "D0"})
    for size, family, language in keys:
        def times(selected):
            return [run["total_seconds"] for run in runs
                    if run["size"] == size and run["family"] == family
                    and run["language"] == language
                    and run["context"] == context
                    and run["system"] == selected]
        d0 = times("D0")
        candidate = times(system)
        if d0 and candidate:
            reductions.append(1 - statistics.median(candidate)
                              / statistics.median(d0))
    return reductions


def context_summary(runs, context, system):
    reductions = cell_reductions(runs, context, system)
    anchored = [run for run in runs
                if run["context"] == context
                and run["system"] == "D2-anchored"]
    acceptance = [run["conditional_offset2_acceptance"] for run in anchored
                  if run["conditional_offset2_acceptance"] is not None]
    selected = [run for run in runs
                if run["context"] == context and run["system"] == system]
    d0 = [run for run in runs
          if run["context"] == context and run["system"] == "D0"]
    return {
        "cells": len(reductions),
        "median_reduction": median(reductions),
        "min_cell_reduction": min(reductions) if reductions else None,
        "max_cell_reduction": max(reductions) if reductions else None,
        "positive_cells": sum(value > 0 for value in reductions),
        "regression_5pct_cells": sum(value < -0.05 for value in reductions),
        "target_10pct": bool(reductions) and median(reductions) >= 0.10,
        "no_5pct_regression": bool(reductions)
        and min(reductions) >= -0.05,
        "median_tokens_per_second": median(
            [run["tokens_per_second"] for run in selected]),
        "d0_median_tokens_per_second": median(
            [run["tokens_per_second"] for run in d0]),
        "median_ttft_seconds": median(
            [run["ttft_seconds"] for run in selected]),
        "conditional_offset2_acceptance": median(acceptance),
        "second_verified": sum(run["second_verified"] for run in anchored),
        "first_accepted": sum(run["first_accepted"] for run in anchored),
        "first_proposed": sum(run["first_proposed"] for run in anchored),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.benchmark.read_text())
    runs = source["runs"]
    contexts = sorted({run["context"] for run in runs})
    systems = ("D2-shallow", "D2-anchored")
    by_context = {}
    for context in contexts:
        by_context[str(context)] = {
            system: context_summary(runs, context, system)
            for system in systems
        }
    required = set(source.get("required_contexts") or [])
    required_cells = [run for run in source.get("by_family_context", [])
                      if run["context"] in required]
    overall = {}
    for system in systems:
        values = [row["reduction"] for row in required_cells
                  if row["system"] == system]
        overall[system] = {
            "cells": len(values),
            "median_reduction": median(values),
            "min_cell_reduction": min(values) if values else None,
            "target_10pct": bool(values) and median(values) >= 0.10,
            "no_5pct_regression": bool(values) and min(values) >= -0.05,
        }
    anchored_all = [run for run in runs
                    if run["system"] == "D2-anchored"]
    analysis = {
        "schema": "splot-t0087-benchmark-analysis-v1",
        "source_status": source.get("status"),
        "device": source.get("device"),
        "contexts": contexts,
        "required_contexts": sorted(required),
        "generated_tokens": source.get("generated_tokens"),
        "repeats": source.get("repeats"),
        "correctness_failures": source.get("correctness_failures"),
        "tokens_equal": all(row.get("tokens_equal")
                            for row in source.get("correctness", [])),
        "checkpoint_files_passed": source.get("checkpoint_files_passed"),
        "skipped_cells": len(source.get("skipped_cells", [])),
        "overall_required_contexts": overall,
        "by_context": by_context,
        "peak_cuda_allocated_bytes": max(
            (run.get("peak_cuda_allocated_bytes") or 0 for run in runs),
            default=0),
        "peak_cuda_reserved_bytes": max(
            (run.get("peak_cuda_reserved_bytes") or 0 for run in runs),
            default=0),
        "gate_system": source.get("gate_system"),
        "gate_passed": bool(source.get("passed")),
        "practical_gate": "D0057 unchanged: >=10% median and >=-5% worst cell",
        "training_performed": False,
        "test_blocks_read": False,
    }
    analysis["conclusion"] = (
        "measured_negative_gate" if not analysis["gate_passed"]
        else "measured_positive_gate")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(analysis, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"gate_passed": analysis["gate_passed"],
                      "overall": overall,
                      "by_context": {key: {
                          system: {
                              "median": value["median_reduction"],
                              "min": value["min_cell_reduction"]}
                          for system, value in row.items()}
                          for key, row in by_context.items()}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
