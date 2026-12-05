#!/usr/bin/env python3
"""T0090 attempt-003 accumulation cost, previous-M0 and MPS replay comparison."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ARMS = ("i0", "m0", "c0")
DEVICES = ("cpu", "mps")
LENGTHS = (128, 512)
ACCUMULATIONS = (2, 4)


def _load(path):
    return json.loads(path.read_text())


def _paired(left, right, name):
    ratios = []
    for a, b in zip(left["training"]["rows"], right["training"]["rows"]):
        if b["total"] <= 0:
            raise ValueError("nonpositive paired total")
        ratios.append(a["total"] / b["total"])
    return {"median": statistics.median(ratios), "rows": ratios}


def compare(root: Path, previous: Path) -> dict:
    runs = {}
    missing = []
    for device in DEVICES:
        for length in LENGTHS:
            for accumulation in ACCUMULATIONS:
                for arm in ARMS:
                    path = root / (
                        f"benchmark-{device}-t{length}-a{accumulation}-{arm}.json")
                    if not path.is_file():
                        missing.append(path.name)
                    else:
                        runs[(device, length, accumulation, arm)] = _load(path)
    if missing:
        raise ValueError("missing benchmark files: " + ", ".join(missing))
    table = {}
    checks = {"all_runs_passed": True, "parameter_counts": True,
              "no_silent_fallback": True, "single_transaction": True}
    for value in runs.values():
        checks["all_runs_passed"] &= value["status"] == "passed"
        checks["parameter_counts"] &= value["parameter_count"] in (
            36763620, 37911269, 37923557)
        checks["no_silent_fallback"] &= not value["backend"]["silent_fallback"]
        if value["training"]["sparse_optimizer_inventory"] is not None:
            expected = value["training"]["warmup"] + value["training"]["repeats"]
            checks["single_transaction"] &= (
                value["training"]["sparse_optimizer_inventory"]["transactions"]
                == expected)
            checks["single_transaction"] &= (
                value["training"]["sparse_optimizer_inventory"]["generation"]
                == expected)
    previous_runs = {}
    for device in DEVICES:
        for length in LENGTHS:
            path = previous / f"benchmark-{device}-t{length}-m0.json"
            if path.is_file():
                previous_runs[(device, length)] = _load(path)
    for device in DEVICES:
        for length in LENGTHS:
            for accumulation in ACCUMULATIONS:
                key = (device, length, accumulation)
                base = runs[(*key, "i0")]
                block = {}
                for arm in ARMS:
                    value = runs[(*key, arm)]
                    training = value["training"]
                    block[arm] = {
                        "parameter_count": value["parameter_count"],
                        "median_forward_seconds":
                            training["median_forward_seconds"],
                        "median_backward_seconds":
                            training["median_backward_seconds"],
                        "median_gradient_extract_seconds":
                            training["median_gradient_extract_seconds"],
                        "median_sparse_prepare_seconds":
                            training["median_sparse_prepare_seconds"],
                        "median_clip_seconds": training["median_clip_seconds"],
                        "median_base_step_seconds":
                            training["median_base_step_seconds"],
                        "median_sparse_apply_seconds":
                            training["median_sparse_apply_seconds"],
                        "median_total_seconds":
                            training["median_total_seconds"],
                        "median_total_per_microbatch_seconds":
                            training["median_total_seconds"] / accumulation,
                        "paired_total_ratio_to_i0":
                            _paired(value, base, "total")["median"],
                        "selected_rows": training["selected_rows"],
                        "sparse_bytes":
                            (training["sparse_optimizer_inventory"] or {}
                             ).get("bytes", 0),
                        "sparse_generation":
                            (training["sparse_optimizer_inventory"] or {}
                             ).get("generation", 0),
                        "peak_process_rss_bytes":
                            value["memory"]["process_max_rss_bytes"],
                        "mps_sample_max_driver_bytes":
                            training.get("mps_sample_max_driver_bytes"),
                        "mps_allocator_sampling_scope":
                            training.get("mps_allocator_sampling_scope"),
                    }
                previous_value = previous_runs.get((device, length))
                if previous_value is not None:
                    block["previous_m0"] = {
                        "median_total_seconds":
                            previous_value["training"]["median_total_seconds"],
                        "source": "T0090/attempt-002 single-step M0",
                    }
                    block["m0"]["ratio_to_previous_m0"] = (
                        block["m0"]["median_total_seconds"]
                        / previous_value["training"]["median_total_seconds"])
                    block["m0"]["per_microbatch_ratio_to_previous_m0"] = (
                        block["m0"]["median_total_per_microbatch_seconds"]
                        / previous_value["training"]["median_total_seconds"])
                table[f"{device}-t{length}-a{accumulation}"] = block
    checks["m0_within_1_5x_i0"] = all(
        table[f"{device}-t{length}-a{accumulation}"]["m0"][
            "paired_total_ratio_to_i0"] <= 1.5
        for device in DEVICES for length in LENGTHS
        for accumulation in ACCUMULATIONS)
    checks["c0_within_1_5x_i0"] = all(
        table[f"{device}-t{length}-a{accumulation}"]["c0"][
            "paired_total_ratio_to_i0"] <= 1.5
        for device in DEVICES for length in LENGTHS
        for accumulation in ACCUMULATIONS)
    checks["c0_controls_present"] = all(
        table[f"{device}-t{length}-a{accumulation}"]["c0"][
            "parameter_count"] == 37911269
        for device in DEVICES for length in LENGTHS
        for accumulation in ACCUMULATIONS)
    replay = {}
    for length in LENGTHS:
        first = root / f"benchmark-mps-t{length}-a2-m0.json"
        second = root / f"replay-mps-t{length}-a2-m0.json"
        if not second.is_file():
            continue
        left, right = _load(first), _load(second)
        a = left["training"]["digests"]
        b = right["training"]["digests"]
        replay[f"mps-t{length}-a2-m0"] = {
            "model_exact": a["model"] == b["model"],
            "table_exact": a["table"] == b["table"],
            "sparse_exact": a["sparse_state"] == b["sparse_state"],
            "loss_exact": left["training"]["loss"] == right["training"]["loss"],
            "median_total_first": left["training"]["median_total_seconds"],
            "median_total_second": right["training"]["median_total_seconds"],
        }
    return {
        "schema": "splot-T0090-readiness-comparison-v1",
        "runs": len(runs), "table": table, "replay": replay,
        "checks": checks,
        "interpretation": [
            "Descriptive engineering cost only; no learning, quality or CUDA claim.",
            "Paired ratios use same-device/length/accumulation fixture repeats.",
            "Current M0 A2 is compared with the preserved attempt-002 single-step M0 file.",
            "MPS replay is an independent same-backend process comparison.",
            "CPU is the exact resume mode.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    result = compare(args.root, args.previous)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"runs": result["runs"],
                      "checks": result["checks"],
                      "replay": result["replay"]}, indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
