#!/usr/bin/env python3
"""T0091 paired cost, route and MPS replay comparison."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ARMS = ("i0", "i0_router", "m0", "m0_router")
DEVICES = ("cpu", "mps")
LENGTHS = (128, 512)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _paired(left: dict, right: dict, name: str) -> dict:
    rows = []
    for a, b in zip(left["training"]["rows"], right["training"]["rows"]):
        if b[name] <= 0:
            raise ValueError("nonpositive paired duration")
        rows.append(a[name] / b[name])
    return {"median": statistics.median(rows), "rows": rows,
            "count": len(rows)}


def _digest_payload(value: dict) -> dict:
    return {
        "model": value["training"]["digests"]["model"],
        "table": value["training"]["digests"]["table"],
        "sparse_state": value["training"]["digests"]["sparse_state"],
        "loss": value["training"]["loss"],
        "parameter_count": value["parameter_count"],
    }


def compare(root: Path) -> dict:
    runs = {}
    missing = []
    for device in DEVICES:
        for length in LENGTHS:
            for arm in ARMS:
                path = root / f"benchmark-{device}-t{length}-{arm}.json"
                if not path.is_file():
                    missing.append(path.name)
                    continue
                runs[(device, length, arm)] = _load(path)
    if missing:
        raise ValueError("missing benchmark files: " + ", ".join(missing))
    table = {}
    checks = {"all_runs_passed": True, "parameter_counts": True,
              "no_silent_fallback": True}
    for key, value in runs.items():
        checks["all_runs_passed"] &= value["status"] == "passed"
        checks["parameter_counts"] &= value["checks"][
            "parameter_count_matches_estimate"]
        checks["no_silent_fallback"] &= not value["backend"]["silent_fallback"]
    for device in DEVICES:
        for length in LENGTHS:
            base = runs[(device, length, "i0")]
            block = {}
            for arm in ARMS:
                value = runs[(device, length, arm)]
                block[arm] = {
                    "parameter_count": value["parameter_count"],
                    "median_forward_seconds":
                        value["training"]["median_forward_seconds"],
                    "median_backward_seconds":
                        value["training"]["median_backward_seconds"],
                    "median_native_step_seconds":
                        value["training"]["median_native_step_seconds"],
                    "median_total_seconds":
                        value["training"]["median_total_seconds"],
                    "median_prefill_seconds":
                        value["prefill"]["median_prefill_seconds"],
                    "median_continuation_seconds":
                        value["prefill"]["median_continuation_seconds"],
                    "median_total_ratio_to_i0":
                        value["training"]["median_total_seconds"]
                        / base["training"]["median_total_seconds"],
                    "paired_total_ratio_to_i0":
                        _paired(value, base, "total")["median"],
                    "peak_process_rss_bytes":
                        value["memory"]["process_max_rss_bytes"],
                    "mps_phase_peak_driver_bytes":
                        value["training"].get(
                            "mps_phase_peak_driver_bytes"),
                    "routes": value["routes"],
                    "selected_rows":
                        (value["training"]["sparse_optimizer_inventory"]
                         or {}).get("rows", 0),
                    "sparse_bytes":
                        (value["training"]["sparse_optimizer_inventory"]
                         or {}).get("bytes", 0),
                    "router_gradients": value["training"]["rows"][-1][
                        "router_grad_norms"],
                }
            table[f"{device}-t{length}"] = block
    checks["router_total_within_1_5x"] = all(
        table[f"{device}-t{length}"]["i0_router"]["paired_total_ratio_to_i0"]
        <= 1.5 and
        table[f"{device}-t{length}"]["m0_router"]["paired_total_ratio_to_i0"]
        <= 1.5
        for device in DEVICES for length in LENGTHS)
    replay = {}
    for device in DEVICES:
        for length in LENGTHS:
            first = root / f"benchmark-{device}-t{length}-m0_router.json"
            second = root / f"replay-{device}-t{length}-m0_router.json"
            if not second.is_file():
                continue
            left, right = _load(first), _load(second)
            a, b = _digest_payload(left), _digest_payload(right)
            replay[f"{device}-t{length}"] = {
                "first": a, "second": b,
                "model_exact": a["model"] == b["model"],
                "table_exact": a["table"] == b["table"],
                "sparse_exact": a["sparse_state"] == b["sparse_state"],
                "loss_exact": a["loss"] == b["loss"],
                "median_total_first": left["training"]["median_total_seconds"],
                "median_total_second": right["training"]["median_total_seconds"],
            }
    return {
        "schema": "splot-T0091-comparison-v1",
        "runs": len(runs),
        "table": table,
        "replay": replay,
        "checks": checks,
        "interpretation": [
            "Descriptive engineering cost only; no learning or CUDA claim.",
            "Ratios use same-device, same-length, same-fixture paired repeats.",
            "MPS replay compares independent processes before attributing a "
            "difference to the router candidate.",
            "CPU remains the exact resume mode.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    result = compare(args.root)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"runs": result["runs"],
                      "checks": result["checks"],
                      "replay": {key: {name: value[name] for name in
                                       ("model_exact", "table_exact",
                                        "sparse_exact", "loss_exact")}
                                 for key, value in result["replay"].items()}},
                     indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
