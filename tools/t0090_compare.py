#!/usr/bin/env python3
"""Compare T0090 benchmark arms/replays without inventing missing metrics."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PHASES = ("median_forward_seconds", "median_backward_seconds",
          "median_gradient_extract_seconds", "median_sparse_prepare_seconds",
          "median_clip_seconds", "median_base_step_seconds",
          "median_sparse_apply_seconds", "median_sparse_step_seconds",
          "median_native_step_seconds", "median_total_seconds",
          "median_total_with_address_seconds")


def _load(path):
    return json.loads(Path(path).read_text())


def _training(value):
    if value.get("schema", "").startswith("splot-T0090-phase"):
        return value.get("training") or {}
    return value


def _phase(value, name):
    training = _training(value)
    if name in training:
        return training[name]
    return None


def _ratio(left, right):
    if left is None or right in (None, 0):
        return None
    return left / right


def _paired(left, right, name):
    left_rows = _training(left).get("rows") or []
    right_rows = _training(right).get("rows") or []
    key = name.replace("median_", "").replace("_seconds", "")
    if key == "total_with_address":
        key = "total_with_address"
    values = []
    for a, b in zip(left_rows, right_rows):
        if key in a and key in b and b[key]:
            values.append(a[key] / b[key])
    if not values:
        return None
    return {"ratios": values, "median_ratio": statistics.median(values),
            "pairs": len(values)}


def _digests(value):
    training = _training(value)
    if isinstance(training.get("digests"), dict):
        return training["digests"]
    if value.get("schema") == "splot-T0090-crosscheck-v1":
        return {"model": value.get("model_digest_after"),
                "table": value.get("table_digest_after"),
                "sparse_state": None}
    return {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run", action="append", default=[],
                        help="label=path")
    parser.add_argument("--pair", action="append", default=[],
                        help="name=labelA,labelB (A/B ratio)")
    parser.add_argument("--replay", action="append", default=[],
                        help="name=pathA,pathB (identical hashes?)")
    args = parser.parse_args(argv)
    runs = {}
    for item in args.run:
        label, path = item.split("=", 1)
        runs[label] = _load(path)
    pairs = []
    for item in args.pair:
        name, labels = item.split("=", 1)
        left_label, right_label = labels.split(",", 1)
        left, right = runs[left_label], runs[right_label]
        if (left.get("length"), left.get("batch"), left.get("device")) != (
                right.get("length"), right.get("batch"), right.get("device")):
            raise SystemExit(f"pair {name} shape/device mismatch")
        row = {"name": name, "left": left_label, "right": right_label,
               "arm_left": left.get("arm"), "arm_right": right.get("arm"),
               "phases": {}}
        for phase in PHASES:
            a, b = _phase(left, phase), _phase(right, phase)
            row["phases"][phase] = {
                "left_seconds": a, "right_seconds": b,
                "ratio_left_over_right": _ratio(a, b),
                "paired": _paired(left, right, phase)}
        pairs.append(row)
    replays = []
    for item in args.replay:
        name, paths = item.split("=", 1)
        left_path, right_path = paths.split(",", 1)
        left, right = _load(left_path), _load(right_path)
        left_digests, right_digests = _digests(left), _digests(right)
        checks = {}
        for key in ("model", "table", "sparse_state"):
            if left_digests.get(key) is None or right_digests.get(key) is None:
                checks[key] = None
            else:
                checks[key] = left_digests[key] == right_digests[key]
        evaluated = [value for value in checks.values() if value is not None]
        replays.append({"name": name, "left": str(left_path),
                        "right": str(right_path), "checks": checks,
                        "exact": bool(evaluated)
                        and all(value is True for value in evaluated)})
    result = {"schema": "splot-T0090-comparison-v1",
              "runs": {label: {key: value.get(key) for key in
                               ("schema", "device", "arm", "length", "batch",
                                "status", "label")}
                       for label, value in runs.items()},
              "pairs": pairs, "replays": replays,
              "notes": ["Ratios are descriptive paired medians, not a "
                        "significance test.", "Old attempt-001 benchmark "
                        "files lack the new phase decomposition/digests; "
                        "missing values are null, not zero."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
