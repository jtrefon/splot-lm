"""T0090/009 paired group bootstrap and original/late gate evaluation.

Reads the arm validation reports (hashed group records) and publishes only
pooled differences, strata and intervals.  Gate definitions are read from the
frozen study and are not changed here.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

LN2 = math.log(2)


def _point(directory, milestone):
    return common.load(Path(directory) / f"validation-{milestone}.json")[
        "total"]["content_bpb"]


def _paired(left, right, label, *, resamples=10000, seed=42):
    keys = sorted(set(left["groups"]) & set(right["groups"]))
    if len(keys) != len(left["groups"]) or len(keys) != len(right["groups"]):
        raise common.T0090LearningError("group sets differ")
    nll_left = np.array([left["groups"][key]["content_nll"] for key in keys],
                        dtype=np.float64)
    nll_right = np.array([right["groups"][key]["content_nll"] for key in keys],
                         dtype=np.float64)
    bytes_left = np.array([left["groups"][key]["content_bytes"]
                           for key in keys], dtype=np.float64)
    bytes_right = np.array([right["groups"][key]["content_bytes"]
                            for key in keys], dtype=np.float64)
    if not np.array_equal(bytes_left, bytes_right):
        raise common.T0090LearningError("group denominators differ")
    delta = nll_right - nll_left
    pooled = float(delta.sum() / (LN2 * bytes_left.sum()))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.integers(0, len(keys), len(keys))
        draws[index] = delta[sample].sum() / (
            LN2 * bytes_left[sample].sum())
    strata = {}
    for name, field in (("language", "language"), ("domain", "domain")):
        values = sorted({left["groups"][key].get(field) for key in keys})
        for value in values:
            mask = np.array([left["groups"][key].get(field) == value
                             for key in keys], dtype=bool)
            if mask.any():
                strata[f"{name}:{value}"] = {
                    "groups": int(mask.sum()),
                    "bytes": int(bytes_left[mask].sum()),
                    "pooled_bpb_difference": float(
                        delta[mask].sum() / (LN2 * bytes_left[mask].sum())),
                }
    return {
        "schema": "splot-t0090-learning-paired-v1",
        "comparison": label,
        "groups": len(keys),
        "bytes": int(bytes_left.sum()),
        "pooled_bpb_difference": pooled,
        "bootstrap": {
            "resamples": resamples,
            "seed": seed,
            "mean": float(draws.mean()),
            "lower_2.5pct": float(np.quantile(draws, 0.025)),
            "upper_97.5pct": float(np.quantile(draws, 0.975)),
            "conditional_on_fixed_validation_groups": True,
            "population_inference": False,
        },
        "strata": strata,
        "negative_means_right_arm_better": True,
        "group_ids_published": False,
        "raw_text_published": False,
    }


def run(args):
    study = common.load(args.study)
    dirs = {"I0": Path(args.i0_dir), "M0": Path(args.m0_dir),
            "C0": Path(args.c0_dir)}
    points = {
        arm: {milestone: _point(directory, milestone)
              for milestone in ("000M", "025M", "050M", "100M")}
        for arm, directory in dirs.items()
    }
    final = {arm: common.load(directory / "validation-100M.json")
             for arm, directory in dirs.items()}
    m0_i0 = _paired(final["I0"], final["M0"], "M0_minus_I0")
    m0_c0 = _paired(final["C0"], final["M0"], "M0_minus_C0")
    c0_i0 = _paired(final["I0"], final["C0"], "C0_minus_I0")
    m0_i0_25 = points["M0"]["025M"] - points["I0"]["025M"]
    m0_i0_50 = points["M0"]["050M"] - points["I0"]["050M"]
    m0_i0_100 = points["M0"]["100M"] - points["I0"]["100M"]
    m0_c0_100 = points["M0"]["100M"] - points["C0"]["100M"]
    gates = study["gates"]
    original = gates["original_m0_preregistration"]
    late = gates["late_benefit_supplement"]
    original_result = {
        "m0_minus_i0_25m": m0_i0_25,
        "m0_minus_i0_50m": m0_i0_50,
        "m0_minus_i0_100m": m0_i0_100,
        "m0_minus_c0_100m": m0_c0_100,
        "gain_25m_minimum": original[
            "m0_vs_i0_25m_minimum_improvement_bpb"],
        "gain_50m_minimum": original[
            "m0_vs_i0_50m_minimum_improvement_bpb"],
        "noninferiority_100m_margin": original[
            "m0_vs_i0_100m_noninferiority_margin_bpb"],
        "gain_25m": -m0_i0_25 >= original[
            "m0_vs_i0_25m_minimum_improvement_bpb"],
        "gain_50m": -m0_i0_50 >= original[
            "m0_vs_i0_50m_minimum_improvement_bpb"],
        "noninferiority_100m": m0_i0_100 <= original[
            "m0_vs_i0_100m_noninferiority_margin_bpb"],
        "allocation_control_not_entire_gain": m0_c0_100 < 0,
        "gate_passed": (
            (-m0_i0_25 >= original[
                "m0_vs_i0_25m_minimum_improvement_bpb"])
            and (-m0_i0_50 >= original[
                "m0_vs_i0_50m_minimum_improvement_bpb"])
            and (m0_i0_100 <= original[
                "m0_vs_i0_100m_noninferiority_margin_bpb"])
            and (m0_c0_100 < 0)),
        "no_early_quality_stop": True,
    }
    late_result = {
        "m0_minus_i0_100m": m0_i0_100,
        "m0_minus_c0_100m": m0_c0_100,
        "minimum_improvement_bpb": late[
            "m0_vs_i0_100m_minimum_improvement_bpb"],
        "m0_vs_i0_gain": -m0_i0_100 >= late[
            "m0_vs_i0_100m_minimum_improvement_bpb"],
        "m0_vs_c0_gain": -m0_c0_100 >= late[
            "m0_vs_c0_100m_minimum_improvement_bpb"],
        "m0_vs_i0_interval_upper_below_zero": m0_i0["bootstrap"][
            "upper_97.5pct"] < 0,
        "m0_vs_c0_interval_upper_below_zero": m0_c0["bootstrap"][
            "upper_97.5pct"] < 0,
        "gate_passed": (
            (-m0_i0_100 >= late[
                "m0_vs_i0_100m_minimum_improvement_bpb"])
            and (-m0_c0_100 >= late[
                "m0_vs_c0_100m_minimum_improvement_bpb"])
            and m0_i0["bootstrap"]["upper_97.5pct"] < 0
            and m0_c0["bootstrap"]["upper_97.5pct"] < 0),
        "fixed_seed_exploratory": True,
        "population_inference": False,
    }
    result = {
        "schema": "splot-t0090-learning-gates-v1",
        "points": points,
        "paired": {"m0_vs_i0": m0_i0, "m0_vs_c0": m0_c0,
                   "c0_vs_i0": c0_i0},
        "original_gate": original_result,
        "late_gate": late_result,
        "by_language_100m": {
            arm: final[arm].get("by_language") for arm in ("I0", "M0", "C0")},
        "by_domain_100m": {
            arm: final[arm].get("by_domain") for arm in ("I0", "M0", "C0")},
        "by_domain_language_100m": {
            arm: final[arm].get("by_domain_language")
            for arm in ("I0", "M0", "C0")},
        "long_document_probe_100m": {
            arm: final[arm].get("long_document_probe", {}).get("total")
            for arm in ("I0", "M0", "C0")},
        "offset2_100m": {
            arm: final[arm].get("offset2") for arm in ("I0", "M0", "C0")},
        "routing_100m": {
            arm: final[arm].get("routing") for arm in ("I0", "M0", "C0")},
        "oracles_100m": {
            arm: {
                "ntp": final[arm].get("oracle"),
                "offset2": final[arm].get("offset2_oracle"),
            } for arm in ("I0", "M0", "C0")},
        "no_sealed_scoring": True,
        "conditional_on_fixed_validation_groups": True,
        "population_inference": False,
    }
    common.write(args.out, result)
    print(json.dumps({
        "points": points,
        "original_gate": original_result,
        "late_gate": late_result,
        "paired": {key: {
            "pooled_bpb_difference": value["pooled_bpb_difference"],
            "interval": [value["bootstrap"]["lower_2.5pct"],
                         value["bootstrap"]["upper_97.5pct"]]}
            for key, value in result["paired"].items()},
    }, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--i0-dir", required=True, type=Path)
    parser.add_argument("--m0-dir", required=True, type=Path)
    parser.add_argument("--c0-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
