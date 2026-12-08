"""T0090/011 prospective three-seed paired inference and frozen gates.

Reads the nine validation reports (three seeds x I0/M0/C0), computes the
per-seed 10,000-resample paired group bootstrap on the frozen 2,057 groups,
then the predeclared seed-level mean, sample SD, two-sided 95% Student-t
interval, one-sided 97.5% Bonferroni upper bound and exact sign-pattern
sensitivity.  Groups are never pooled as independent seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

LN2 = math.log(2)
T975_DF2 = 4.302652729911275
MILESTONES = ("000M", "025M", "050M", "100M")


def _point(directory, milestone):
    return common.load(Path(directory) / f"validation-{milestone}.json")[
        "total"]["content_bpb"]


def _paired(left, right, label, *, resamples, seed):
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
        "schema": "splot-t0090-confirmation-paired-v1",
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


def _sign_test_two_sided(values):
    n = len(values)
    negative = sum(1 for value in values if value < 0)
    positive = sum(1 for value in values if value > 0)
    zero = n - negative - positive
    k = max(negative, positive)
    tail = sum(math.comb(n, index) for index in range(k, n + 1)) / (2 ** n)
    return {
        "negative": negative,
        "positive": positive,
        "zero": zero,
        "two_sided_p": min(1.0, 2.0 * tail),
        "n": n,
        "underpowered": True,
    }


def _seed_summary(values):
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    half = T975_DF2 * se
    return {
        "values": list(values),
        "n": n,
        "mean": mean,
        "sample_sd": sd,
        "standard_error": se,
        "two_sided_95_t_interval": [mean - half, mean + half],
        "one_sided_975_bonferroni_upper": mean + half,
        "signs": ["negative" if value < 0 else
                  "positive" if value > 0 else "zero"
                  for value in values],
        "sign_test": _sign_test_two_sided(values),
        "student_t_df": 2,
        "student_t_quantile": T975_DF2,
        "normality_assumption_exploratory": True,
        "conditional_group_bootstrap_is_not_seed_population": True,
    }


def _per_seed_gate(seed, dirs, study, points, paired):
    original = study["gates"]["original_m0_preregistration"]
    late = study["gates"]["late_benefit_supplement"]
    m0_i0_25 = points["M0"]["025M"] - points["I0"]["025M"]
    m0_i0_50 = points["M0"]["050M"] - points["I0"]["050M"]
    m0_i0_100 = points["M0"]["100M"] - points["I0"]["100M"]
    m0_c0_100 = points["M0"]["100M"] - points["C0"]["100M"]
    original_result = {
        "seed": seed,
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
        "seed": seed,
        "m0_minus_i0_100m": m0_i0_100,
        "m0_minus_c0_100m": m0_c0_100,
        "minimum_improvement_bpb": late[
            "m0_vs_i0_100m_minimum_improvement_bpb"],
        "m0_vs_i0_gain": -m0_i0_100 >= late[
            "m0_vs_i0_100m_minimum_improvement_bpb"],
        "m0_vs_c0_gain": -m0_c0_100 >= late[
            "m0_vs_c0_100m_minimum_improvement_bpb"],
        "m0_vs_i0_interval_upper_below_zero": paired["m0_vs_i0"][
            "bootstrap"]["upper_97.5pct"] < 0,
        "m0_vs_c0_interval_upper_below_zero": paired["m0_vs_c0"][
            "bootstrap"]["upper_97.5pct"] < 0,
        "gate_passed": (
            (-m0_i0_100 >= late[
                "m0_vs_i0_100m_minimum_improvement_bpb"])
            and (-m0_c0_100 >= late[
                "m0_vs_c0_100m_minimum_improvement_bpb"])
            and paired["m0_vs_i0"]["bootstrap"]["upper_97.5pct"] < 0
            and paired["m0_vs_c0"]["bootstrap"]["upper_97.5pct"] < 0),
        "fixed_seed_exploratory": True,
        "population_inference": False,
    }
    return original_result, late_result


def run(args):
    study = common.load(args.study)
    seeds = [int(value) for value in study["seeds"]]
    if seeds != [43, 44, 45]:
        raise common.T0090LearningError("unexpected confirmation seeds")
    arms_root = Path(args.arms_root)
    per_seed = {}
    for seed in seeds:
        dirs = {arm: arms_root / f"seed-{seed}" / arm
                for arm in common.ARMS}
        points = {
            arm: {milestone: _point(directory, milestone)
                  for milestone in MILESTONES}
            for arm, directory in dirs.items()
        }
        final = {arm: common.load(directory / "validation-100M.json")
                 for arm, directory in dirs.items()}
        expected_groups = int(
            study["analysis"]["validation_groups"])
        if len(final["I0"]["groups"]) != expected_groups:
            raise common.T0090LearningError(
                f"seed {seed} validation group count changed")
        m0_i0 = _paired(
            final["I0"], final["M0"], "M0_minus_I0",
            resamples=10_000, seed=4300 + seed)
        m0_c0 = _paired(
            final["C0"], final["M0"], "M0_minus_C0",
            resamples=10_000, seed=5300 + seed)
        c0_i0 = _paired(
            final["I0"], final["C0"], "C0_minus_I0",
            resamples=10_000, seed=6300 + seed)
        original, late = _per_seed_gate(
            seed, dirs, study, points,
            {"m0_vs_i0": m0_i0, "m0_vs_c0": m0_c0})
        per_seed[str(seed)] = {
            "seed": seed,
            "points": points,
            "paired": {"m0_vs_i0": m0_i0, "m0_vs_c0": m0_c0,
                       "c0_vs_i0": c0_i0},
            "original_gate": original,
            "late_gate": late,
            "by_language_100m": {
                arm: final[arm].get("by_language")
                for arm in common.ARMS},
            "by_domain_100m": {
                arm: final[arm].get("by_domain")
                for arm in common.ARMS},
            "by_domain_language_100m": {
                arm: final[arm].get("by_domain_language")
                for arm in common.ARMS},
            "long_document_probe_100m": {
                arm: final[arm].get("long_document_probe", {}).get("total")
                for arm in common.ARMS},
            "offset2_100m": {
                arm: final[arm].get("offset2") for arm in common.ARMS},
            "routing_100m": {
                arm: final[arm].get("routing") for arm in common.ARMS},
            "oracles_100m": {
                arm: {
                    "ntp": final[arm].get("oracle"),
                    "offset2": final[arm].get("offset2_oracle"),
                } for arm in common.ARMS},
        }

    m0_i0_values = [per_seed[str(seed)]["paired"]["m0_vs_i0"][
        "pooled_bpb_difference"] for seed in seeds]
    m0_c0_values = [per_seed[str(seed)]["paired"]["m0_vs_c0"][
        "pooled_bpb_difference"] for seed in seeds]
    m0_i0_summary = _seed_summary(m0_i0_values)
    m0_c0_summary = _seed_summary(m0_c0_values)
    minimum = -0.01
    primary = {
        "m0_minus_i0": {
            "mean_at_most_minus_0.01": m0_i0_summary["mean"] <= minimum,
            "bonferroni_975_upper_below_zero":
                m0_i0_summary["one_sided_975_bonferroni_upper"] < 0,
            "passed": (m0_i0_summary["mean"] <= minimum
                       and m0_i0_summary[
                           "one_sided_975_bonferroni_upper"] < 0),
        },
        "m0_minus_c0": {
            "mean_at_most_minus_0.01": m0_c0_summary["mean"] <= minimum,
            "bonferroni_975_upper_below_zero":
                m0_c0_summary["one_sided_975_bonferroni_upper"] < 0,
            "passed": (m0_c0_summary["mean"] <= minimum
                       and m0_c0_summary[
                           "one_sided_975_bonferroni_upper"] < 0),
        },
        "both_primary_contrasts_passed": (
            m0_i0_summary["mean"] <= minimum
            and m0_i0_summary["one_sided_975_bonferroni_upper"] < 0
            and m0_c0_summary["mean"] <= minimum
            and m0_c0_summary["one_sided_975_bonferroni_upper"] < 0),
        "minimum_mean_improvement_bpb": minimum,
        "one_sided_bonferroni_alpha": 0.025,
        "student_t_df": 2,
        "student_t_quantile": T975_DF2,
        "normality_assumption_exploratory": True,
        "no_group_pooling_as_independent_seeds": True,
        "individual_seed_results_reported": True,
        "no_early_quality_stop": True,
    }
    seed_bpb = {
        arm: [per_seed[str(seed)]["points"][arm]["100M"] for seed in seeds]
        for arm in common.ARMS}
    seed_bpb_summary = {
        arm: {
            "values": seed_bpb[arm],
            "mean": statistics.fmean(seed_bpb[arm]),
            "sample_sd": statistics.stdev(seed_bpb[arm]),
            "range": [min(seed_bpb[arm]), max(seed_bpb[arm])],
        } for arm in common.ARMS}
    result = {
        "schema": "splot-t0090-confirmation-inference-v1",
        "task": "T0090",
        "attempt": "011",
        "seeds": seeds,
        "seed42_excluded_from_primary_confirmation": True,
        "per_seed": per_seed,
        "seed_level": {
            "m0_minus_i0": m0_i0_summary,
            "m0_minus_c0": m0_c0_summary,
            "primary_confirmation": primary,
            "seed_bpb": seed_bpb_summary,
            "training_seed_dependence_distinct_from_group_variance": True,
            "group_bootstrap_conditional_on_seed": True,
        },
        "all_seeds_original_gate_passed": all(
            per_seed[str(seed)]["original_gate"]["gate_passed"]
            for seed in seeds),
        "all_seeds_late_gate_passed": all(
            per_seed[str(seed)]["late_gate"]["gate_passed"]
            for seed in seeds),
        "no_sealed_scoring": True,
        "population_inference": False,
        "interpretation_limit": (
            "Three fixed seeds are an exploratory confirmation under a "
            "normal approximation; a negative or imprecise result does not "
            "falsify the mechanism generally."),
    }
    common.write(args.out, result)
    print(json.dumps({
        "seed_level": {
            "m0_minus_i0": {
                "values": m0_i0_summary["values"],
                "mean": m0_i0_summary["mean"],
                "upper": m0_i0_summary[
                    "one_sided_975_bonferroni_upper"],
            },
            "m0_minus_c0": {
                "values": m0_c0_summary["values"],
                "mean": m0_c0_summary["mean"],
                "upper": m0_c0_summary[
                    "one_sided_975_bonferroni_upper"],
            },
            "primary": primary,
        },
        "per_seed_original": {
            seed: per_seed[str(seed)]["original_gate"]["gate_passed"]
            for seed in seeds},
        "per_seed_late": {
            seed: per_seed[str(seed)]["late_gate"]["gate_passed"]
            for seed in seeds},
    }, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--arms-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
