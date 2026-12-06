"""T0092 paired group comparison for S vs R and S vs D final checkpoints.

The validation group records stay local; only pooled differences, group counts,
language/domain strata and bootstrap intervals are published.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0092_common as common
import t0092_eval as evaluation

LN2 = math.log(2)


def _groups(config, checkpoint, stream, device):
    model, _, _ = common.build_model(config, device)
    state = common.atomic_load(checkpoint)
    model.load_state_dict(state["model"])
    dataset = bridge.V4Dataset.open(stream, common.MANIFEST)
    report = evaluation.evaluate_validation(
        model, dataset, config, device=device, batch_size=4,
        oracle_samples=0, routing_blocks=0, aux_blocks=0,
        return_groups=True)
    return report


def _paired(left, right, label):
    keys = sorted(set(left["groups"]) & set(right["groups"]))
    if len(keys) != len(left["groups"]) or len(keys) != len(right["groups"]):
        raise ValueError("group sets differ")
    nll_left = np.array([left["groups"][key]["content_nll"] for key in keys],
                        dtype=np.float64)
    nll_right = np.array([right["groups"][key]["content_nll"] for key in keys],
                         dtype=np.float64)
    bytes_ = np.array([left["groups"][key]["content_bytes"] for key in keys],
                      dtype=np.float64)
    right_bytes = np.array([right["groups"][key]["content_bytes"] for key in keys],
                           dtype=np.float64)
    if not np.array_equal(bytes_, right_bytes):
        raise ValueError("group byte denominators differ")
    if np.any(bytes_ <= 0):
        raise ValueError("empty group denominator")
    delta = nll_right - nll_left
    pooled = float(delta.sum() / (LN2 * bytes_.sum()))
    rng = np.random.default_rng(42)
    draws = np.empty(10000, dtype=np.float64)
    count = len(keys)
    for index in range(draws.size):
        sample = rng.integers(0, count, count)
        draws[index] = delta[sample].sum() / (LN2 * bytes_[sample].sum())
    strata = {}
    for name, field in (("language", "language"), ("domain", "domain")):
        values = sorted({left["groups"][key].get(field) for key in keys})
        for value in values:
            mask = np.array([left["groups"][key].get(field) == value
                             for key in keys], dtype=bool)
            if not mask.any():
                continue
            strata[f"{name}:{value}"] = {
                "groups": int(mask.sum()),
                "bytes": int(bytes_[mask].sum()),
                "pooled_bpb_difference": float(
                    delta[mask].sum() / (LN2 * bytes_[mask].sum())),
            }
    return {
        "schema": "splot-t0092-paired-v1",
        "comparison": label,
        "groups": count,
        "bytes": int(bytes_.sum()),
        "pooled_bpb_difference": pooled,
        "bootstrap": {
            "resamples": int(draws.size),
            "seed": 42,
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


def _point_bpb(path):
    return common.load(path)["total"]["content_bpb"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--config-s", required=True, type=Path)
    parser.add_argument("--config-r", required=True, type=Path)
    parser.add_argument("--config-d", required=True, type=Path)
    parser.add_argument("--s-dir", required=True, type=Path)
    parser.add_argument("--r-dir", required=True, type=Path)
    parser.add_argument("--d-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    configs = {
        "S": common.load_config(args.config_s),
        "R": common.load_config(args.config_r),
        "D": common.load_config(args.config_d),
    }
    dirs = {"S": args.s_dir, "R": args.r_dir, "D": args.d_dir}
    groups = {}
    for arm in ("S", "R", "D"):
        checkpoint = dirs[arm] / "checkpoint-100000000.pt"
        groups[arm] = _groups(configs[arm], checkpoint, args.stream,
                              args.device)
    out = {}
    out["r_vs_s"] = _paired(groups["S"], groups["R"], "R_minus_S")
    out["d_vs_s"] = _paired(groups["S"], groups["D"], "D_minus_S")
    # Frozen T0091 router gate uses point BPB at 25/50/100M.
    points = {}
    for arm in ("S", "R", "D"):
        points[arm] = {
            milestone: _point_bpb(dirs[arm] / f"validation-{milestone}.json")
            for milestone in ("000M", "025M", "050M", "100M")}
    r25 = points["R"]["025M"] - points["S"]["025M"]
    r50 = points["R"]["050M"] - points["S"]["050M"]
    r100 = points["R"]["100M"] - points["S"]["100M"]
    gate = {
        "noninferiority_25m_margin": 0.005,
        "gain_50m_or_100m_margin": 0.01,
        "r_minus_s_25m": r25,
        "r_minus_s_50m": r50,
        "r_minus_s_100m": r100,
        "noninferiority_25m": r25 <= 0.005,
        "gain_50m": -r50 >= 0.01,
        "gain_100m": -r100 >= 0.01,
        "gate_passed": (r25 <= 0.005 and (-r50 >= 0.01 or -r100 >= 0.01)),
        "no_early_quality_stop": True,
    }
    out["points"] = points
    out["r_gate"] = gate
    common.write(args.out, out)
    print(json.dumps({
        "r_vs_s": out["r_vs_s"],
        "d_vs_s": out["d_vs_s"],
        "r_gate": gate,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
