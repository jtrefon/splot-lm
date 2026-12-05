#!/usr/bin/env python3
"""T0090 attempt-005 lightweight actual-shape identity and parity audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from optimizers import build_optimizer
from splot import DenseConfig, RecurrentConfig
from splot.allocation_control import C0_PARAMETERS, SPLOTCapacityLM
from splot.sparse import SPLOTLM
from splot.splot_memory import SPLOTMemoryLM
from t0091_common import build_baseline, build_m0, make_bilingual_packed_batch


def _recurrence(config):
    return RecurrentConfig(dense=DenseConfig(**config["dense"]),
                           **config["recurrence"])


def _count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def run(config, c0_config):
    torch.manual_seed(0)
    i0 = build_baseline(config, seed=0, pass_routers=1)
    torch.manual_seed(0)
    c0 = SPLOTCapacityLM(
        _recurrence(c0_config),
        expert_intermediate=c0_config["expert_intermediate"],
        pass_routers=1,
        hidden1=c0_config["control"]["hidden1"],
        hidden2=c0_config["control"]["hidden2"])
    left, right = i0.state_dict(), c0.state_dict()
    common = set(left) & set(right)
    common_exact = all(torch.equal(left[key], right[key]) for key in common)
    extras = sorted(set(right) - set(left))
    _, policy = build_optimizer(c0, c0_config["training"])
    groups = policy["partition"]["groups"]
    roles = {entry["name"]: entry["role"]
             for group in ("muon", "adamw")
             for entry in groups[group]["entries"]}
    c0_identity = {
        "parameters": _count(c0),
        "control_parameters": c0.control_parameter_count(),
        "control_macs_per_token": c0.control_active_macs_per_token(),
        "common_state_exact": common_exact,
        "extra_keys": extras,
        "default_has_no_control": not any("control." in key for key in left),
        "all_control_trainable": all(parameter.requires_grad
                                     for parameter in c0.control.parameters()),
        "partition": {
            "muon": groups["muon"]["numel"],
            "adamw": groups["adamw"]["numel"],
            "frozen": groups["frozen"]["numel"],
            "roles": {key: value for key, value in roles.items()
                      if key.startswith("control.")},
        },
    }
    del c0
    torch.manual_seed(0)
    c0r = SPLOTCapacityLM(
        _recurrence(c0_config),
        expert_intermediate=c0_config["expert_intermediate"],
        pass_routers=2,
        hidden1=c0_config["control"]["hidden1"],
        hidden2=c0_config["control"]["hidden2"])
    c0r_count = _count(c0r)
    del c0r
    torch.manual_seed(0)
    m0 = build_m0(config, seed=0, pass_routers=1)
    m0_count = _count(m0)
    del m0
    torch.manual_seed(0)
    m0r = build_m0(config, seed=0, pass_routers=2)
    m0r_count = _count(m0r)
    del m0r
    checks = {
        "i0_count": _count(i0) == 36763620,
        "c0_count": c0_identity["parameters"] == 37911269,
        "c0_delta": c0_identity["parameters"] - _count(i0) == C0_PARAMETERS,
        "c0_control_count": c0_identity["control_parameters"] == C0_PARAMETERS,
        "c0_macs": c0_identity["control_macs_per_token"] == 1145709,
        "common_exact": common_exact,
        "extras_control": bool(extras) and all(
            key.startswith("control.") for key in extras),
        "default_no_control": c0_identity["default_has_no_control"],
        "all_control_trainable": c0_identity["all_control_trainable"],
        "partition_total": groups["muon"]["numel"] + groups["adamw"]["numel"]
        == 37911269,
        "c0_router_count": c0r_count == 37923557,
        "m0_count": m0_count == 37911269,
        "m0_router_count": m0r_count == 37923557,
    }
    return {"checks": checks, "all_passed": all(checks.values()),
            "i0_parameters": _count(i0),
            "c0": c0_identity,
            "c0_router_parameters": c0r_count,
            "m0_parameters": m0_count,
            "m0_router_parameters": m0r_count}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--c0-config", required=True, type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    c0_config = json.loads(args.c0_config.read_text())
    result = run(config, c0_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"checks": result["checks"]}, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
