#!/usr/bin/env python3
"""Neutral pre/post T0091 default-state and checkpoint compatibility probe.

Run the same file against the pre-change tree and the candidate tree:

``PYTHONPATH=<tree>/src:<tree>/tools python3 <tree>/tools/t0091_crosscheck.py``

Old mode uses only APIs present before T0091.  It writes a temporary state
dict payload outside the evidence directory; the new mode loads it with
``strict=True`` and compares default output/route digests.  The probe also
builds the candidate with cloned R2 routers and checks common tensors, output
and selected routes against the shared-router default on the same partition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from splot.mtp import training_objective
from t0080_common import model_digest
from t0090_common import (build_baseline as old_build_baseline,
                          build_m0 as old_build_m0, load_config,
                          make_packed_batch)


def _tensor_digest(value) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(str(tensor.dtype).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _route_digest(routing) -> str:
    digest = hashlib.sha256()
    for key, route in routing:
        digest.update(repr(key).encode())
        digest.update(_tensor_digest(route.probabilities).encode())
        digest.update(_tensor_digest(route.selected).encode())
        digest.update(_tensor_digest(route.weights).encode())
    return digest.hexdigest()


def _state_digest(state) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(_tensor_digest(state[key]).encode())
    return digest.hexdigest()


def _run(model, inputs):
    model.eval()
    with torch.no_grad():
        out = model(*inputs, loops=2, readouts=(1, 2))
    return {
        "logits": {str(depth): _tensor_digest(value)
                   for depth, value in out.logits.items()},
        "routes": _route_digest(out.routing),
        "model": model_digest(model),
    }


def _old(config, inputs, dump):
    baseline = old_build_baseline(config, seed=0)
    memory = old_build_m0(config, seed=0)
    payload = {
        "baseline": baseline.state_dict(),
        "memory": memory.state_dict(),
        "baseline_config": config,
        "memory_config": config,
    }
    torch.save(payload, dump)
    return {
        "schema": "splot-T0091-crosscheck-old-v1",
        "source": "pre-T0091",
        "default_parameter_count": sum(parameter.numel()
                                       for parameter in baseline.parameters()),
        "default_m0_parameter_count": sum(parameter.numel()
                                          for parameter in memory.parameters()),
        "default_state_digest": _state_digest(baseline.state_dict()),
        "default_m0_state_digest": _state_digest(memory.state_dict()),
        "default_output": _run(baseline, inputs),
        "default_m0_output": _run(memory, inputs),
        "default_state_keys": len(baseline.state_dict()),
        "default_m0_state_keys": len(memory.state_dict()),
    }


def _new(config, inputs, dump):
    from t0091_common import build_baseline, build_m0
    baseline = build_baseline(config, seed=0, pass_routers=1)
    memory = build_m0(config, seed=0, pass_routers=1)
    candidate = build_baseline(config, seed=0, pass_routers=2)
    memory_candidate = build_m0(config, seed=0, pass_routers=2)
    payload = torch.load(dump, map_location="cpu", weights_only=False)
    baseline.load_state_dict(payload["baseline"])
    memory.load_state_dict(payload["memory"])
    loaded = True
    old_output = json.loads((dump.parent / "crosscheck-old.json").read_text())
    left = baseline.state_dict()
    right = candidate.state_dict()
    common = set(left) & set(right)
    common_exact = all(torch.equal(left[key], right[key]) for key in common)
    extra = sorted(set(right) - set(left))
    memory_left = memory.state_dict()
    memory_right = memory_candidate.state_dict()
    memory_common = set(memory_left) & set(memory_right)
    memory_common_exact = all(torch.equal(memory_left[key], memory_right[key])
                              for key in memory_common)
    memory_extra = sorted(set(memory_right) - set(memory_left))
    default_output = _run(baseline, inputs)
    default_m0_output = _run(memory, inputs)
    candidate_output = _run(candidate, inputs)
    memory_candidate_output = _run(memory_candidate, inputs)
    checks = {
        "old_checkpoint_loads": loaded,
        "default_state_digest":
            _state_digest(left) == old_output["default_state_digest"],
        "default_m0_state_digest":
            _state_digest(memory_left) == old_output["default_m0_state_digest"],
        "default_parameter_count":
            sum(parameter.numel() for parameter in baseline.parameters())
            == old_output["default_parameter_count"],
        "default_m0_parameter_count":
            sum(parameter.numel() for parameter in memory.parameters())
            == old_output["default_m0_parameter_count"],
        "default_output": default_output == old_output["default_output"],
        "default_m0_output": default_m0_output == old_output["default_m0_output"],
        "candidate_common_exact": common_exact,
        "candidate_extra_keys": extra == [
            f"core.{index}.moe.pass_router.weight" for index in range(4)],
        "memory_candidate_common_exact": memory_common_exact,
        "memory_candidate_extra_keys": memory_extra == [
            f"core.{index}.moe.pass_router.weight" for index in range(4)],
        "candidate_clone_logits":
            candidate_output["logits"] == default_output["logits"],
        "candidate_clone_routes":
            candidate_output["routes"] == default_output["routes"],
        "memory_candidate_clone_logits":
            memory_candidate_output["logits"] == default_m0_output["logits"],
        "memory_candidate_clone_routes":
            memory_candidate_output["routes"] == default_m0_output["routes"],
    }
    return {
        "schema": "splot-T0091-crosscheck-new-v1",
        "source": "candidate",
        "default_parameter_count": sum(parameter.numel()
                                       for parameter in baseline.parameters()),
        "candidate_parameter_count": sum(parameter.numel()
                                         for parameter in candidate.parameters()),
        "default_m0_parameter_count": sum(parameter.numel()
                                          for parameter in memory.parameters()),
        "memory_candidate_parameter_count": sum(
            parameter.numel() for parameter in memory_candidate.parameters()),
        "candidate_state_keys": len(right),
        "candidate_extra_keys": extra,
        "candidate_common_exact": common_exact,
        "memory_candidate_extra_keys": memory_extra,
        "memory_candidate_common_exact": memory_common_exact,
        "default_output": default_output,
        "default_m0_output": default_m0_output,
        "candidate_output": candidate_output,
        "memory_candidate_output": memory_candidate_output,
        "checks": checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dump", required=True, type=Path)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--mode", choices=("old", "new"), required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.config)
    config["training"]["sequence_length"] = args.length
    config["training"]["batch_size"] = args.batch
    inputs, _ = make_packed_batch(args.length, args.batch,
                                  vocab=config["dense"]["vocab_size"], seed=9)
    result = (_old(config, inputs, args.dump) if args.mode == "old"
              else _new(config, inputs, args.dump))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"mode": args.mode,
                      "checks": result.get("checks", "old-probe-written")},
                     indent=2))
    return 0 if args.mode == "old" or all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
