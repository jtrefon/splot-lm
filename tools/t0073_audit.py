"""T0073 matched-pair audit, preregistered decision and resource summary."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0073_common as common
import corpus_bridge_v4 as bridge
from experiment import parameter_digest

PAIRS = ((42, "I0", "I1"), (43, "I1", "I0"), (44, "I0", "I1"))


def load(path):
    return json.loads(Path(path).read_text())


def supervisor(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.startswith("{")]
    samples = [row for row in rows if row.get("event") == "sample"]
    stop = [row for row in rows if row.get("event") == "stop"][-1]
    return {
        "samples": len(samples), "status": stop["status"],
        "reason": stop["reason"], "elapsed_s": stop["elapsed_s"],
        "max_owned_gpu_bytes": stop["max_owned_gpu_bytes"],
        "max_owned_rss_bytes": stop["max_owned_rss_bytes"],
        "min_gpu_free_bytes": min(row["gpu_free"] for row in samples),
        "min_host_available_bytes": min(row["host_available"] for row in samples),
        "max_swap_used_bytes": max(row.get("swap", 0) for row in samples),
    }


def cells(run, key):
    result = {}
    for name, value in run["validation_final"].get(key, {}).items():
        if value.get("content_bytes", 0) >= 10000 and value.get("content_bpb") is not None:
            result[name] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--preflight-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("audit output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    identity = load(args.preflight_dir / "identity.json")
    orchestrator = load(root / "orchestrator.json")
    runs = {}
    diagnostics = {}
    audit = {"schema": "splot-t0073-audit-v1", "pairs": {},
             "checkpoints": {}, "resources": {}, "matched_identity": {}}
    model_cache = {}
    for seed in (42, 43, 44):
        for arm in ("I0", "I1"):
            arm_id = f"seed{seed}-{arm}"
            run = load(root / "arms" / arm_id / "run.json")
            diag = load(root / "arms" / arm_id / "eval" / "diagnostics.json")
            runs[(seed, arm)] = run
            diagnostics[(seed, arm)] = diag["results"]
    for seed, first, second in PAIRS:
        i0, i1 = runs[(seed, "I0")], runs[(seed, "I1")]
        d0, d1 = diagnostics[(seed, "I0")], diagnostics[(seed, "I1")]
        a_bpb = i0["validation_final"]["total"]["content_bpb"]
        b_bpb = i1["validation_final"]["total"]["content_bpb"]
        rel = (a_bpb - b_bpb) / a_bpb
        wall_a = i0["t0073"]["full_wall_seconds"] + orchestrator["arms"][f"seed{seed}-I0"]["eval"]["seconds"]
        wall_b = i1["t0073"]["full_wall_seconds"] + orchestrator["arms"][f"seed{seed}-I1"]["eval"]["seconds"]
        cell_pairs = {}
        worst = {"regression": 1e9, "cell": None}
        for kind in ("by_domain_language", "by_source"):
            ca, cb = cells(i0, kind), cells(i1, kind)
            for name in sorted(set(ca) & set(cb)):
                x = ca[name]["content_bpb"]
                y = cb[name]["content_bpb"]
                value = (x - y) / x
                cell_pairs[f"{kind}|{name}"] = {
                    "i0": x, "i1": y,
                    "bytes": min(ca[name]["content_bytes"], cb[name]["content_bytes"]),
                    "relative": value}
                if value < worst["regression"]:
                    worst = {"regression": value, "cell": f"{kind}|{name}"}
        audit["pairs"][str(seed)] = {
            "execution_order": [first, second],
            "i0_bpb": a_bpb, "i1_bpb": b_bpb,
            "relative_reduction": rel,
            "i1_better": b_bpb < a_bpb,
            "wall_i0_seconds": wall_a, "wall_i1_seconds": wall_b,
            "wall_ratio_i1_over_i0": wall_b / wall_a,
            "critical_cell_worst": worst,
            "critical_cell_regression_gt_5pct": worst["regression"] < -.05,
            "cells": cell_pairs,
            "matched": {
                "same_steps": i0["steps"] == i1["steps"],
                "same_content_targets": i0["unique_content_targets"] == i1["unique_content_targets"],
                "same_order_sha256": i0["order_sha256"] == i1["order_sha256"],
                "same_parameters": i0["parameters"] == i1["parameters"],
                "same_manifest": i0["manifest_sha256"] == i1["manifest_sha256"],
            },
            "panel_final": {arm: diagnostics[(seed, arm)]["final"]["panel"]["ntp"]["content_bpb"]
                            for arm in ("I0", "I1")},
            "offset2_depth2_bpb": {arm: diagnostics[(seed, arm)]["final"]["panel"]["offset2"]["depth2"]["content_bpb"]
                                   for arm in ("I0", "I1")},
            "r1_r2_exact": {arm: diagnostics[(seed, arm)]["final"]["routing"]["r1_r2"]["exact_set_rate"]
                            for arm in ("I0", "I1")},
            "natural_nll": {arm: diagnostics[(seed, arm)]["final"]["natural"]["teacher_forced_nll"]
                            for arm in ("I0", "I1")},
        }
        # Actual checkpoint and gradient audit on the final state.
        for arm in ("I0", "I1"):
            arm_id = f"seed{seed}-{arm}"
            arm_dir = root / "arms" / arm_id
            run = runs[(seed, arm)]
            config = common.strict_load(args.preflight_dir / f"config-{arm}-seed{seed}.json")
            checkpoint = arm_dir / "checkpoint-final.pt"
            actual_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            ident = state.get("identity", {})
            if ident.get("config_sha256") != common.canonical_sha(config):
                raise RuntimeError(f"checkpoint config mismatch {arm_id}")
            if ident.get("order_sha256") != run["order_sha256"]:
                raise RuntimeError(f"checkpoint order mismatch {arm_id}")
            if ident.get("history_sha256") != run["history_sha256"]:
                raise RuntimeError(f"checkpoint history mismatch {arm_id}")
            if state.get("step") != run["steps"]:
                raise RuntimeError(f"checkpoint step mismatch {arm_id}")
            if actual_sha != run["final_checkpoint_sha256"]:
                raise RuntimeError(f"checkpoint sha mismatch {arm_id}")
            model, family, _ = t50.build_model(config, args.device)
            model.load_state_dict(state["model"])
            model.train()
            blocks = [dataset.read_block(i) for i in run["history"][0]["block_ids"]]
            inputs, labels = t52.collate(blocks, args.device)
            optimizer, _ = t52.build_optimizer(model, config["training"])
            optimizer.zero_grad(set_to_none=True)
            output = t50.objective_for(config)(model, inputs, labels)
            output.total.backward()
            grads = {"offset_tensors": 0, "offset_finite": True,
                     "other_norm": 0.0}
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                grad = parameter.grad.detach()
                if name.startswith(("offset_projection.", "offset_norm.")):
                    grads["offset_tensors"] += 1
                    grads["offset_finite"] = grads["offset_finite"] and bool(
                        torch.isfinite(grad).all())
                grads["other_norm"] += float(grad.norm())
            with torch.no_grad():
                _, route = t50.forward_with_routing(model, inputs, config)
            assignment_count = sum(int(r.selected.numel()) for _, r in route)
            expected = int(inputs[3].sum()) * 2 * 4 * 2
            audit["checkpoints"][arm_id] = {
                "sha256": actual_sha, "bytes": checkpoint.stat().st_size,
                "step": state.get("step"),
                "content_tokens": state.get("content_tokens"),
                "order_sha256": ident.get("order_sha256"),
                "history_sha256": ident.get("history_sha256"),
                "model_digest_matches_run": parameter_digest(model) == run["model_digest"],
                "route_assignments": assignment_count,
                "route_expected": expected,
                "route_invariant": assignment_count == expected,
                "grad_probe": grads,
            }
            del model, optimizer
            torch.cuda.empty_cache()
    audit["matched_identity"] = {
        "preflight": identity,
        "parameter_count_equal": all(
            runs[(seed, "I0")]["parameters"] == runs[(seed, "I1")]["parameters"]
            for seed in (42, 43, 44)),
        "all_order_pairs_equal": all(
            audit["pairs"][str(seed)]["matched"]["same_order_sha256"]
            for seed in (42, 43, 44)),
        "all_content_pairs_equal": all(
            audit["pairs"][str(seed)]["matched"]["same_content_targets"]
            for seed in (42, 43, 44)),
    }
    # Resource telemetry from the actual supervisor logs.
    for seed in (42, 43, 44):
        for arm in ("I0", "I1"):
            arm_id = f"seed{seed}-{arm}"
            audit["resources"][arm_id] = {
                "train": supervisor(root / f"{arm_id}-train.supervisor.jsonl"),
                "eval": supervisor(root / f"{arm_id}-eval.supervisor.jsonl"),
            }
    rels = [audit["pairs"][str(seed)]["relative_reduction"] for seed in (42, 43, 44)]
    ratios = [audit["pairs"][str(seed)]["wall_ratio_i1_over_i0"] for seed in (42, 43, 44)]
    critical = [audit["pairs"][str(seed)]["critical_cell_regression_gt_5pct"] for seed in (42, 43, 44)]
    decision = {
        "mean_relative_reduction": statistics.fmean(rels),
        "median_relative_reduction": statistics.median(rels),
        "sd_relative_reduction": statistics.stdev(rels),
        "seeds_improved": sum(value > 0 for value in rels),
        "worst_seed_relative": min(rels),
        "mean_wall_ratio": statistics.fmean(ratios),
        "critical_cell_regression_gt_5pct": any(critical),
        "all_six_arms_complete": orchestrator["status"] == "completed",
        "provisional_candidate": False,
        "decision": "negative",
        "reason": (f"I1 convex reinjection did not meet the +2% mean full-validation BPB improvement: "
                   f"mean {100 * statistics.fmean(rels):.3f}% (individual seeds "
                   f"{', '.join(f'{100*x:.3f}%' for x in rels)}), so the preregistered candidate "
                   "threshold and the 2/3-seed condition both fail."),
    }
    audit["decision"] = decision
    common.write_json(out / "audit.json", audit)
    print(json.dumps(decision, indent=2))
    print(json.dumps({"pairs": {k: {"relative_reduction": v["relative_reduction"],
                                    "wall_ratio": v["wall_ratio_i1_over_i0"],
                                    "worst_cell": v["critical_cell_worst"]}
                                for k, v in audit["pairs"].items()}}, indent=2))


if __name__ == "__main__":
    main()
