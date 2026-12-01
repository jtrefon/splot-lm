"""T0064 matched-run analysis, bitwise checks and resource envelope."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def supervisor_stats(path):
    samples = 0
    min_gpu_free = None
    min_host = None
    max_gpu = 0
    max_rss = 0
    max_swap = 0
    elapsed = None
    stop = None
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("event") == "sample":
            samples += 1
            if row.get("gpu_free") is not None:
                min_gpu_free = (row["gpu_free"] if min_gpu_free is None
                                else min(min_gpu_free, row["gpu_free"]))
            min_host = (row["host_available"] if min_host is None
                        else min(min_host, row["host_available"]))
            max_gpu = max(max_gpu, row.get("own_gpu") or 0)
            max_rss = max(max_rss, row.get("rss") or 0)
            max_swap = max(max_swap, row.get("swap") or 0)
        elif row.get("event") == "stop":
            elapsed = row.get("elapsed_s")
            stop = row.get("status")
    return {"samples": samples, "min_gpu_free_bytes": min_gpu_free,
            "min_host_available_bytes": min_host,
            "max_owned_gpu_bytes": max_gpu,
            "max_owned_rss_bytes": max_rss,
            "max_swap_used_bytes": max_swap,
            "elapsed_s": elapsed, "status": stop}


def training_graph(run):
    history = run["history"]
    rows = [row["graph_step"] for row in history
            if row.get("graph_step") is not None]
    calls = sum(row["calls"] for row in rows)
    graph_calls = sum(row["graph_calls"] for row in rows)
    fallback = sum(row["fallback_calls"] for row in rows)
    reasons = {}
    for row in rows:
        for key, value in row["fallback_reasons"].items():
            reasons[key] = reasons.get(key, 0) + value
    per_step = [row["graph_calls"] / row["calls"] if row["calls"] else 0.0
                for row in rows]
    return {
        "steps": len(rows), "calls": calls, "graph_calls": graph_calls,
        "fallback_calls": fallback,
        "coverage": graph_calls / calls if calls else 0.0,
        "fallback_reasons": dict(sorted(reasons.items())),
        "per_step_coverage": {
            "min": min(per_step) if per_step else None,
            "median": statistics.median(per_step) if per_step else None,
            "max": max(per_step) if per_step else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--correctness", required=True, type=Path)
    parser.add_argument("--resource", required=True, type=Path)
    parser.add_argument("--bottleneck", required=True, type=Path)
    parser.add_argument("--reference-supervisor", required=True, type=Path)
    parser.add_argument("--candidate-supervisor", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    ref = load(args.reference)
    cand = load(args.candidate)
    plan = load(args.plan)
    profile = load(args.profile)
    correctness = load(args.correctness)
    resource = load(args.resource)
    bottleneck = load(args.bottleneck)
    ref_sup = supervisor_stats(args.reference_supervisor)
    cand_sup = supervisor_stats(args.candidate_supervisor)
    checkpoint_path = Path(args.candidate).parent / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                            weights_only=True)
    checkpoint_graph_keys = [
        key for key in list(checkpoint["model"]) + list(checkpoint["optimizer"])
        if "graph" in key.lower() or "delta_graph" in key.lower()]
    checkpoint_info = {
        "bytes": checkpoint_path.stat().st_size,
        "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "top_level_keys": sorted(checkpoint),
        "model_tensors": len(checkpoint["model"]),
        "graph_config_present": checkpoint.get("graph_config") is not None,
        "graph_buffer_keys": checkpoint_graph_keys,
        "graph_buffers_absent": not checkpoint_graph_keys,
    }
    ref_steps = [row["end_to_end_seconds"] for row in ref["history"]]
    cand_steps = [row["end_to_end_seconds"] for row in cand["history"]]
    if len(ref_steps) != len(cand_steps):
        raise RuntimeError("arm length mismatch")
    ratios = [c / r for r, c in zip(ref_steps, cand_steps)]
    diffs = [r - c for r, c in zip(ref_steps, cand_steps)]
    order_equal = all(
        r["block_ids"] == c["block_ids"] and r["order_digest"] == c["order_digest"]
        for r, c in zip(ref["history"], cand["history"]))
    objectives_equal = all(
        r["objective"] == c["objective"]
        for r, c in zip(ref["history"], cand["history"]))
    components = {}
    for name in ("data_seconds", "forward_seconds", "backward_seconds",
                 "optimizer_seconds", "check_seconds", "log_seconds"):
        components[name] = {
            "reference_sum": sum(row[name] for row in ref["history"]),
            "candidate_sum": sum(row[name] for row in cand["history"]),
        }
    sustained_shares = {
        name: value["candidate_sum"] / cand["training_seconds"]
        for name, value in components.items()}
    result = {
        "schema": "splot-t0064-analysis-v1",
        "plan": {
            "updates": plan["updates"], "batch_size": plan["batch_size"],
            "unique_blocks": plan["unique_blocks"],
            "content_targets": plan["content_targets"],
            "ntp_labels": plan["ntp_labels"],
            "token_bytes": plan["token_bytes"],
            "ideal_macs": plan["ideal_macs"],
            "order_sha256": plan["order_sha256"],
        },
        "equivalence": {
            "order_and_labels_identical": order_equal,
            "per_step_objectives_bitwise": objectives_equal,
            "final_model_digest_equal": ref["final_model_digest"]
            == cand["final_model_digest"],
            "final_optimizer_digest_equal": ref["final_optimizer_digest"]
            == cand["final_optimizer_digest"],
            "rng_digest_equal": ref["rng_digest"] == cand["rng_digest"],
            "initial_panel_bpb_equal": ref["initial_panel_bpb"]
            == cand["initial_panel_bpb"],
            "final_panel_bpb_equal": ref["final_panel_bpb"]
            == cand["final_panel_bpb"],
            "panel_bpb": ref["final_panel_bpb"],
            "full_validation_equal": ref["full_validation"] == cand["full_validation"],
            "routing_equal": ref["routing"] == cand["routing"],
        },
        "speed": {
            "reference_median_seconds": statistics.median(ref_steps[4:]),
            "candidate_median_seconds": statistics.median(cand_steps[4:]),
            "speedup": statistics.median(ref_steps[4:])
            / statistics.median(cand_steps[4:]),
            "median_reduction": 1 - statistics.median(cand_steps[4:])
            / statistics.median(ref_steps[4:]),
            "paired_ratio_median": statistics.median(ratios[4:]),
            "paired_reduction_median": 1 - statistics.median(ratios[4:]),
            "paired_difference_median_seconds": statistics.median(diffs[4:]),
            "reference_training_seconds": ref["training_seconds"],
            "candidate_training_seconds": cand["training_seconds"],
            "reference_full_wall_seconds": ref_sup["elapsed_s"],
            "candidate_full_wall_seconds": cand_sup["elapsed_s"],
            "full_wall_reduction": 1 - cand_sup["elapsed_s"] / ref_sup["elapsed_s"],
            "reference_tokens_per_second": ref["tokens_per_second"],
            "candidate_tokens_per_second": cand["tokens_per_second"],
        },
        "components": components,
        "memory": {
            "reference_peak_allocated_bytes": ref["peak_cuda_allocated_bytes"],
            "candidate_peak_allocated_bytes": cand["peak_cuda_allocated_bytes"],
            "reference_peak_reserved_bytes": ref["peak_cuda_reserved_bytes"],
            "candidate_peak_reserved_bytes": cand["peak_cuda_reserved_bytes"],
            "candidate_capture_used_bytes": cand["graph"]["capture_used_bytes"],
            "candidate_capture_seconds": cand["graph"]["capture_seconds"],
            "candidate_captured_slots": cand["graph"]["captured_slots"],
            "candidate_budget_bytes": cand["graph"]["budget_bytes"],
            "candidate_capture_limit_bytes": cand["graph"]["capture_limit_bytes"],
            "reserved_cap_bytes": 18 * 1024 ** 3,
            "reserved_within_cap": (ref["peak_cuda_reserved_bytes"]
                                    <= 18 * 1024 ** 3
                                    and cand["peak_cuda_reserved_bytes"]
                                    <= 18 * 1024 ** 3),
        },
        "training_graph": training_graph(cand),
        "supervisor": {"reference": ref_sup, "candidate": cand_sup},
        "resource_checks": {
            "candidate_min_gpu_free_bytes": cand_sup["min_gpu_free_bytes"],
            "candidate_max_owned_gpu_bytes": cand_sup["max_owned_gpu_bytes"],
            "candidate_max_owned_rss_bytes": cand_sup["max_owned_rss_bytes"],
            "candidate_max_swap_used_bytes": cand_sup["max_swap_used_bytes"],
            "vram_free_at_least_4gib": cand_sup["min_gpu_free_bytes"]
            >= 4 * 1024 ** 3,
            "host_available_at_least_4gib": cand_sup["min_host_available_bytes"]
            >= 4 * 1024 ** 3,
            "owned_gpu_at_most_18gib": cand_sup["max_owned_gpu_bytes"]
            <= 18 * 1024 ** 3,
            "rss_at_most_8gib": cand_sup["max_owned_rss_bytes"]
            <= 8 * 1024 ** 3,
            "resource_probe_passed": resource["passed"],
        },
        "profile": profile["tradeoffs"],
        "post_capture_bottleneck": {
            "components": bottleneck["components"],
            "modules": bottleneck["modules"],
            "next": bottleneck["next_bottleneck"],
            "sustained_component_shares": sustained_shares,
        },
        "checkpoint": checkpoint_info,
        "correctness": {
            "passed": correctness["passed"],
            "cpu_oracle_passed": correctness["cpu_oracle"]["passed"],
            "one_step_bitwise": correctness["one_step_full"]["passed"],
            "mixed_fallback": correctness["mixed_fallback"]["passed"],
            "slot_reuse": correctness["slot_reuse"]["passed"],
            "checkpoint_resume": correctness["checkpoint_resume"]["passed"],
        },
        "test_blocks_read": False,
    }
    result["gates"] = {
        "median_reduction_at_least_20pct": result["speed"]["median_reduction"]
        >= 0.20,
        "bitwise_model_optimizer_rng": (
            result["equivalence"]["final_model_digest_equal"]
            and result["equivalence"]["final_optimizer_digest_equal"]
            and result["equivalence"]["rng_digest_equal"]),
        "panel_bpb_unchanged": result["equivalence"]["final_panel_bpb_equal"],
        "reserved_within_18gib": result["memory"]["reserved_within_cap"],
        "resource_envelope": all(result["resource_checks"][key] for key in
                                 ("vram_free_at_least_4gib",
                                  "host_available_at_least_4gib",
                                  "owned_gpu_at_most_18gib",
                                  "rss_at_most_8gib",
                                  "resource_probe_passed")),
        "correctness_passed": result["correctness"]["passed"],
        "graph_buffers_not_serialized": checkpoint_info["graph_buffers_absent"],
    }
    result["passed"] = all(result["gates"].values())
    write(args.out, result)
    print(json.dumps({key: result[key] for key in
                      ("equivalence", "speed", "memory", "training_graph",
                       "resource_checks", "gates", "passed")}, indent=2))


if __name__ == "__main__":
    main()
