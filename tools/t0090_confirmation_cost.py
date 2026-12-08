"""T0090/011 full cost accounting for the nine confirmation arms.

Aggregates measured training, evaluation, checkpoint, address and sparse
phases, memory/reserved bytes, table/moment size and committed counts.  It
does not infer equal-MAC or wall-time equivalence.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

MILESTONES = ("000M", "025M", "050M", "100M")


def _phase_sums(history_path):
    sums = {}
    rows = 0
    for row in common.read_jsonl(history_path):
        rows += 1
        for key, value in (row.get("phase_seconds") or {}).items():
            sums[key] = sums.get(key, 0.0) + float(value)
    return {"rows": rows, "phase_seconds": sums,
            "phase_total_seconds": sum(sums.values())}


def _arm(directory):
    run = common.load(Path(directory) / "run.json")
    history = Path(directory) / "history.jsonl"
    phases = _phase_sums(history)
    validation = {}
    for milestone in MILESTONES:
        report = common.load(Path(directory)
                             / f"validation-{milestone}.json")
        validation[milestone] = {
            "seconds": report["seconds"],
            "content_bpb": report["total"]["content_bpb"],
            "content_labels": report["total"]["content_labels"],
            "content_bytes": report["total"]["content_bytes"],
            "eos_mean_nll": report["total"]["eos_mean_nll"],
        }
    checkpoint_bytes = sum(int(value["bytes"])
                           for value in run.get("checkpoints", {}).values())
    latest = Path(directory) / "checkpoint-latest.pt"
    if latest.is_file() and "latest" not in run.get("checkpoints", {}):
        checkpoint_bytes += latest.stat().st_size
    private_dir = Path(directory).parent.parent / "private" / (
        f"seed-{run['seed']}") / run["arm"]
    private_bytes = sum(path.stat().st_size for path in private_dir.glob("*.json")) \
        if private_dir.is_dir() else 0
    memory = run.get("memory_stats") or {}
    sparse = run.get("sparse_optimizer_inventory")
    return {
        "seed": run["seed"],
        "arm": run["arm"],
        "updates": run["updates"],
        "unique_content_targets": run["unique_content_targets"],
        "ntp_labels": run["ntp_labels"],
        "a2_labels": run["a2_labels"],
        "content_bytes": run["content_bytes"],
        "wall_seconds": run["wall_seconds"],
        "training_only_seconds": run["training_only_seconds"],
        "history_phase_sums": phases,
        "validation_seconds": {
            milestone: validation[milestone]["seconds"]
            for milestone in MILESTONES},
        "evaluation_seconds_total": sum(
            validation[milestone]["seconds"] for milestone in MILESTONES),
        "checkpoint_bytes": checkpoint_bytes,
        "private_capability_bytes": private_bytes,
        "peak_allocated_bytes": run.get("peak_allocated_bytes"),
        "peak_reserved_bytes": run.get("peak_reserved_bytes"),
        "rss_kb": run.get("rss_kb"),
        "inventory": run.get("inventory"),
        "sparse_optimizer_inventory": sparse,
        "table_bytes": (memory.get("table_bytes")
                        if memory else (run.get("inventory") or {}).get(
                            "table_bytes")),
        "address": {
            key: memory.get(key) for key in (
                "address_generation_forwards", "address_plan_reuses",
                "address_metadata_bytes", "address_transfer_bytes",
                "lookups", "duplicate_lookups", "unique_keys", "rows_used",
                "collisions", "missing", "table_bytes", "table_parameters")
            if key in memory},
        "sparse": {
            "rows": sparse.get("rows") if sparse else None,
            "bytes": sparse.get("bytes") if sparse else None,
            "elements": sparse.get("elements") if sparse else None,
            "finite": sparse.get("finite") if sparse else None,
            "transactions": sparse.get("transactions") if sparse else None,
        },
        "validation": validation,
    }


def run(args):
    study = common.load(args.study)
    seeds = [int(value) for value in study["seeds"]]
    preflight_root = Path(args.preflight_root)
    arms = {}
    for seed in seeds:
        for arm in common.ARMS:
            directory = Path(args.arms_root) / f"seed-{seed}" / arm
            arms[f"seed-{seed}/{arm}"] = _arm(directory)
    power = None
    if args.powerloss is not None and Path(args.powerloss).is_file():
        power = common.load(args.powerloss)
        key = power.get("arm_key")
        if key in arms:
            pre_loss = float(power.get("pre_loss_elapsed_seconds") or 0.0)
            arms[key]["pre_loss_elapsed_seconds"] = pre_loss
            arms[key]["total_observed_wall_seconds"] = (
                arms[key]["wall_seconds"] + pre_loss)
            arms[key]["throughput_valid"] = False
    seed_totals = {}
    for seed in seeds:
        rows = [value for key, value in arms.items()
                if key.startswith(f"seed-{seed}/")]
        seed_totals[str(seed)] = {
            "wall_seconds": sum(
                row.get("total_observed_wall_seconds",
                        row["wall_seconds"]) for row in rows),
            "training_only_seconds": sum(
                row["training_only_seconds"] for row in rows),
            "evaluation_seconds_total": sum(
                row["evaluation_seconds_total"] for row in rows),
            "checkpoint_bytes": sum(row["checkpoint_bytes"] for row in rows),
            "peak_reserved_bytes": max(
                row["peak_reserved_bytes"] for row in rows),
            "updates": sum(row["updates"] for row in rows),
            "content_targets": sum(
                row["unique_content_targets"] for row in rows),
            "ntp_labels": sum(row["ntp_labels"] for row in rows),
            "a2_labels": sum(row["a2_labels"] for row in rows),
            "cost_ratios": common.load(
                preflight_root / f"seed-{seed}" / "preflight.json")[
                    "cost_ratios"],
        }
    final_bpb = {
        str(seed): {
            arm: arms[f"seed-{seed}/{arm}"]["validation"]["100M"][
                "content_bpb"] for arm in common.ARMS}
        for seed in seeds}
    seed_sd = {
        arm: statistics.stdev(
            [final_bpb[str(seed)][arm] for seed in seeds])
        for arm in common.ARMS}
    result = {
        "schema": "splot-t0090-confirmation-cost-v1",
        "task": "T0090",
        "attempt": "011",
        "seeds": seeds,
        "arms": arms,
        "seed_totals": seed_totals,
        "final_bpb": final_bpb,
        "final_bpb_seed_sd": seed_sd,
        "training_seed_dependence_distinct_from_group_variance": True,
        "total_committed_counts": {
            "updates": sum(row["updates"] for row in arms.values()),
            "content_targets": sum(
                row["unique_content_targets"] for row in arms.values()),
            "ntp_labels": sum(row["ntp_labels"] for row in arms.values()),
            "a2_labels": sum(row["a2_labels"] for row in arms.values()),
            "arms": len(arms),
        },
        "total_observed_wall_seconds": sum(
            row.get("total_observed_wall_seconds", row["wall_seconds"])
            for row in arms.values()),
        "total_training_only_seconds": sum(
            row["training_only_seconds"] for row in arms.values()),
        "total_evaluation_seconds": sum(
            row["evaluation_seconds_total"] for row in arms.values()),
        "total_checkpoint_bytes": sum(
            row["checkpoint_bytes"] for row in arms.values()),
        "phases_note": (
            "Training phase sums come from the committed history rows; "
            "evaluation and checkpoint bytes are measured separately. "
            "Pre-interruption elapsed time is added to observed wall without "
            "being called downtime; throughput is invalid for an interrupted "
            "arm."),
        "equal_mac_claim": False,
        "wall_time_equivalence_claim": False,
        "no_power_interruption": power is None,
        "power_interruption": power,
    }
    common.write(args.out, result)
    print(json.dumps({
        "total_committed_counts": result["total_committed_counts"],
        "total_observed_wall_seconds": result[
            "total_observed_wall_seconds"],
        "total_training_only_seconds": result[
            "total_training_only_seconds"],
        "seed_totals": {
            seed: {
                "wall_seconds": seed_totals[seed]["wall_seconds"],
                "cost_ratios": seed_totals[seed]["cost_ratios"],
            } for seed in seed_totals},
    }, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--arms-root", required=True, type=Path)
    parser.add_argument("--preflight-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--powerloss", type=Path)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
