"""T0089 descriptive P/F/L analysis with a paired block bootstrap."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0073_common as common


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def bpb(rows, key="content"):
    nll = sum(row[key]["nll_sum"] for row in rows)
    count = sum(row[key]["bytes"] for row in rows)
    return nll / count if count else None


def group_rows(per_block, block_to_group):
    groups = {}
    for row in per_block:
        key = block_to_group[row["block_id"]]
        entry = groups.setdefault(key, {"content": {"nll_sum": 0.0, "bytes": 0}})
        entry["content"]["nll_sum"] += row["content"]["nll_sum"]
        entry["content"]["bytes"] += row["content"]["bytes"]
    return [groups[key] for key in sorted(groups)]


def bootstrap_paired(left, right, *, seed=42, draws=10000):
    """Pooled-byte BPB difference left - right over paired blocks."""
    if len(left) != len(right):
        raise ValueError("block sets differ")
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        indices = [rng.randrange(len(left)) for _ in range(len(left))]
        l_nll = sum(left[index]["content"]["nll_sum"] for index in indices)
        l_bytes = sum(left[index]["content"]["bytes"] for index in indices)
        r_nll = sum(right[index]["content"]["nll_sum"] for index in indices)
        r_bytes = sum(right[index]["content"]["bytes"] for index in indices)
        values.append(l_nll / l_bytes - r_nll / r_bytes)
    values.sort()
    return {
        "draws": draws,
        "mean": statistics.mean(values),
        "p2_5": values[int(0.025 * draws)],
        "p97_5": values[int(0.975 * draws) - 1],
        "fraction_positive": sum(value > 0 for value in values) / draws,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms-root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--eval-blocks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = load(args.plan)
    eval_blocks = load(args.eval_blocks)
    block_to_group = {row["block_id"]: row["group_id"]
                      for row in eval_blocks["blocks"]}
    expected = plan["plan"]
    arms = {}
    for arm in ("P", "F", "L"):
        root = args.arms_root / arm
        run = load(root / "run.json")
        history = run["history"]
        if len(history) != len(expected):
            raise RuntimeError(f"{arm} history length mismatch")
        for row, item in zip(history, expected):
            if row["block_ids"] != item["block_ids"]:
                raise RuntimeError(f"{arm} plan order mismatch")
            if row["content_after"] != item["content_after"]:
                raise RuntimeError(f"{arm} content accounting mismatch")
        arms[arm] = {
            "run": run,
            "eval": {
                milestone: load(root / f"eval-{milestone}.json")
                for milestone in ("12000000", "24000000")
            },
        }

    analysis = {
        "schema": "splot-t0089-analysis-v1",
        "plan": {key: plan[key] for key in
                 ("total", "steps", "unique_blocks", "checkpoints",
                  "order_sha256")},
        "arms": {},
        "paired_bootstrap": {},
        "descriptive_only": True,
        "decision_margin": None,
        "decision_note": ("No threshold was frozen before outcomes; these are "
                          "descriptive single-seed results, not an adoption gate."),
        "test_blocks_read": False,
    }
    for arm, data in arms.items():
        run = data["run"]
        entry = {
            "history_steps": len(run["history"]),
            "content_targets": run["content_targets"],
            "wall_seconds_last_segment": run["wall_seconds"],
            "peak_allocated_bytes": run["peak_allocated_bytes"],
            "peak_reserved_bytes": run["peak_reserved_bytes"],
            "checkpoint_inventory": run["checkpoint_inventory"],
            "qat": run["qat"],
            "milestones": {},
        }
        for milestone, evaluation in data["eval"].items():
            master = evaluation["master"]
            deployed = evaluation["deployed"]
            entry["milestones"][milestone] = {
                "step": evaluation["step"],
                "master": evaluation["master_summary"],
                "deployed": evaluation["deployed_summary"],
                "payload_bytes": evaluation["payload_bytes"],
                "payload_sha256": evaluation["payload_sha256"],
                "delta_bpb": (deployed["content"]["nll_sum"]
                              / deployed["content"]["bytes"]
                              - master["content"]["nll_sum"]
                              / master["content"]["bytes"]),
                "per_domain": {
                    key: {
                        "master_bpb": master["by_domain"][key]["content"]["nll_sum"]
                        / master["by_domain"][key]["content"]["bytes"],
                        "deployed_bpb": deployed["by_domain"][key]["content"]["nll_sum"]
                        / deployed["by_domain"][key]["content"]["bytes"],
                    } for key in sorted(master["by_domain"])
                },
                "per_language": {
                    key: {
                        "master_bpb": master["by_language"][key]["content"]["nll_sum"]
                        / master["by_language"][key]["content"]["bytes"],
                        "deployed_bpb": deployed["by_language"][key]["content"]["nll_sum"]
                        / deployed["by_language"][key]["content"]["bytes"],
                    } for key in sorted(master["by_language"])
                },
            }
        analysis["arms"][arm] = entry

    analysis["component_bootstrap"] = {}
    analysis["block_bootstrap"] = {}
    for milestone in ("12000000", "24000000"):
        component = {}
        block = {}
        grouped = {}
        for arm in ("P", "F", "L"):
            master = arms[arm]["eval"][milestone]["master"]["per_block"]
            deployed = arms[arm]["eval"][milestone]["deployed"]["per_block"]
            grouped[arm] = {
                "master": group_rows(master, block_to_group),
                "deployed": group_rows(deployed, block_to_group),
            }
            component[arm] = {
                "deployed_minus_master": bootstrap_paired(
                    grouped[arm]["deployed"], grouped[arm]["master"], seed=42),
            }
            block[arm] = {
                "deployed_minus_master": bootstrap_paired(deployed, master,
                                                          seed=42),
            }
        for arm in ("F", "L"):
            component[f"{arm}_minus_P"] = {
                "master": bootstrap_paired(grouped[arm]["master"],
                                           grouped["P"]["master"], seed=42),
                "deployed": bootstrap_paired(grouped[arm]["deployed"],
                                             grouped["P"]["deployed"], seed=42),
            }
            block[f"{arm}_minus_P"] = {
                "master": bootstrap_paired(
                    arms[arm]["eval"][milestone]["master"]["per_block"],
                    arms["P"]["eval"][milestone]["master"]["per_block"],
                    seed=42),
                "deployed": bootstrap_paired(
                    arms[arm]["eval"][milestone]["deployed"]["per_block"],
                    arms["P"]["eval"][milestone]["deployed"]["per_block"],
                    seed=42),
            }
        analysis["component_bootstrap"][milestone] = component
        analysis["block_bootstrap"][milestone] = block
        analysis["paired_bootstrap"][milestone] = component
    write(args.out, analysis)
    print(json.dumps({
        "arms": {arm: {
            milestone: {
                "master_bpb": analysis["arms"][arm]["milestones"][milestone]["master"]["content_bpb"],
                "deployed_bpb": analysis["arms"][arm]["milestones"][milestone]["deployed"]["content_bpb"],
            } for milestone in ("12000000", "24000000")
        } for arm in ("P", "F", "L")},
        "bootstrap_24m": analysis["paired_bootstrap"]["24000000"],
    }, indent=2))


if __name__ == "__main__":
    main()
