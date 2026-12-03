"""Freeze the T0089 24M matched plan and P/F/L configs before outcomes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0073_common as t73
from splot.qat import late_switch


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--target", type=int, default=24_000_000)
    parser.add_argument("--max", type=int, default=24_010_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    manifest = load(args.dataset_root / "manifest.json")
    content = {}
    for page in manifest["block_pages"]:
        if page["split"] != "train":
            continue
        for line in (args.dataset_root / page["path"]).open():
            row = json.loads(line)
            content[row["block_id"]] = row["content_tokens"]
    schedule = dataset.schedule("train", 8, args.seed)
    plan = []
    total = 0
    seen = set()
    batch = []
    marks = {}
    thresholds = [12_000_000, 24_000_000]
    for entry in schedule.epoch_order(0):
        batch.append(entry)
        if len(batch) < 8:
            continue
        ids = [item["block_id"] for item in batch]
        amount = sum(content[block_id] for block_id in ids)
        if total + amount > args.max:
            break
        plan.append({"step": len(plan), "block_ids": ids,
                     "content_before": total, "content": amount,
                     "content_after": total + amount,
                     "groups": [item["group_id"] for item in batch],
                     "epochs": [item["epoch"] for item in batch],
                     "repeats": [item["repeat"] for item in batch]})
        total += amount
        for block_id in ids:
            if block_id in seen:
                raise RuntimeError("plan repeats a block")
            seen.add(block_id)
        while thresholds and total >= thresholds[0]:
            marks[str(thresholds[0])] = {"step": len(plan),
                                         "content_after": total}
            thresholds.pop(0)
        if total >= args.target:
            break
        batch = []
    if not args.target <= total <= args.max:
        raise RuntimeError(f"plan total outside target: {total}")
    if len(marks) != 2:
        raise RuntimeError(f"plan did not reach both milestones: {marks}")
    order_sha = hashlib.sha256(t73.canonical(
        [row["block_ids"] for row in plan])).hexdigest()
    plan_doc = {
        "schema": "splot-t0089-plan-v1",
        "seed": args.seed,
        "target": args.target,
        "max": args.max,
        "total": total,
        "steps": len(plan),
        "unique_blocks": len(seen),
        "checkpoints": marks,
        "order_sha256": order_sha,
        "plan": plan,
    }
    out = Path(args.out_dir)
    plan_path = out / "plan-seed42.json"
    write(plan_path, plan_doc)

    base = load(args.base_config)
    total_steps = len(plan)
    configs = {}
    for arm in ("P", "F", "L"):
        config = copy.deepcopy(base)
        if arm != "P":
            config["training"]["qat"] = {
                "enabled": True,
                "policy": "w4a32_group64_expert_only",
                "version": 1,
                "group_size": 64,
                "selection": "routed_experts",
                "total_updates": total_steps,
                "switch_update": 0 if arm == "F" else late_switch(total_steps),
            }
        path = out / f"config-{arm}.json"
        write(path, config)
        configs[arm] = {"path": str(path),
                        "sha256": t73.canonical_sha(config)}
    identity = {
        "schema": "splot-t0089-preflight-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "configs": configs,
        "plan": {"path": str(plan_path),
                 "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                 "total": total, "steps": total_steps,
                 "unique_blocks": len(seen), "order_sha256": order_sha,
                 "checkpoints": marks},
        "test_blocks_read": False,
    }
    write(out / "identity.json", identity)
    print(json.dumps({"total": total, "steps": total_steps,
                      "marks": marks, "configs": configs}, indent=2))


if __name__ == "__main__":
    main()
