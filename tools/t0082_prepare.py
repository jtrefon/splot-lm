"""T0082 24M plan, configs and initial identity preflight."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0073_common as t73
import corpus_bridge_v4 as bridge


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("preflight output must be empty")
    dataset = bridge.V4Dataset.open(args.stream, args.manifest_sha256)
    panel = load(args.panel)
    if panel["manifest_sha256"] != dataset.manifest_sha256:
        raise RuntimeError("panel manifest mismatch")
    if len(panel["block_ids"]) != 160:
        raise RuntimeError("panel must contain 160 blocks")
    if not set(panel["block_ids"]) <= {
            block["block_id"] for block in dataset.iter_blocks("validation")}:
        raise RuntimeError("panel contains non-validation block")
    configs = {}
    for arm in ("I0", "I1"):
        config = t73.derive_config(args.base_config, 42, arm)
        path = out / f"config-{arm}.json"
        write(path, config)
        configs[arm] = {"path": str(path), "sha256": t73.canonical_sha(config)}
    schedule = dataset.schedule("train", 8, 42)
    plan, total, seen, batch = [], 0, set(), []
    thresholds = (6_000_000, 12_000_000, 24_000_000)
    checkpoints = {}
    for entry in schedule.epoch_order(0):
        batch.append(entry)
        if len(batch) < 8:
            continue
        ids = [item["block_id"] for item in batch]
        blocks = [dataset.read_block(block_id) for block_id in ids]
        content = sum(block["content_tokens"] for block in blocks)
        if total + content > 24_010_000:
            break
        plan.append({"step": len(plan), "block_ids": ids,
                     "content_before": total, "content": content,
                     "content_after": total + content})
        total += content
        for block_id in ids:
            if block_id in seen:
                raise RuntimeError("repeated block in plan")
            seen.add(block_id)
        while thresholds and total >= thresholds[0]:
            checkpoints[str(thresholds[0])] = {
                "step": len(plan), "content_after": total}
            thresholds = thresholds[1:]
        batch = []
    if not 24_000_000 <= total <= 24_010_000:
        raise RuntimeError(f"24M plan outside envelope: {total}")
    if thresholds:
        raise RuntimeError("24M thresholds not reached")
    plan_doc = {"schema": "splot-t0082-plan-v1", "seed": 42,
                "target": 24_000_000, "total": total, "steps": len(plan),
                "unique_blocks": len(seen), "checkpoints": checkpoints,
                "order_sha256": hashlib.sha256(t73.canonical(
                    [row["block_ids"] for row in plan])).hexdigest(),
                "plan": plan}
    plan_path = out / "plan-seed42.json"
    write(plan_path, plan_doc)
    initial = {}
    for arm in ("I0", "I1"):
        config = load(out / f"config-{arm}.json")
        initial[arm] = t73.pair_identity({"I0": config, "I1": config}, 42) \
            if False else None
    pair = t73.pair_identity({arm: load(out / f"config-{arm}.json")
                              for arm in ("I0", "I1")}, 42)
    if not pair["passed"]:
        raise RuntimeError("initial parameter identity failed")
    write(out / "identity.json", {
        "schema": "splot-t0082-preflight-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "stream_manifest_sha256": dataset.manifest_sha256,
        "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "configs": configs,
        "plan": {"path": str(plan_path),
                 "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                 "total": total, "steps": len(plan),
                 "unique_blocks": len(seen),
                 "order_sha256": plan_doc["order_sha256"],
                 "checkpoints": checkpoints},
        "initial_pair": pair,
        "test_blocks_read": False})
    print(json.dumps({"total": total, "steps": len(plan),
                      "checkpoints": checkpoints,
                      "configs": configs, "initial_pair": pair},
                     indent=2))


if __name__ == "__main__":
    main()
