"""Freeze the T0089 held dev blocks and bilingual prompts before outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0052_pretraining as t52
from splot.dense import segments


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    cells = defaultdict(list)
    metadata = {}
    for block in dataset.iter_blocks("validation"):
        block_id = block["block_id"]
        key = (block["domain"], block["language"])
        cells[key].append(block_id)
        metadata[block_id] = {
            "block_id": block_id,
            "domain": block["domain"],
            "language": block["language"],
            "source_id": block["source_id"],
            "group_id": block["group_id"],
        }
    selected = []
    keys = sorted(cells)
    while len(selected) < args.blocks and any(cells[key] for key in keys):
        for key in keys:
            if cells[key] and len(selected) < args.blocks:
                selected.append(cells[key].pop(0))
    selected = sorted(selected)
    if len(selected) != args.blocks:
        raise RuntimeError("insufficient validation blocks for dev panel")

    prompts = []
    counts = {"pl": 0, "en": 0}
    for block_id in selected:
        block = dataset.read_block(block_id)
        language = block["language"]
        if language not in counts or counts[language] >= 4:
            continue
        inputs, _ = t52.collate([block], "cpu")
        plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
        runs = sorted(((len(indices), indices) for indices, _ in plans[0]),
                      reverse=True)
        if not runs or runs[0][0] < 512:
            continue
        tokens = [block["input_ids"][index] for index in runs[0][1]][:512]
        prompts.append({
            "block_id": block_id,
            "group_id": block["group_id"],
            "language": language,
            "token_sha256": hashlib.sha256(
                json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
            "origin": "T0089 held dev",
        })
        counts[language] += 1
        if counts == {"pl": 4, "en": 4}:
            break
    if counts != {"pl": 4, "en": 4}:
        raise RuntimeError(f"prompt selection incomplete: {counts}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write(args.out_dir / "eval-blocks.json", {
        "schema": "splot-t0089-eval-blocks-v1",
        "manifest_sha256": args.manifest_sha256,
        "selected_blocks": len(selected),
        "block_ids": selected,
        "blocks": [metadata[block_id] for block_id in selected],
        "test_blocks_read": False,
    })
    write(args.out_dir / "prompts.json", {
        "schema": "splot-t0089-dev-prompts-v1",
        "frozen_utc": "2026-12-02T21:55:00Z",
        "selection": "4 PL + 4 EN held validation blocks from the T0089 QAT pilot corpus",
        "contexts": [128, 512],
        "old_prompts": prompts,
        "new_prompts": [],
        "old_groups": sorted({row["group_id"] for row in prompts}),
        "new_groups": [],
        "test_blocks_read": False,
    })
    print(json.dumps({"blocks": len(selected), "prompts": counts}, indent=2))


if __name__ == "__main__":
    main()
