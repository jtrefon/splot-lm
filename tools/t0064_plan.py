"""Build the deterministic T0064 512-update SPLOT-only training plan.

The plan uses unique train blocks from the verified T0060 cohort, excludes the
fixed T0060 panel, and is shared byte-for-byte by both matched arms.  No test
block is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import corpus_bridge_v4 as bridge


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(value):
    return hashlib.sha256(t52.canonical(value)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.updates < 512 or args.updates > 768:
        raise ValueError("T0064 preregisters 512..768 matched updates")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = load(args.config)
    panel = load(args.panel)
    panel_ids = set(panel["block_ids"])
    train = [block for block in dataset.iter_blocks("train")]
    if len(train) < args.updates * args.batch_size + len(panel_ids):
        raise RuntimeError("insufficient unique train blocks")
    eligible = [block for block in train if block["block_id"] not in panel_ids]
    ids = [block["block_id"] for block in eligible]
    random.Random(64_000 + args.seed).shuffle(ids)
    selected = ids[:args.updates * args.batch_size]
    if len(set(selected)) != len(selected):
        raise RuntimeError("plan contains repeated blocks")
    by_id = {block["block_id"]: block for block in eligible}
    batches = [selected[start:start + args.batch_size]
               for start in range(0, len(selected), args.batch_size)]
    flat = [block_id for batch in batches for block_id in batch]
    content = sum(by_id[block_id]["content_tokens"] for block_id in flat)
    labels = sum(by_id[block_id]["ntp_labels"] for block_id in flat)
    valid = sum(by_id[block_id]["valid_tokens"] for block_id in flat)
    token_bytes = sum(sum(by_id[block_id]["token_byte_lengths"])
                      for block_id in flat)
    macs = 0
    for batch in batches:
        blocks = [by_id[block_id] for block_id in batch]
        macs += t50.ideal_macs(config, blocks)["ideal_macs"]
    if content < 1_000_000:
        raise RuntimeError("plan does not reach one million content targets")
    domains = Counter(by_id[block_id]["domain"] for block_id in flat)
    languages = Counter(by_id[block_id]["language"] for block_id in flat)
    value = {
        "schema": "splot-t0064-plan-v1",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "updates": args.updates,
        "unique_blocks": len(flat),
        "content_targets": content,
        "ntp_labels": labels,
        "valid_tokens": valid,
        "token_bytes": token_bytes,
        "ideal_macs": macs,
        "domains": dict(sorted(domains.items())),
        "languages": dict(sorted(languages.items())),
        "panel_blocks": len(panel_ids),
        "panel_sha256": sha(panel),
        "manifest_sha256": dataset.manifest_sha256,
        "config_sha256": sha(config),
        "order_sha256": sha(batches),
        "block_ids": batches,
        "test_blocks_read": False,
    }
    write(args.out, value)
    print(json.dumps({key: value[key] for key in (
        "updates", "batch_size", "unique_blocks", "content_targets",
        "ntp_labels", "valid_tokens", "token_bytes", "ideal_macs",
        "order_sha256", "domains", "languages")}, indent=2))


if __name__ == "__main__":
    main()
