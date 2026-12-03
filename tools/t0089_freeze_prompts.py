"""Freeze eight independent T0089 prompt families before checkpoint timing."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0052_pretraining as t52
from splot.dense import segments

PAD, BOS, EOS = 0, 1, 2


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def content_tokens(dataset, block_id, limit=512):
    block = dataset.read_block(block_id)
    inputs, _ = t52.collate([block], "cpu")
    plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
    runs = sorted(((len(indices), indices) for indices, _ in plans[0]),
                  reverse=True)
    tokens = []
    for _, indices in runs:
        tokens.extend(block["input_ids"][index] for index in indices)
        if len(tokens) >= limit:
            break
    return tokens[:limit], block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)

    by_source = {}
    for block in dataset.iter_blocks("validation"):
        key = (block["source_id"], block["language"], block["domain"])
        by_source.setdefault(key, []).append(block["block_id"])
    picks = [
        ("pl-prose", ("wolne-lektury", "pl", "literature")),
        ("en-prose", ("arxiv-cc", "en", "physical_science")),
        ("pl-factual", ("ppc", "pl", "social_science")),
        ("en-factual", ("usgs", "en", "geography")),
        ("pl-code", ("tldr", "pl", "systems")),
        ("en-code", ("tldr", "en", "systems")),
    ]
    rows = []
    for label, key in picks:
        candidates = by_source.get(key) or []
        if not candidates:
            raise RuntimeError(f"missing prompt source: {key}")
        chosen = None
        best = None
        for block_id in sorted(candidates):
            tokens, block = content_tokens(dataset, block_id)
            if best is None or len(tokens) > len(best[1]):
                best = (block_id, tokens, block)
            if len(tokens) >= 512:
                chosen = (block_id, tokens, block)
                break
        if chosen is None:
            block_id, tokens, block = best
            if not tokens:
                raise RuntimeError(f"empty prompt in {key}")
            tokens = (tokens * ((512 + len(tokens) - 1) // len(tokens)))[:512]
            chosen = (block_id, tokens, block)
        block_id, tokens, block = chosen
        rows.append({
            "block_id": block_id,
            "group_id": block["group_id"],
            "language": block["language"],
            "category": label,
            "origin": "T0089 held dev",
            "tokens": tokens,
            "token_sha256": hashlib.sha256(
                json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        })
    # Repetition families are synthetic but use real held token IDs.
    for language, source_row in (("pl", rows[0]), ("en", rows[1])):
        base = source_row["tokens"][:64]
        tokens = (base * 8)[:512]
        rows.append({
            "block_id": f"synthetic-repetition-{language}",
            "group_id": f"synthetic:repetition-{language}",
            "language": language,
            "category": f"{language}-repetition",
            "origin": "T0089 synthetic held repetition",
            "tokens": tokens,
            "token_sha256": hashlib.sha256(
                json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        })
    if len({row["group_id"] for row in rows}) != 8:
        raise RuntimeError("prompt families are not independent")
    if sum(row["language"] == "pl" for row in rows) != 4:
        raise RuntimeError("prompt set is not 4 PL / 4 EN")
    write(args.out, {
        "schema": "splot-t0089-dev-prompts-v2",
        "frozen_utc": "2026-12-02T22:05:00Z",
        "selection": "8 independent families: PL/EN prose, factual, code/structured, repetition",
        "contexts": [128, 512],
        "old_prompts": rows,
        "new_prompts": [],
        "old_groups": sorted({row["group_id"] for row in rows}),
        "new_groups": [],
        "test_blocks_read": False,
    })
    print(json.dumps({"prompts": len(rows),
                      "groups": sorted({row["group_id"] for row in rows})},
                     indent=2))


if __name__ == "__main__":
    main()
