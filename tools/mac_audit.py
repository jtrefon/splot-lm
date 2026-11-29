"""Independent per-segment MAC reconciliation for a paired T0046 run.

Counts analytical forward contraction MACs for every contiguous valid document
segment (<=512 tokens) in the actual batch order recorded by the checkpoints.
Does not use the full-corpus document length and does not run a model.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from accounting import DenseShape, Shape, account, dense_account
from pilot_stream_training import StreamTrainingAdapter

SPLOT = Shape(d=384, vocab=16384, q_heads=6, kv_heads=2, head=64,
              gdn_heads=6, dense=1024, expert=512)
DENSE = DenseShape(vocab=16384, width=512, layers=6, q_heads=8, kv_heads=2,
                   head=64, dense=2176)


def segments(block):
    """Yield (length) for each contiguous valid run of one document id."""
    documents = block["document_ids"]
    valid = block["valid"]
    current, length = None, 0
    for index, document in enumerate(documents):
        if not valid[index] or document < 0:
            if length:
                yield length
            current, length = None, 0
            continue
        if document == current:
            length += 1
        else:
            if length:
                yield length
            current, length = document, 1
    if length:
        yield length


def dense_hand_oracle(width, layers, q_heads, kv_heads, head, dense, vocab, context):
    """Explicit dense causal-prefill contraction count for a tiny hand check."""
    q = q_heads * head
    kv = kv_heads * head
    per_token = layers * (width * (2 * q + 2 * kv) + 3 * width * dense) + width * vocab
    attention = layers * q * context * (context + 1)
    return context * per_token + attention


def splot_attention_identity(shape, context, loops=2, readouts=1):
    """prefill - context*decode must equal -k*q*context*(context-1)."""
    result = account(shape, loops=loops, context=context, readouts=readouts, offsets=0)
    k = 2 + 2 * readouts + loops
    q = shape.q_heads * shape.head
    return (result["prefill_all_logits_macs"] - context * result["decode_macs"],
            -k * q * context * (context - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer-artifact", required=True, type=Path)
    parser.add_argument("--splot-checkpoint", required=True, type=Path)
    parser.add_argument("--dense-checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    splot = torch.load(args.splot_checkpoint, map_location="cpu", weights_only=True)
    dense = torch.load(args.dense_checkpoint, map_location="cpu", weights_only=True)
    splot_indices = [tuple(row["batch_indices"]) for row in splot["history"]]
    dense_indices = [tuple(row["batch_indices"]) for row in dense["history"]]
    if splot_indices != dense_indices:
        raise SystemExit("paired batch indices differ between arms")
    adapter = StreamTrainingAdapter.open(
        args.dataset_root, args.manifest_sha256,
        tokenizer_artifact=args.tokenizer_artifact, expected_vocab=16384)
    steps = len(splot_indices)
    splot_total = 0
    dense_total = 0
    lengths = Counter()
    blocks = 0
    seen = set()
    for step, batch in enumerate(splot_indices):
        if len(batch) != 1:
            raise SystemExit("audit expects one block per step")
        index = batch[0]
        if index in seen:
            raise SystemExit("a block repeats within the audited budget")
        seen.add(index)
        epoch, position = divmod(step, adapter.block_count("train"))
        batch_items = next(iter(adapter.iter_steps(
            "train", 1, start_step=position, seed=42 + epoch)))
        block = batch_items[0][1]
        blocks += 1
        for length in segments(block):
            lengths[length] += 1
            splot_total += account(SPLOT, loops=2, context=length,
                                   readouts=1, offsets=0)["prefill_all_logits_macs"]
            dense_total += dense_account(DENSE, context=length)["prefill_all_logits_macs"]
    labels = sum(row["ntp_labels"] for row in splot["history"])
    valid = sum(row["valid_tokens"] for row in splot["history"])
    hand_dense = dense_hand_oracle(4, 1, 1, 1, 2, 8, 16, 3)
    hand_account = dense_account(DenseShape(vocab=16, width=4, layers=1, q_heads=1,
                                            kv_heads=1, head=2, dense=8), context=3)
    tiny_difference, tiny_expected = splot_attention_identity(SPLOT, 2)
    result = {
        "schema": "splot-T0048-mac-audit-v1",
        "steps": steps, "blocks": blocks, "unique_blocks": len(seen),
        "labels": labels, "valid_tokens": valid,
        "segment_count": sum(lengths.values()),
        "segment_length_min": min(lengths), "segment_length_max": max(lengths),
        "segment_length_mean": (sum(length * count for length, count in lengths.items())
                                / sum(lengths.values())),
        "segment_length_histogram": dict(sorted(lengths.items())),
        "splot_forward_macs": splot_total,
        "dense_forward_macs": dense_total,
        "ratio_dense_over_splot": dense_total / splot_total,
        "prior_published": {"splot": 39638445049835520, "dense": 40478612624441340,
                            "ratio": 1.021196},
        "tiny_hand_oracle": {
            "dense_hand": hand_dense,
            "dense_account": hand_account["prefill_all_logits_macs"],
            "match": hand_dense == hand_account["prefill_all_logits_macs"],
            "splot_prefill_minus_linear": tiny_difference,
            "splot_expected": tiny_expected,
            "splot_match": tiny_difference == tiny_expected,
        },
        "units": ("analytical forward contraction MACs only; embedding lookups, norms, "
                  "gates and scalar ops excluded; one MAC = one multiply-add"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "steps", "blocks", "labels", "valid_tokens", "segment_count",
        "segment_length_min", "segment_length_max", "segment_length_mean",
        "splot_forward_macs", "dense_forward_macs", "ratio_dense_over_splot",
        "tiny_hand_oracle")}, indent=2))


if __name__ == "__main__":
    main()
