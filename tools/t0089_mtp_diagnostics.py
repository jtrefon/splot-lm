"""Token-weighted MTP offset-2 NLL/accuracy on frozen T0089 continuations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0066_mtp_common as mtp

PAD, BOS, EOS = 0, 1, 2
IGNORE = -100


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_case(tokens, context, continuation):
    seq = list(tokens[:context + continuation])
    if len(seq) < context + continuation:
        raise RuntimeError("prompt too short for requested continuation")
    input_ids = [BOS] + seq + [EOS]
    length = len(input_ids)
    document_ids = [0] * length
    position_ids = list(range(length))
    valid = [True] * length
    labels1 = [IGNORE] * length
    labels2 = [IGNORE] * length
    for index in range(length):
        if index + 1 < length:
            labels1[index] = input_ids[index + 1]
        if index + 2 < length:
            labels2[index] = input_ids[index + 2]
    pad = 512 - length
    input_ids += [PAD] * pad
    document_ids += [-1] * pad
    position_ids += [0] * pad
    valid += [False] * pad
    labels1 += [IGNORE] * pad
    labels2 += [IGNORE] * pad
    mask1 = [index >= context and index < context + continuation
             for index in range(512)]
    mask2 = [index + 1 >= context and index + 1 < context + continuation
             for index in range(512)]
    return {
        "input_ids": input_ids,
        "document_ids": document_ids,
        "position_ids": position_ids,
        "valid": valid,
        "labels": {1: labels1, 2: labels2},
        "mask1": mask1,
        "mask2": mask2,
    }


def score(logits, labels, mask):
    labels = torch.tensor(labels, dtype=torch.long, device=logits.device)
    mask = torch.tensor(mask, dtype=torch.bool, device=logits.device)
    nll = F.cross_entropy(logits.float(), labels, reduction="none",
                          ignore_index=IGNORE)
    selected = mask & labels.ne(IGNORE)
    count = int(selected.sum())
    if count == 0:
        return {"count": 0, "nll_sum": 0.0, "mean_nll": None, "accuracy": None}
    total = float(nll[selected].sum())
    correct = int((logits.argmax(-1)[selected] == labels[selected]).sum())
    return {"count": count, "nll_sum": total, "mean_nll": total / count,
            "accuracy": correct / count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if sha_file(args.checkpoint) != args.expected_checkpoint_sha256:
        raise RuntimeError("checkpoint hash mismatch")
    config = load(args.config)
    prompts = load(args.prompts)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["identity"].get("config_sha256") != mtp.sha(config):
        raise RuntimeError("checkpoint config mismatch")
    t50.configure_cuda()
    model, family, _ = t50.build_model(config, args.device)
    if family != "splot":
        raise RuntimeError("SPLOT required")
    model.load_state_dict(state["model"])
    model.eval()

    cases = []
    for row in prompts["old_prompts"]:
        for context, continuation in ((128, 32), (384, 64)):
            cases.append((row, context, continuation,
                          build_case(row["tokens"], context, continuation)))
    results = []
    with torch.inference_mode():
        for row, context, continuation, case in cases:
            inputs = (
                torch.tensor([case["input_ids"]], dtype=torch.long, device=args.device),
                torch.tensor([case["document_ids"]], dtype=torch.long, device=args.device),
                torch.tensor([case["position_ids"]], dtype=torch.long, device=args.device),
                torch.tensor([case["valid"]], dtype=torch.bool, device=args.device),
            )
            out = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
            final = out.logits[2][0].detach().cpu()
            offset1 = out.offset2[1][0].detach().cpu()
            offset2 = out.offset2[2][0].detach().cpu()
            results.append({
                "group_id": row["group_id"],
                "language": row["language"],
                "category": row.get("category"),
                "context": context,
                "continuation": continuation,
                "final_ntp": score(final, case["labels"][1], case["mask1"]),
                "offset2_depth1": score(offset1, case["labels"][2], case["mask2"]),
                "offset2_depth2": score(offset2, case["labels"][2], case["mask2"]),
            })

    def aggregate(rows, key):
        values = [row[key] for row in rows]
        count = sum(value["count"] for value in values)
        nll = sum(value["nll_sum"] for value in values)
        correct = sum((value["accuracy"] or 0.0) * value["count"]
                      for value in values)
        return {"count": count, "nll_sum": nll,
                "mean_nll": nll / count if count else None,
                "accuracy": correct / count if count else None}

    summary = {
        "schema": "splot-t0089-mtp-diagnostics-v1",
        "checkpoint_sha256": args.expected_checkpoint_sha256,
        "prompts_sha256": sha_file(args.prompts),
        "prompt_count": len(prompts["old_prompts"]),
        "cases": results,
        "aggregate": {
            "final_ntp": aggregate(results, "final_ntp"),
            "offset2_depth1": aggregate(results, "offset2_depth1"),
            "offset2_depth2": aggregate(results, "offset2_depth2"),
        },
        "by_language": {
            language: {
                "final_ntp": aggregate([row for row in results
                                        if row["language"] == language], "final_ntp"),
                "offset2_depth1": aggregate([row for row in results
                                             if row["language"] == language], "offset2_depth1"),
                "offset2_depth2": aggregate([row for row in results
                                             if row["language"] == language], "offset2_depth2"),
            } for language in ("pl", "en")
        },
        "no_clean_natural_val_claim": True,
        "test_blocks_read": False,
    }
    write(args.out, summary)
    print(json.dumps({"checkpoint": args.expected_checkpoint_sha256[:12],
                      "aggregate": summary["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
