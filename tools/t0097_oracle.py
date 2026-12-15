#!/usr/bin/env python3
"""T0097 independent objective/label/logit reference probes.

The scalar label and window oracle lives in ``t0097_curriculum``.  This module
adds two independent checks around the actual model:

* a manual log-softmax NTP/A2 loss computed from the model's logits, compared
  with ``training_objective``;
* a second model instance loaded from the same state dict, whose logits must
  match the training instance on the same masks.

Neither check re-implements GDN/GQA.  They verify that the executable label,
mask and objective path is not silently shifted, averaged over the wrong
positions, or dependent on mutable model aliasing.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0092_common as t92  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0097_curriculum as cur  # noqa: E402
import t0097_train as tr  # noqa: E402
from splot.mtp import training_objective  # noqa: E402

SCHEMA = "splot-T0097-oracle-v1"


def _manual_ntp(logits, labels):
    valid = labels.ne(cur.IGNORE)
    count = int(valid.sum())
    if count == 0:
        return 0.0, 0
    nll = -torch.log_softmax(logits.float(), dim=-1).gather(
        -1, labels.clamp_min(0)[..., None]).squeeze(-1)
    return float(nll[valid].sum()), count


def _manual_ntp_sum(logits, labels):
    nll = -torch.log_softmax(logits.float(), dim=-1).gather(
        -1, labels.clamp_min(0)[..., None]).squeeze(-1)
    return float(nll[labels.ne(cur.IGNORE)].sum())


def check(model, tensors, config):
    inputs = tensors["inputs"]
    labels = tensors["labels"]
    model.eval()
    with torch.no_grad():
        output = model(*inputs, loops=2, readouts=(1, 2),
                       offset2_depths=(1, 2))
        reference = training_objective(
            model, inputs, labels, mode="A2", loops=2,
            depth_weight=config["training"]["depth_weight"],
            offset_weight=config["training"]["offset_weight"],
            balance_weight=config["training"]["balance_weight"])
        final_nll, final_count = _manual_ntp(output.logits[2], labels[1])
        early_nll, early_count = _manual_ntp(output.logits[1], labels[1])
        offset_nll, offset_count = _manual_ntp(output.offset2[1], labels[2])
        offset2_nll, offset2_count = _manual_ntp(output.offset2[2], labels[2])
        expected = {
            "final_ntp": final_nll / max(final_count, 1),
            "early_ntp": early_nll / max(early_count, 1),
            "offset2": (offset_nll + offset2_nll)
            / max(2 * offset_count, 1),
            "ntp_count": final_count,
            "offset2_count": offset_count,
        }
        # A second model instance loaded from the same state dict must produce
        # identical logits for the same masks.
        other, _family, _dense = t92.build_model(config, "cpu")
        other.load_state_dict(model.state_dict(), strict=True)
        other.eval()
        other_output = other(*inputs, loops=2, readouts=(2,))
        logit_delta = float(
            (other_output.logits[2] - output.logits[2]).abs().max())
    checks = {
        "final_ntp": abs(expected["final_ntp"]
                         - float(reference.final_ntp)) <= 1e-5,
        "early_ntp": abs(expected["early_ntp"]
                         - float(reference.early_ntp)) <= 1e-5,
        "offset2": abs(expected["offset2"]
                       - float(reference.offset2)) <= 1e-5,
        "ntp_count": expected["ntp_count"] == reference.ntp_count,
        "offset2_count": expected["offset2_count"] == reference.offset2_count,
        "reference_logits": logit_delta == 0.0,
        "finite": bool(torch.isfinite(output.logits[2]).all()),
    }
    return {
        "schema": SCHEMA,
        "manual": expected,
        "objective": {
            "final_ntp": float(reference.final_ntp),
            "early_ntp": float(reference.early_ntp),
            "offset2": float(reference.offset2),
            "ntp_count": int(reference.ntp_count),
            "offset2_count": int(reference.offset2_count),
        },
        "reference_logit_max_abs": logit_delta,
        "checks": checks, "passed": all(checks.values()),
    }


def reset_check(model, length=512):
    """Two source documents in one row must reset GDN/GQA state/positions."""
    plan = tr.training_plan((length,), updates=2, seed=97)
    windows = plan.windows(0)
    first = next(doc for doc in plan.documents
                 if doc.doc_id == windows[0].source_doc_id)
    second = next(doc for doc in plan.documents
                  if doc.doc_id == windows[1].source_doc_id)
    a = list(first.tokens[:32])
    b = list(second.tokens[:32])
    single_ids = [cur.BOS] + a + [cur.EOS]
    single_docs = [0] * len(single_ids)
    single_pos = list(range(len(single_ids)))
    combined_ids = ([cur.BOS] + a + [cur.EOS] +
                    [cur.BOS] + b + [cur.EOS])
    combined_docs = [0] * (len(a) + 2) + [1] * (len(b) + 2)
    combined_pos = list(range(len(a) + 2)) + list(range(len(b) + 2))
    with torch.no_grad():
        single = model(torch.tensor([single_ids]), torch.tensor([single_docs]),
                       torch.tensor([single_pos]),
                       torch.ones((1, len(single_ids)), dtype=torch.bool),
                       loops=2)
        combined = model(torch.tensor([combined_ids]),
                         torch.tensor([combined_docs]),
                         torch.tensor([combined_pos]),
                         torch.ones((1, len(combined_ids)), dtype=torch.bool),
                         loops=2)
    prefix = combined.logits[2][0, :len(single_ids)]
    delta = float((prefix - single.logits[2][0]).abs().max())
    return {"max_abs_delta": delta, "tolerance": 1e-6,
            "passed": delta <= 1e-6,
            "single_length": len(single_ids),
            "combined_length": len(combined_ids),
            "documents": [first.doc_id, second.doc_id]}


def probe(length=512, seed=97):
    started = time.perf_counter()
    plan = tr.training_plan((length,), updates=1, seed=seed)
    config = tr._config(seed=seed, sequence_length=length)
    model, family, optimizer, policy, objective = tr._build(config)
    model.train()
    batch = next(plan.iter_batches(batch_size=1))
    # Use the same first window that a training step uses.
    tensors = plan.tensors([plan.windows(0)[0]], pad_to=length)
    result = check(model, tensors, config)
    reset = reset_check(model, length)
    result["reset"] = reset
    result["checks"]["document_reset"] = reset["passed"]
    result["passed"] = result["passed"] and reset["passed"]
    result["elapsed_seconds"] = time.perf_counter() - started
    result["max_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update({"length": length, "seed": seed, "family": family,
                   "parameter_count": int(sum(p.numel()
                                              for p in model.parameters())),
                   "window": {"doc_id": plan.windows(0)[0].source_doc_id,
                              "content_tokens": plan.windows(0)[0].content_tokens,
                              "ntp_labels": plan.windows(0)[0].ntp_labels,
                              "a2_labels": plan.windows(0)[0].a2_labels}})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=97)
    args = parser.parse_args(argv)
    result = probe(args.length, args.seed)
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n")
    print(result["passed"], result["checks"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
