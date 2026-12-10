#!/usr/bin/env python3
"""T0094 independent retained-set FP64 oracle.

Reads stored page codes/scales directly and recomputes attention in float64
with its own softmax, causal mask, document mask and GQA expansion.  It never
calls ``retained_gqa_attention``.  The retained set and the full reference are
compared separately.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from t0094_policy import UACRConfig  # noqa: E402
from t0094_traces import HEAD_DIM, KV_HEADS, Q_HEADS, make_trace, run_arm, run_reference  # noqa: E402


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _unpack4(codes):
    low = (codes & 0xF).to(torch.int16)
    high = ((codes >> 4) & 0xF).to(torch.int16)
    out = torch.empty((*codes.shape[:-1], codes.shape[-1] * 2),
                      dtype=torch.int16, device=codes.device)
    out[..., 0::2] = low
    out[..., 1::2] = high
    return torch.where(out >= 8, out - 16, out)


def _decode(page, cache, side):
    if side == "k":
        codes, scales, dtype = page.k_codes, page.k_scale, page.k_dtype
    else:
        codes, scales, dtype = page.v_codes, page.v_scale, page.v_dtype
    if dtype == "bf16":
        return codes.float().double()
    if dtype == "fp32":
        return codes.double()
    if dtype == "int8":
        values = codes.double()
    elif dtype == "int4":
        values = _unpack4(codes.view(torch.uint8)).double()
    elif dtype == "fp8":
        values = cache.codebook.table[codes.long()].double()
    else:
        raise ValueError(f"unsupported oracle dtype {dtype}")
    expanded = scales.double().repeat_interleave(cache.group_size, dim=-1)
    return values * expanded


def _oracle(cache, query, position, document):
    """Independent FP64 attention over every stored token before ``position``."""
    group = Q_HEADS // KV_HEADS
    q = query.float().double()
    k_parts, v_parts = [], []
    for page in cache.pages:
        if page.evicted:
            continue
        index = (page.live & (page.positions < position)
                 & (page.documents == document)).nonzero().flatten()
        if index.numel() == 0:
            continue
        k_parts.append(_decode(page, cache, "k").index_select(0, index))
        v_parts.append(_decode(page, cache, "v").index_select(0, index))
    if not k_parts:
        return torch.zeros(Q_HEADS, HEAD_DIM, dtype=torch.float64), 0
    k = torch.cat(k_parts, dim=0)
    v = torch.cat(v_parts, dim=0)
    output = torch.zeros(Q_HEADS, HEAD_DIM, dtype=torch.float64)
    for head in range(Q_HEADS):
        kv = head // group
        scores = k[:, kv, :] @ q[head] / math.sqrt(HEAD_DIM)
        scores = scores - scores.max()
        weights = torch.exp(scores)
        weights = weights / weights.sum().clamp_min(1e-300)
        output[head] = weights @ v[:, kv, :]
    return output, int(k.shape[0])


def _compare(reference, candidate, case, lane, position, kind, fraction,
             seed, keys):
    reference = reference.float().double()
    candidate = candidate.float().double()
    diff = (candidate - reference).norm().item()
    return {
        "case": case, "lane": lane, "position": position, "kind": kind,
        "fraction": fraction, "seed": seed, "keys_used": keys,
        "nrmse": diff / max(reference.norm().item(), 1e-12),
        "cosine": float(torch.nn.functional.cosine_similarity(
            candidate.flatten(), reference.flatten(), dim=0, eps=1e-12)),
    }


def run(args):
    torch.set_num_threads(2)
    cases = []
    for family in ("delayed_rare_key", "cross_topic_composition"):
        for seed in (42, 46):
            for fraction in (0.5, 0.25):
                trace = make_trace(family, 1024, seed)
                reference = run_reference(trace)
                records = []

                def hook(lane_index, position, cache, runtime):
                    oracle, keys = _oracle(
                        cache, trace["queries"][position], position,
                        int(trace["documents"][position]))
                    records.append(_compare(
                        runtime, oracle, family, lane_index, position,
                        "retained_set", fraction, seed, keys))

                run_arm(trace, "uacr_token", fraction,
                        config=UACRConfig(a_value=0.0, b_uncertainty=0.0,
                                          c_recent=0.5, d_recurrence=0.0,
                                          e_salience=1.0),
                        seed=seed, probe_hook=hook)
                for position in trace["probes"]:
                    for lane_index in range(len(trace["lanes"])):
                        cache = reference["caches"][lane_index]
                        oracle, keys = _oracle(
                            cache, trace["queries"][position], position,
                            int(trace["documents"][position]))
                        records.append(_compare(
                            reference["probes"][lane_index][position]["y"],
                            oracle, family, lane_index, position,
                            "full_cache", fraction, seed, keys))
                cases.extend(records)
    retained = [case for case in cases if case["kind"] == "retained_set"]
    full = [case for case in cases if case["kind"] == "full_cache"]
    worst = max(case["nrmse"] for case in cases)
    payload = {
        "schema": "splot-T0094-retained-oracle-v1",
        "cases": cases,
        "retained_worst_nrmse": max(case["nrmse"] for case in retained),
        "retained_min_cosine": min(case["cosine"] for case in retained),
        "full_worst_nrmse": max(case["nrmse"] for case in full),
        "full_min_cosine": min(case["cosine"] for case in full),
        "all_passed": worst <= args.tolerance,
        "tolerance": args.tolerance,
        "note": ("FP64 oracle reconstructs stored codes/scales, uses its own "
                 "causal/document masks and stable softmax; runtime is FP32"),
    }
    _write(Path(args.out), payload)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parsed = parser.parse_args()
    raise SystemExit(run(parsed))
