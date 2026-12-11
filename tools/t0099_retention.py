#!/usr/bin/env python3
"""T0099 final-checkpoint retention control using the T0096 guards.

Compares the native full attention reference with the repository's packed
full-cache and a declared budgeted recent-window retention arm on an actual dev
window.  The control is correctness/retention evidence, not a default adoption:
a failed guard is preserved and reported.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0096_learned as t96  # noqa: E402
import t0099_eval as ev  # noqa: E402
import t0099_pack as pack  # noqa: E402
import t0099_tokenizer as tk  # noqa: E402
import t0099_train as tr  # noqa: E402
from splot.long_context import LongContextRunner  # noqa: E402
from splot.retention import RetentionRunner  # noqa: E402

REPORT_SCHEMA = "splot-T0099-retention-v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def logits_and_bpb(logits, input_ids, byte_lookup):
    """Next-token BPB over the window; EOS/ignore excluded."""
    logits = logits.float()
    targets = input_ids[:, 1:]
    nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                          targets.reshape(-1), reduction="sum")
    valid = targets.reshape(-1) > 0
    target_bytes = int((byte_lookup[targets.reshape(-1).clamp(min=0)]
                        * valid).sum())
    return {
        "nll_nats": float(nll.detach()),
        "target_bytes": target_bytes,
        "bpb": (float(nll.detach())
                / (math.log(2.0) * target_bytes)) if target_bytes else None,
    }


def cache_stats(runner):
    retained = 0
    evicted = 0
    pages = 0
    for cache in runner.caches.values():
        for page in cache.pages:
            if getattr(page, "evicted", False):
                continue
            retained += int(getattr(page, "retained", 0)
                            or getattr(page, "positions").numel())
            pages += 1
        evicted += int(cache.stats.get("evicted_tokens", 0))
    return {"retained_tokens": retained, "evicted_tokens": evicted,
            "live_pages": pages,
            "logical_cache_bytes": int(runner.cache_bytes())}


def compare(native, candidate):
    delta = (candidate.float() - native.float()).abs()
    return {
        "max_abs_delta": float(delta.max()),
        "mean_abs_delta": float(delta.mean()),
        "argmax_equal": float((candidate.argmax(-1)
                               == native.argmax(-1)).float().mean()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--budget-tokens", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--doc-index", type=int, default=0)
    args = parser.parse_args(argv)
    started = time.time()
    model, config, identity = ev.load_model(args.checkpoint, args.device)
    artifact, artifact_sha = tk.load_artifact(args.tokenizer)
    tokenizer = tk.ByteBPE(artifact)
    lookup = ev.byte_lookup(tokenizer)
    store = pack.TokenStore(args.tokens)
    dev = [entry for entry in store.index["entries"]
           if entry["split"] == "dev" and entry["tokens"] >= args.length]
    if not dev:
        dev = [entry for entry in store.index["entries"]
               if entry["tokens"] >= args.length]
    entry = sorted(dev, key=lambda item: item["doc_id"])[args.doc_index]
    tokens = store.doc_tokens(entry["doc_id"])[:args.length]
    input_ids = torch.tensor([int(value) for value in tokens],
                             dtype=torch.long, device=args.device)[None, :]
    documents = torch.zeros_like(input_ids)
    positions = torch.arange(input_ids.shape[1],
                              device=args.device)[None, :]
    valid = torch.ones_like(input_ids, dtype=torch.bool)
    with torch.no_grad():
        native = model(input_ids, documents, positions, valid,
                       loops=2).logits[2][0]
    group = max(1, min(64, int(model.config.dense.head_dim)))
    controls = {}
    try:
        packed = LongContextRunner(
            model, dtype="bf16", page_size=128, group_size=group,
            scale_dtype="float32", full_coda=True)
        logits = packed.prefill(
            input_ids, documents, positions, valid,
            chunk_size=input_ids.shape[1], project_all=True)
        controls["packed_full_cache"] = {
            **compare(native, logits[0]),
            "compared_tokens": int(logits.shape[1]),
            "cache_bytes": packed.cache_bytes(),
            **cache_stats(packed),
            "_logits": logits,
        }
    except Exception as exc:  # independent diagnostic must not fake a pass
        controls["packed_full_cache"] = {
            "status": "blocked",
            "reason": f"{type(exc).__name__}: {exc}"[:300],
            "trace": traceback.format_exc()[-800:]}
    try:
        retention = RetentionRunner(
            model, retention_page_size=128, dtype="bf16", page_size=128,
            group_size=group, scale_dtype="float32", full_coda=True)
        logits = retention.prefill(
            input_ids, documents, positions, valid,
            chunk_size=input_ids.shape[1], project_all=True)
        controls["retention_no_eviction"] = {
            **compare(native, logits[0]),
            "compared_tokens": int(logits.shape[1]),
            "cache_bytes": retention.cache_bytes(),
            **cache_stats(retention),
            "_logits": logits,
        }
    except Exception as exc:
        controls["retention_no_eviction"] = {
            "status": "blocked",
            "reason": f"{type(exc).__name__}: {exc}"[:300],
            "trace": traceback.format_exc()[-800:]}

    def hook(runner, end):
        for cache in runner.caches.values():
            pages = [page for page in cache.pages
                     if not getattr(page, "evicted", False)]
            pages.sort(key=lambda page: page.end)
            retained = sum(int(page.retained) for page in pages)
            while retained > args.budget_tokens and len(pages) > 1:
                page = pages.pop(0)
                cache.evict_pages([page.page_id])
                retained -= int(page.retained)

    try:
        budgeted = RetentionRunner(
            model, retention_page_size=128, dtype="bf16", page_size=128,
            group_size=group, scale_dtype="float32", full_coda=True)
        logits = budgeted.prefill(
            input_ids, documents, positions, valid,
            chunk_size=args.chunk_size, project_all=True,
            retention_hook=hook)
        tail = native[-logits.shape[1]:]
        controls["retention_recent_window"] = {
            **compare(tail, logits[0]),
            "compared_tokens": int(logits.shape[1]),
            "cache_bytes": budgeted.cache_bytes(),
            **cache_stats(budgeted),
            "budget_tokens": args.budget_tokens,
            "policy": "evict pages whose end <= current_end - budget",
            "_logits": logits,
            "_tail_input": input_ids[:, -logits.shape[1]:],
        }
    except Exception as exc:
        controls["retention_recent_window"] = {
            "status": "blocked",
            "reason": f"{type(exc).__name__}: {exc}"[:300],
            "trace": traceback.format_exc()[-800:]}

    native_bpb = logits_and_bpb(native[None, :], input_ids, lookup)
    for name, control in controls.items():
        if "status" in control:
            continue
        control["bpb_guard_limit"] = t96.GUARDS["bpb_delta_max"]
        control["native_bpb"] = native_bpb["bpb"]
        candidate_logits = control.pop("_logits", None)
        tail_input = control.pop("_tail_input", None)
        if candidate_logits is not None:
            candidate = logits_and_bpb(
                candidate_logits,
                input_ids if tail_input is None else tail_input, lookup)
            if tail_input is None:
                reference_bpb = native_bpb["bpb"]
            else:
                reference_bpb = logits_and_bpb(
                    native[-candidate_logits.shape[1]:][None, :],
                    tail_input, lookup)["bpb"]
            control["native_bpb"] = reference_bpb
            control["candidate_bpb"] = candidate["bpb"]
            control["bpb_delta"] = (candidate["bpb"] - reference_bpb
                                    if candidate["bpb"] is not None
                                    and reference_bpb is not None else None)
            control["guard_pass"] = (control["bpb_delta"] is not None
                                     and control["bpb_delta"]
                                     <= t96.GUARDS["bpb_delta_max"])
    payload = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "checkpoint": identity,
        "tokenizer_artifact_sha256": artifact_sha,
        "document": entry["doc_id"],
        "length": int(input_ids.shape[1]),
        "native_next_token_bpb": native_bpb["bpb"],
        "native_target_bytes": native_bpb["target_bytes"],
        "controls": controls,
        "guards": {
            "bpb_delta_max": t96.GUARDS["bpb_delta_max"],
            "retrieval_loss_max": t96.GUARDS["retrieval_loss_max"],
            "causal_leaks": t96.GUARDS["causal_leaks"],
        },
        "retrieval": {"status": "not_run",
                      "reason": "the authored probe panel is reported by the "
                                "T0099 evaluator; this control isolates cache "
                                "retention on one actual window."},
        "elapsed_seconds": time.time() - started,
        "max_rss_bytes": ev.rss_bytes(),
        "device_memory": tr.device_memory(args.device),
        "limitations": [
            "One actual dev window; no population inference.",
            "The budgeted arm is a declared recent-window baseline, not the "
            "full T0096 utility-adaptive policy.",
            "No default adoption; a failed guard is preserved.",
        ],
    }
    write_json(args.out, payload)
    print(json.dumps({
        "status": payload["status"],
        "controls": {name: {key: value.get(key) for key in
                            ("max_abs_delta", "argmax_equal", "cache_bytes",
                             "status")}
                     for name, value in controls.items()},
        "elapsed_seconds": payload["elapsed_seconds"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
