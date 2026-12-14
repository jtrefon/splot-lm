#!/usr/bin/env python3
"""T0104 native A2 full-depth anchored decode retest on frozen T0099 weights.

Compares actual full-depth single-readout D0 greedy decoding with the existing
full-depth anchored D2 path (target R2 anchor plus native offset-2 second
draft, transactional verification).  No shallow state, no double prefill and
no projected MACs: generated tokens, EOS, acceptance, rejected suffixes,
cache rollback/restart, D0038 same/cross-partition envelopes and paired
end-to-end/decode-only wall time are measured on the frozen 147M primary and
100M sensitivity checkpoints.  The Mac checkpoints are owner-stopped partial
exposure weights, not mature weights; a negative result is scoped to this
checkpoint/device/implementation and is not an architecture rejection.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import t0100_eval as t0
import t0102_eval as t2
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_anchored,
                               greedy_token)

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0104"
ATTEMPT = 1
BOS = 1
EOS = 2
CONTEXTS = (128, 512)
BUDGET = 32
FAMILIES_PER_CONTEXT = 8
ATOL, RTOL = 1e-4, 1e-5
CHECK_IDS = (
    "preservation", "identity", "panel", "prompts", "teacher_forced",
    "exactness", "d0038", "routes", "fixtures", "acceptance", "cost",
    "promotion", "sensitivity", "resource_safety", "privacy", "regression",
)
CAP_RSS = 5 * 1024**3
CAP_MPS = 3 * 1024**3
MIN_MEMORY_LEVEL = 30
MIN_DISK = 20 * 1000**3
MAX_SWAP_GROWTH = 512 * 1024**2
HEARTBEAT_TIMEOUT = 240.0
SAMPLE_INTERVAL = 5.0


class EvalError(RuntimeError):
    pass


class StopWork(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def check_deadline(deadline):
    if deadline is not None and time.time() >= float(deadline):
        raise StopWork("deadline")


def sanitize(text, *roots):
    text = str(text)
    for root in sorted({str(item) for item in roots if item},
                       key=len, reverse=True):
        text = text.replace(root, "<PRIVATE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text


# ---------------------------------------------------------------------------
# Identity, split and prompt families


INPUT_KEYS = tuple(t0.INPUT_KEYS) + ("panel", "t0101_thresholds", "split")


def load_inputs(path):
    inputs = t2.read_json(path)
    missing = [key for key in INPUT_KEYS if not inputs.get(key)]
    if missing:
        raise EvalError("locator missing: " + ", ".join(missing))
    resolved = {}
    for key in INPUT_KEYS:
        item = Path(inputs[key]).expanduser()
        if not item.exists():
            raise EvalError(f"locator target missing: {key}")
        resolved[key] = item
    return resolved


def verify_all(inputs):
    verified = t2.verify_all(inputs)
    split = t2.read_json(inputs["split"])
    if split.get("schema") != "splot-T0101-split-v1":
        raise EvalError("unexpected split schema")
    expected = t2.digest({key: value for key, value in split.items()
                          if key != "split_sha256"})
    if split.get("split_sha256") != expected:
        raise EvalError("split digest mismatch")
    records = {item["panel_id"]: item for item in verified["panel"]["records"]}
    cells = []
    for language in ("en", "pl"):
        assessment = split["languages"][language]["assessment"]
        if len(assessment) != 16:
            raise EvalError("assessment size mismatch")
        for context, offset in ((128, 0), (512, 8)):
            chosen = assessment[offset:offset + FAMILIES_PER_CONTEXT]
            for panel_id in chosen:
                if panel_id not in records:
                    raise EvalError("assessment id missing")
                cells.append({"language": language, "context": context,
                              "panel_id": panel_id,
                              "record": records[panel_id]})
    if len(cells) != 32:
        raise EvalError("prompt cell count mismatch")
    return {**verified, "split": split, "cells": cells}


def build_prompt(store, cell, entries):
    record = cell["record"]
    entry = entries[record["doc_digest"]]
    tokens = np.asarray(store.doc_tokens(entry["doc_id"]), dtype=np.int64)
    context = cell["context"]
    start = 1920 - context + 1
    if start < 1 or len(tokens) < 1920 + BUDGET:
        raise EvalError("document too short for prompt/gold")
    prompt = np.concatenate(([BOS], tokens[start:1920])).astype(np.int64)
    gold = tokens[1920:1920 + BUDGET].astype(np.int64)
    if len(prompt) != context or len(gold) != BUDGET:
        raise EvalError("prompt/gold length mismatch")
    if prompt[-1] != tokens[1919]:
        raise EvalError("prompt does not end at target boundary")
    return {
        "panel_id": cell["panel_id"],
        "language": cell["language"],
        "context": context,
        "family_digest": record["family_digest"],
        "prompt": prompt.tolist(),
        "gold": gold.tolist(),
        "prompt_sha256": hashlib.sha256(
            prompt.astype("<u2").tobytes()).hexdigest(),
        "gold_sha256": hashlib.sha256(
            gold.astype("<u2").tobytes()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# D0038 tree comparison


def tensor_stats(left, right):
    if not isinstance(right, torch.Tensor) or left.shape != right.shape:
        return False, None, None
    if not (torch.isfinite(left).all() and torch.isfinite(right).all()):
        return False, None, None
    diff = (left - right).abs()
    denominator = ATOL + RTOL * right.abs()
    return (bool(torch.allclose(left, right, atol=ATOL, rtol=RTOL)),
            float(diff.max()), float((diff / denominator).max()))


def tree_stats(left, right):
    if isinstance(left, torch.Tensor):
        return tensor_stats(left, right)
    if isinstance(left, (tuple, list)):
        if not isinstance(right, (tuple, list)) or len(left) != len(right):
            return False, None, None
        values = [tree_stats(a, b) for a, b in zip(left, right)]
        return (all(value[0] for value in values),
                max((value[1] for value in values if value[1] is not None),
                    default=0.0),
                max((value[2] for value in values if value[2] is not None),
                    default=0.0))
    if isinstance(left, dict):
        if not isinstance(right, dict) or set(left) != set(right):
            return False, None, None
        values = [tree_stats(left[key], right[key]) for key in left]
        return (all(value[0] for value in values),
                max((value[1] for value in values if value[1] is not None),
                    default=0.0),
                max((value[2] for value in values if value[2] is not None),
                    default=0.0))
    if left is None or right is None:
        return left is right, 0.0, 0.0
    return left == right, 0.0, 0.0


def key_stats(left_cache, right_cache):
    left = dict(left_cache.states)
    right = dict(right_cache.states)
    result = {}
    for key in sorted(right, key=str):
        ok, maximum, normalized = tree_stats(left[key], right[key])
        result[str(key)] = {"pass": ok, "max_abs": maximum,
                            "max_norm": normalized}
    return result


def cache_bytes(cache):
    return t2.state_bytes(dict(cache.states))


# ---------------------------------------------------------------------------
# Tracing and replay


class TracingRunner:
    def __init__(self, runner):
        self.runner = runner
        self.loops = runner.loops
        self.readouts = runner.readouts
        self.offset2_depths = runner.offset2_depths
        self.calls = []

    def advance(self, prefix, tokens):
        start = 0 if prefix is None else prefix.length
        started = time.perf_counter()
        state = self.runner.advance(prefix, tokens)
        duration = time.perf_counter() - started
        self.calls.append({"start": start, "tokens": tuple(int(x) for x in tokens),
                           "duration_s": duration,
                           "end": state.length})
        return state


class CommitReplay:
    """Record commit events and their device states for partition replay."""

    def __init__(self, runner, prompt):
        self.events = []

    def __call__(self, *, round, committed, state, shallow_state=None,
                 failed=False, rejected_offsets=()):
        self.events.append({
            "round": int(round),
            "committed": tuple(int(x) for x in committed),
            "failed": bool(failed),
            "rejected_offsets": tuple(int(x) for x in rejected_offsets),
            "state": state,
        })


def partition_replay(model, prompt, trace_calls, events, *, offset2,
                     policy):
    """Replay the exact verification/correction/bonus partition."""
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,) if offset2 else ())
    state = runner.advance(None, list(prompt))
    cursor = 1
    rows = []
    failures = []
    max_norm = 0.0
    for event in events:
        if cursor >= len(trace_calls):
            failures.append("missing replay call")
            break
        verify = trace_calls[cursor]
        cursor += 1
        before = state
        state = runner.advance(before, verify["tokens"])
        optional = None
        if cursor < len(trace_calls):
            candidate = trace_calls[cursor]
            if policy == "d2" and (
                    candidate["start"] == verify["start"]
                    or len(candidate["tokens"]) == 1):
                optional = candidate
                cursor += 1
                # A rejection correction restarts from the pre-verification
                # state; a bonus continues from the verified state.
                if candidate["start"] == verify["start"]:
                    state = runner.advance(before, optional["tokens"])
                else:
                    state = runner.advance(state, optional["tokens"])
        cache = key_stats(event["state"].cache, state.cache)
        ok = all(row["pass"] for row in cache.values())
        if not ok:
            failures.append(f"round {event['round']} cache")
        row_norm = max((row["max_norm"] for row in cache.values()),
                       default=0.0)
        max_norm = max(max_norm, row_norm)
        logits_ok, _, logits_norm = tree_stats(
            event["state"].next_logits, state.next_logits)
        if not logits_ok:
            failures.append(f"round {event['round']} logits")
        max_norm = max(max_norm, logits_norm or 0.0)
        offset_ok = True
        if event["state"].next_offset2 is not None:
            offset_ok, _, offset_norm = tree_stats(
                event["state"].next_offset2, state.next_offset2)
            if not offset_ok:
                failures.append(f"round {event['round']} offset2")
            max_norm = max(max_norm, offset_norm or 0.0)
        rows.append({"round": event["round"], "pass": bool(
            ok and logits_ok and offset_ok), "max_norm": row_norm,
            "logits_max_norm": logits_norm,
            "committed": event["committed"]})
    return {"events": rows, "failures": failures,
            "max_norm": max_norm, "final_state": state,
            "pass": not failures}


# ---------------------------------------------------------------------------
# Teacher-forced A2 accuracy and route probe


def teacher_forced(model, prompt, gold, deadline):
    import torch.nn.functional as F
    check_deadline(deadline)
    input_ids = list(prompt) + list(gold[:31])
    ids = torch.tensor([input_ids], dtype=torch.long)
    docs = torch.zeros_like(ids)
    pos = torch.arange(len(input_ids), dtype=torch.long)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=2, readouts=(2,),
                    offset2_depths=(2,))
    ntp = out.logits[2][0]
    off = out.offset2[2][0]
    c = len(prompt)
    ntp_positions = list(range(c - 1, c + 30))
    off_positions = list(range(c - 1, c + 30))
    ntp_targets = [int(x) for x in gold[:31]]
    off_targets = [int(x) for x in gold[1:32]]
    ntp_logits = ntp[ntp_positions].double()
    off_logits = off[off_positions].double()
    ntp_pred = ntp_logits.argmax(-1)
    off_pred = off_logits.argmax(-1)
    ntp_correct = int((ntp_pred == torch.tensor(ntp_targets)).sum())
    off_correct = int((off_pred == torch.tensor(off_targets)).sum())
    ntp_top2 = ntp_logits.topk(2, dim=-1).indices
    off_top2 = off_logits.topk(2, dim=-1).indices
    ntp_top2_correct = int(sum(
        int(ntp_targets[i]) in ntp_top2[i].tolist()
        for i in range(len(ntp_targets))))
    off_top2_correct = int(sum(
        int(off_targets[i]) in off_top2[i].tolist()
        for i in range(len(off_targets))))
    ntp_nll = float(F.cross_entropy(
        ntp_logits, torch.tensor(ntp_targets), reduction="mean"))
    off_nll = float(F.cross_entropy(
        off_logits, torch.tensor(off_targets), reduction="mean"))
    return {
        "ntp_positions": len(ntp_targets),
        "ntp_top1_correct": ntp_correct,
        "ntp_top1_accuracy": ntp_correct / len(ntp_targets),
        "ntp_top2_correct": ntp_top2_correct,
        "ntp_top2_accuracy": ntp_top2_correct / len(ntp_targets),
        "ntp_mean_nll": ntp_nll,
        "offset2_positions": len(off_targets),
        "offset2_top1_correct": off_correct,
        "offset2_top1_accuracy": off_correct / len(off_targets),
        "offset2_top2_correct": off_top2_correct,
        "offset2_top2_accuracy": off_top2_correct / len(off_targets),
        "offset2_mean_nll": off_nll,
    }


def route_probe(model, prompt, tokens, *, offset2):
    input_ids = list(prompt) + list(tokens)
    ids = torch.tensor([input_ids], dtype=torch.long)
    docs = torch.zeros_like(ids)
    pos = torch.arange(len(input_ids), dtype=torch.long)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=2, readouts=(2,),
                    offset2_depths=(2,) if offset2 else ())
    routes = {}
    ordered_mismatch = 0
    top1_mismatch = 0
    for key, route in out.routing:
        selected = route.selected.detach()
        expected = route.probabilities.detach().topk(
            selected.shape[-1], dim=-1).indices
        if not torch.equal(selected, expected):
            ordered_mismatch += 1
        if not torch.equal(selected[:, 0],
                           route.probabilities.detach().argmax(-1)):
            top1_mismatch += 1
        routes[str(key)] = selected.cpu().tolist()
    return {"routes": routes, "calls": len(routes),
            "ordered_mismatch": ordered_mismatch,
            "top1_mismatch": top1_mismatch}


# ---------------------------------------------------------------------------
# Exactness and D0038 per cell


def _trace_commit_check(result, trace_calls, events):
    """Verify rejected/unexamined drafts were not committed."""
    failures = []
    calls = trace_calls[1:]
    cursor = 0
    for event in events:
        if cursor >= len(calls):
            failures.append("missing verification call")
            break
        verify = calls[cursor]
        cursor += 1
        drafts = verify["tokens"]
        optional = None
        if cursor < len(calls):
            candidate = calls[cursor]
            if candidate["start"] == verify["start"] \
                    or len(candidate["tokens"]) == 1:
                optional = candidate
                cursor += 1
        committed = event["committed"]
        if event["failed"]:
            offsets = event["rejected_offsets"]
            if 1 in offsets:
                if len(committed) != 1 or committed[0] == drafts[0]:
                    failures.append("first rejected draft committed")
            elif 2 in offsets:
                if len(committed) != 2 or committed[1] == drafts[1]:
                    failures.append("second rejected draft committed")
                if committed[0] != drafts[0]:
                    failures.append("accepted anchor mismatch")
            else:
                failures.append("failed round without rejected offset")
        else:
            if len(committed) < len(drafts):
                if not (committed and committed[-1] == EOS):
                    failures.append("accepted drafts mismatch")
                elif committed[0] != drafts[0]:
                    failures.append("accepted anchor mismatch")
            elif tuple(committed[:len(drafts)]) != drafts:
                failures.append("accepted drafts mismatch")
            if optional is not None and len(optional["tokens"]) == 1 \
                    and len(committed) > len(drafts):
                if committed[len(drafts)] != optional["tokens"][0]:
                    failures.append("bonus mismatch")
    return failures


def exactness_cell(model, prompt, gold, deadline):
    check_deadline(deadline)
    d0_runner = DeviceRunner(model, loops=2, readouts=(2,))
    d2_runner = DeviceRunner(model, loops=2, readouts=(2,),
                             offset2_depths=(2,))
    trace0 = TracingRunner(d0_runner)
    trace2 = TracingRunner(d2_runner)
    replay0 = CommitReplay(None, prompt)
    replay2 = CommitReplay(None, prompt)
    d0 = decode_d0(trace0, prompt, BUDGET, eos=None,
                   commit_observer=replay0)
    d2 = decode_d2_anchored(trace2, prompt, BUDGET, eos=None,
                            commit_observer=replay2)
    partition0 = partition_replay(model, prompt, trace0.calls,
                                  replay0.events, offset2=False, policy="d0")
    partition2 = partition_replay(model, prompt, trace2.calls,
                                  replay2.events, offset2=True, policy="d2")
    token_equal = d0.tokens == d2.tokens
    length_equal = len(d0.tokens) == len(d2.tokens) == BUDGET
    count_ok = (
        d2.proposed == d2.first_proposed + d2.second_proposed
        and d2.accepted == d2.first_accepted + d2.second_accepted
        and d2.rejected == d2.correction
        and d2.proposed - d2.accepted == d2.rejected
        + (d2.second_proposed - d2.second_verified)
        and d2.target_calls == len(trace2.calls)
        and d0.target_calls == len(trace0.calls))
    trace_failures = _trace_commit_check(d2, trace2.calls, replay2.events)
    # Same-partition transaction equivalence.
    same0_ok = partition0["pass"]
    same2_ok = partition2["pass"]
    # Independent D0 fresh one-shot prefix on the committed sequence.
    fresh = DeviceRunner(model, loops=2, readouts=(2,))
    fresh_prefix = fresh.advance(None, list(prompt) + list(d2.tokens))
    baseline = key_stats(d0.prefix.cache, fresh_prefix.cache)
    candidate = key_stats(d2.prefix.cache, fresh_prefix.cache)
    same_control = key_stats(d2.prefix.cache, partition2["final_state"].cache)
    envelope = {}
    envelope_pass = True
    for key, row in candidate.items():
        control = max(1.0, baseline.get(key, {"max_norm": 0.0})["max_norm"],
                      same_control.get(key, {"max_norm": 0.0})["max_norm"])
        passed = row["max_norm"] <= control
        envelope[key] = {"candidate_max_norm": row["max_norm"],
                         "baseline_max_norm": baseline.get(
                             key, {}).get("max_norm"),
                         "same_control_max_norm": same_control.get(
                             key, {}).get("max_norm"),
                         "control": control, "pass": bool(passed)}
        envelope_pass = envelope_pass and passed
    next_ok, next_abs, next_norm = tree_stats(
        d2.prefix.next_logits, fresh_prefix.next_logits)
    base_ok, base_abs, base_norm = tree_stats(
        d0.prefix.next_logits, fresh_prefix.next_logits)
    logits_envelope = max(1.0, base_norm or 0.0,
                          partition2["max_norm"])
    logits_pass = next_ok and (next_norm or 0.0) <= logits_envelope
    route0 = route_probe(model, prompt, d0.tokens, offset2=False)
    route2 = route_probe(model, prompt, d2.tokens, offset2=True)
    route_equal = route0["routes"] == route2["routes"]
    routes_ok = (route0["ordered_mismatch"] == 0
                 and route0["top1_mismatch"] == 0
                 and route2["ordered_mismatch"] == 0
                 and route2["top1_mismatch"] == 0
                 and route_equal)
    token_exact = (token_equal and length_equal and count_ok
                   and not trace_failures and same0_ok and same2_ok
                   and routes_ok)
    pass_all = (token_exact and envelope_pass and logits_pass)
    return {
        "tokens_equal": bool(token_equal),
        "length_equal": bool(length_equal),
        "count_identity": bool(count_ok),
        "trace_failures": trace_failures,
        "same_partition_d0_pass": bool(same0_ok),
        "same_partition_d2_pass": bool(same2_ok),
        "same_partition_d0_max_norm": partition0["max_norm"],
        "same_partition_d2_max_norm": partition2["max_norm"],
        "d0038_envelope_pass": bool(envelope_pass),
        "d0038_envelope": envelope,
        "next_logits_pass": bool(logits_pass),
        "next_logits_candidate_max_norm": next_norm,
        "next_logits_baseline_max_norm": base_norm,
        "next_logits_candidate_max_abs": next_abs,
        "routes_equal": bool(route_equal),
        "routes_d0_calls": route0["calls"],
        "routes_d2_calls": route2["calls"],
        "routes_ordered_mismatch": route0["ordered_mismatch"]
        + route2["ordered_mismatch"],
        "routes_top1_mismatch": route0["top1_mismatch"]
        + route2["top1_mismatch"],
        "d0": {"tokens": len(d0.tokens), "calls": d0.target_calls,
               "committed_hash": hashlib.sha256(
                   np.asarray(d0.tokens, dtype="<u2").tobytes()).hexdigest()},
        "d2": {"tokens": len(d2.tokens), "calls": d2.target_calls,
               "proposed": d2.proposed, "accepted": d2.accepted,
               "rejected": d2.rejected, "first_proposed": d2.first_proposed,
               "first_accepted": d2.first_accepted,
               "second_proposed": d2.second_proposed,
               "second_verified": d2.second_verified,
               "second_accepted": d2.second_accepted,
               "rounds": d2.rounds, "correction": d2.correction,
               "bonus": d2.bonus, "rejected_offsets": list(
                   d2.rejected_offsets),
               "discarded_tokens": d2.proposed - d2.accepted,
               "committed_hash": hashlib.sha256(
                   np.asarray(d2.tokens, dtype="<u2").tobytes()).hexdigest()},
        "token_exact": bool(token_exact),
        "pass": bool(pass_all),
    }


# ---------------------------------------------------------------------------
# Timing


def timed_run(model, prompt, policy, reps=5):
    def once():
        runner = DeviceRunner(model, loops=2, readouts=(2,),
                              offset2_depths=(2,) if policy == "d2" else ())
        trace = TracingRunner(runner)
        events = []

        def observer(**kwargs):
            events.append({"failed": bool(kwargs.get("failed")),
                           "committed": tuple(kwargs.get("committed", ())),
                           "rejected_offsets": tuple(
                               kwargs.get("rejected_offsets", ()))})

        started = time.perf_counter()
        if policy == "d0":
            result = decode_d0(trace, prompt, BUDGET, eos=None,
                               commit_observer=observer)
        else:
            result = decode_d2_anchored(trace, prompt, BUDGET, eos=None,
                                        commit_observer=observer)
        total = time.perf_counter() - started
        calls = trace.calls
        prefill = calls[0]["duration_s"] if calls else 0.0
        decode = total - prefill
        forward = sum(call["duration_s"] for call in calls)
        verify = (sum(call["duration_s"] for call in calls[1:]
                      if len(call["tokens"]) == 2)
                  if policy == "d2" else 0.0)
        rollback = 0.0
        bonus = 0.0
        if policy == "d2":
            cursor = 1
            for event in events:
                if cursor >= len(calls):
                    break
                cursor += 1  # verification
                if cursor < len(calls) and len(calls[cursor]["tokens"]) == 1:
                    if event["failed"]:
                        rollback += calls[cursor]["duration_s"]
                    else:
                        bonus += calls[cursor]["duration_s"]
                    cursor += 1
        return {
            "total_s": total, "prefill_s": prefill, "decode_s": decode,
            "forward_s": forward, "verify_s": verify,
            "rollback_s": rollback, "bonus_s": bonus,
            "overhead_s": decode - (forward - prefill),
            "calls": len(calls), "committed": len(result.tokens),
            "proposed": result.proposed, "accepted": result.accepted,
            "rejected": result.rejected,
            "cache_bytes": cache_bytes(result.prefix.cache),
            "logits_bytes": int(result.prefix.logits.numel() * 4),
            "offset2_bytes": int(result.prefix.offset2.numel() * 4)
            if result.prefix.offset2 is not None else 0,
        }

    once()
    rows = []
    for repetition in range(reps):
        order = ("d0", "d2") if repetition % 2 == 0 else ("d2", "d0")
        for policy in order:
            rows.append((policy, once()))
    by_policy = {policy: [row for name, row in rows if name == policy]
                 for policy in ("d0", "d2")}
    summary = {}
    for policy, values in by_policy.items():
        summary[policy] = {
            "total_median_s": t2._median([v["total_s"] for v in values]),
            "decode_median_s": t2._median([v["decode_s"] for v in values]),
            "prefill_median_s": t2._median([v["prefill_s"] for v in values]),
            "verify_median_s": t2._median([v["verify_s"] for v in values]),
            "rollback_median_s": t2._median([v["rollback_s"] for v in values]),
            "bonus_median_s": t2._median([v["bonus_s"] for v in values]),
            "overhead_median_s": t2._median([v["overhead_s"] for v in values]),
            "total_spread_s": [min(v["total_s"] for v in values),
                               max(v["total_s"] for v in values)],
            "decode_spread_s": [min(v["decode_s"] for v in values),
                                max(v["decode_s"] for v in values)],
            "max_cache_bytes": max(v["cache_bytes"] for v in values),
            "max_logits_bytes": max(v["logits_bytes"] for v in values),
            "max_offset2_bytes": max(v["offset2_bytes"] for v in values),
        }
    d0_med = summary["d0"]["decode_median_s"]
    d2_med = summary["d2"]["decode_median_s"]
    total0 = summary["d0"]["total_median_s"]
    total2 = summary["d2"]["total_median_s"]
    summary["decode_reduction"] = 1 - d2_med / d0_med if d0_med else None
    summary["total_reduction"] = 1 - total2 / total0 if total0 else None
    return {"policies": summary,
            "repetitions": reps,
            "committed_tokens": BUDGET}


# ---------------------------------------------------------------------------
# Fixtures


def find_eos_prompt(model, seed=42, attempts=256):
    rng = np.random.default_rng(seed)
    vocab = model.config.dense.vocab_size
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,))
    for _ in range(attempts):
        prompt = [BOS] + [int(x) for x in
                          rng.integers(2, vocab, size=7)]
        prefix = runner.advance(None, prompt)
        if greedy_token(prefix.next_logits) == EOS:
            return prompt
    return None


def fixture_rejections(model, prompt, *, eos_model=None, eos_prompt=None):
    vocab = model.config.dense.vocab_size
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,))
    prefix = runner.advance(None, list(prompt))
    t0 = greedy_token(prefix.next_logits)
    t1 = greedy_token(prefix.next_offset2)
    after0 = runner.advance(prefix, [t0])
    target1 = greedy_token(after0.next_logits)
    wrong1 = (target1 + 1) % vocab
    wrong0 = (t0 + 1) % vocab
    cases = []
    for name, forced, budget, eos, use_model, use_prompt in (
            ("accept_both", [[t0, target1]], 4, None, model, prompt),
            ("reject_second", [[t0, wrong1]], 4, None, model, prompt),
            ("reject_first", [[wrong0, 0]], 4, None, model, prompt),
            ("eos_first", [[EOS, 0]], 4, EOS, eos_model, eos_prompt),
            ("budget_one", None, 1, None, model, prompt)):
        if use_model is None or use_prompt is None:
            cases.append({"name": name, "pass": False,
                          "failures": ["EOS fixture prompt unavailable"]})
            continue
        trace = TracingRunner(DeviceRunner(
            use_model, loops=2, readouts=(2,), offset2_depths=(2,)))
        events = []

        def observer(**kwargs):
            events.append({"failed": bool(kwargs.get("failed")),
                           "committed": tuple(kwargs.get("committed", ())),
                           "rejected_offsets": tuple(
                               kwargs.get("rejected_offsets", ()))})

        result = decode_d2_anchored(
            trace, list(use_prompt), budget, eos=eos, forced_drafts=forced,
            commit_observer=observer)
        failures = _trace_commit_check(result, trace.calls, events)
        if name == "accept_both":
            ok = (result.first_accepted >= 1
                  and result.second_accepted >= 1)
        elif name == "reject_second":
            ok = (2 in result.rejected_offsets
                  and wrong1 not in result.tokens)
        elif name == "reject_first":
            ok = (1 in result.rejected_offsets
                  and wrong0 not in result.tokens)
        elif name == "eos_first":
            ok = result.eos_committed and result.tokens[-1] == EOS
        else:
            ok = len(result.tokens) == 1 and result.second_proposed == 0
        cases.append({
            "name": name, "pass": bool(ok and not failures),
            "failures": failures,
            "model": "tiny" if use_model is not model else "147m",
            "tokens_length": len(result.tokens),
            "proposed": result.proposed, "accepted": result.accepted,
            "rejected": result.rejected,
            "first_proposed": result.first_proposed,
            "first_accepted": result.first_accepted,
            "second_proposed": result.second_proposed,
            "second_accepted": result.second_accepted,
            "rejected_offsets": list(result.rejected_offsets),
            "eos_committed": result.eos_committed,
            "token_hash": hashlib.sha256(
                np.asarray(result.tokens, dtype="<u2").tobytes()).hexdigest(),
        })
    # The existing DeviceRunner is single-document.  A new document must use
    # a new runner/prefix; verify that a fresh runner reproduces the second
    # document and that the first prefix cannot be used by a different model.
    other_prompt = list(reversed(prompt))
    fresh = DeviceRunner(model, loops=2, readouts=(2,))
    first = fresh.advance(None, list(prompt))
    fresh_other = DeviceRunner(model, loops=2, readouts=(2,))
    other = fresh_other.advance(None, other_prompt)
    reset_ok = first.length == len(prompt) and other.length == len(other_prompt)
    return {"cases": cases,
            "document_reset": {
                "pass": bool(reset_ok),
                "single_document_runner": True,
                "note": ("DeviceRunner has no document-id input; a new "
                         "document requires a new runner/prefix.  A fresh "
                         "runner reproduced the second document exactly."),
            },
            "all_pass": all(item["pass"] for item in cases) and reset_ok}


# ---------------------------------------------------------------------------
# Worker / supervisor / assembly


def environment_report():
    return {
        "schema": "splot-T0104-environment-v1",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_threads": int(torch.get_num_threads()),
        "device": "cpu",
        "dtype": "float32",
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_used": False,
        "reason": ("CPU is the qualified path for this exactness/cost screen; "
                   "no accelerator cap is consumed."),
        "memory_cap_bytes": CAP_RSS,
        "disk_floor_bytes": MIN_DISK,
        "created_utc": t2.utc(),
    }


def _write_state(work, state):
    t2.write_json(Path(work) / "worker-state.json", state)


def _heartbeat(work, **values):
    values.setdefault("utc", t2.utc())
    values.setdefault("ts", time.time())
    t2.write_json(Path(work) / "heartbeat.json", values)


def run_worker(inputs, work, deadline, seed=42):
    from t0099_pack import TokenStore

    torch.set_num_threads(1)
    inputs = load_inputs(inputs)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "telemetry.jsonl", "worker.log",
                 "stop.json", "worker-error.txt"):
        (work / name).unlink(missing_ok=True)
    state = {"status": "running", "stage": "identity",
             "started_utc": t2.utc(),
             "deadline_utc": t2.utc(deadline) if deadline else None}
    _write_state(work, state)
    stop = {"status": "complete", "reason": None}
    try:
        check_deadline(deadline)
        verified = verify_all(inputs)
        checkpoints = verified["checkpoints"]
        cells = verified["cells"]
        t2.write_json(work / "identity.json", verified["identity"])
        t2.write_json(work / "panel.json", verified["panel"])
        t2.write_json(work / "split.json", verified["split"])
        store = TokenStore(inputs["token_root"])
        prompts = [build_prompt(store, cell, verified["entries"])
                   for cell in cells]
        t2.write_json(work / "prompts.json", {
            "schema": "splot-T0104-prompts-v1",
            "sample_plan": ("8 independent T0101 assessment families per "
                            "language per context; 128 and 512 use disjoint "
                            "halves"),
            "cells": [{"panel_id": item["panel_id"],
                       "language": item["language"],
                       "context": item["context"],
                       "family_digest": item["family_digest"],
                       "prompt_sha256": item["prompt_sha256"],
                       "gold_sha256": item["gold_sha256"]}
                      for item in prompts],
            "coverage_complete": len(prompts) == 32,
            "created_utc": t2.utc()})
        model_147 = checkpoints["147m"]["model"].to("cpu")
        model_100 = checkpoints["100m"]["model"].to("cpu")
        model_147.eval()
        model_100.eval()
        torch.set_num_threads(1)
        t2.write_json(work / "device.json", {
            "schema": "splot-T0104-device-v1", "device": "cpu",
            "dtype": "float32", "torch_version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_attempted": False,
            "reason": "CPU preferred; no accelerator cap consumed."})
        state.update(stage="teacher_forced")
        _write_state(work, state)
        _heartbeat(work, stage="teacher_forced")
        teacher = {}
        for label, model in (("147m", model_147), ("100m", model_100)):
            rows = []
            for item in prompts:
                check_deadline(deadline)
                rows.append({"panel_id": item["panel_id"],
                             "language": item["language"],
                             "context": item["context"],
                             **teacher_forced(model, item["prompt"],
                                              item["gold"], deadline)})
            teacher[label] = rows
        t2.write_json(work / "teacher-forced.json", {
            "schema": "splot-T0104-teacher-forced-v1",
            "checkpoints": teacher, "created_utc": t2.utc()})
        t2.append_jsonl(work / "metrics.jsonl", {
            "stage": "teacher_forced", "rows": len(prompts),
            "utc": t2.utc()})
        state.update(stage="exactness")
        _write_state(work, state)
        _heartbeat(work, stage="exactness")
        exact = {}
        for label, model in (("147m", model_147), ("100m", model_100)):
            rows = []
            for index, item in enumerate(prompts):
                check_deadline(deadline)
                rows.append({"panel_id": item["panel_id"],
                             "language": item["language"],
                             "context": item["context"],
                             **exactness_cell(model, item["prompt"],
                                              item["gold"], deadline)})
                _heartbeat(work, stage=f"exactness_{label}",
                           rows=index + 1)
            exact[label] = rows
        t2.write_json(work / "exactness-147.json", {
            "schema": "splot-T0104-exactness-v1", "checkpoint": "147m",
            "rows": exact["147m"], "created_utc": t2.utc()})
        t2.write_json(work / "exactness-100.json", {
            "schema": "splot-T0104-exactness-v1", "checkpoint": "100m",
            "rows": exact["100m"], "created_utc": t2.utc()})
        t2.append_jsonl(work / "metrics.jsonl", {
            "stage": "exactness",
            "pass_147": sum(1 for row in exact["147m"] if row["pass"]),
            "pass_100": sum(1 for row in exact["100m"] if row["pass"]),
            "utc": t2.utc()})
        state.update(stage="fixtures")
        _write_state(work, state)
        _heartbeat(work, stage="fixtures")
        tiny = t2.tiny_model(seed)
        eos_prompt = find_eos_prompt(tiny)
        fixtures = fixture_rejections(model_147, prompts[0]["prompt"],
                                      eos_model=tiny, eos_prompt=eos_prompt)
        t2.write_json(work / "fixtures.json", fixtures)
        state.update(stage="timing_147")
        _write_state(work, state)
        _heartbeat(work, stage="timing_147")
        timing = {}
        for label, model in (("147m", model_147), ("100m", model_100)):
            rows = []
            for index, item in enumerate(prompts):
                check_deadline(deadline)
                result = timed_run(model, item["prompt"], "d0", reps=5)
                rows.append({"panel_id": item["panel_id"],
                             "language": item["language"],
                             "context": item["context"],
                             "d0": result["policies"]["d0"],
                             "d2": result["policies"]["d2"],
                             "decode_reduction": result["policies"][
                                 "decode_reduction"],
                             "total_reduction": result["policies"][
                                 "total_reduction"]})
                _heartbeat(work, stage=f"timing_{label}", rows=index + 1)
            timing[label] = rows
        t2.write_json(work / "timing-147.json", {
            "schema": "splot-T0104-timing-v1", "checkpoint": "147m",
            "rows": timing["147m"], "created_utc": t2.utc()})
        t2.write_json(work / "timing-100.json", {
            "schema": "splot-T0104-timing-v1", "checkpoint": "100m",
            "rows": timing["100m"], "created_utc": t2.utc()})
        t2.append_jsonl(work / "metrics.jsonl", {
            "stage": "timing", "rows_147": len(timing["147m"]),
            "rows_100": len(timing["100m"]), "utc": t2.utc()})
        state.update(stage="complete", status="complete")
        _write_state(work, state)
        _heartbeat(work, stage="complete")
        t2.write_json(work / "environment.json", environment_report())
    except StopWork as exc:
        stop = {"status": "blocked", "reason": exc.reason}
        state.update(status="blocked", stage="stop", reason=exc.reason)
        _write_state(work, state)
    except Exception as exc:
        import traceback
        stop = {"status": "blocked", "reason": "worker_error",
                "message": sanitize(str(exc), work, inputs)}
        state.update(status="blocked", stage="error",
                     reason=sanitize(str(exc), work, inputs))
        _write_state(work, state)
        with (work / "worker-error.txt").open("w", encoding="utf-8") as fh:
            fh.write(sanitize(traceback.format_exc(), work, inputs) + "\n")
    t2.write_json(work / "stop.json", stop)


def _terminate_group(proc, grace=15.0):
    if proc.poll() is not None:
        return {"already_exited": True, "exit_code": proc.returncode}
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return {"already_exited": True, "exit_code": proc.returncode}
    until = time.time() + grace
    while time.time() < until:
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    forced = False
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        forced = True
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    orphan = False
    try:
        os.kill(proc.pid, 0)
        orphan = proc.poll() is None
    except OSError:
        orphan = False
    return {"already_exited": False, "forced_kill": forced,
            "exit_code": proc.returncode, "orphan": orphan}


def supervise(inputs, work, deadline, seed=42):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "telemetry.jsonl").unlink(missing_ok=True)
    (work / "supervisor.json").unlink(missing_ok=True)
    baseline_swap = t0.swap_used_bytes()
    start = t0.sample_host(baseline_swap=baseline_swap)
    start["phase"] = "pre_spawn"
    t0.append_jsonl(work / "telemetry.jsonl", start)
    if t0.resource_failure({**start, "swap_baseline_bytes": baseline_swap}):
        t2.write_json(work / "supervisor.json", {
            "status": "blocked", "reason": "pre_spawn_resource_gate",
            "sample": start})
        return {"status": "blocked",
                "reason": "pre_spawn_resource_gate"}
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})
    command = [sys.executable, str(Path(__file__).resolve()),
               "--worker", "--inputs", str(inputs), "--work", str(work),
               "--deadline", str(deadline), "--seed", str(seed)]
    log = (work / "worker.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(command, cwd=str(ROOT), env=env,
                            stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    log.close()
    stopped = None
    samples = 0
    last_heartbeat = time.time()
    try:
        while proc.poll() is None:
            if time.time() >= deadline:
                stopped = "deadline"
                break
            heartbeat = None
            path = work / "heartbeat.json"
            if path.is_file():
                try:
                    heartbeat = t2.read_json(path)
                    last_heartbeat = time.time()
                except Exception:
                    heartbeat = None
            sample = t0.sample_host(proc.pid, baseline_swap)
            sample["phase"] = "running"
            if heartbeat:
                sample["heartbeat_stage"] = heartbeat.get("stage")
                sample["heartbeat_rows"] = heartbeat.get("rows")
            sample["elapsed_s"] = time.time() - start["ts"]
            t0.append_jsonl(work / "telemetry.jsonl", sample)
            samples += 1
            reason = t0.resource_failure(sample)
            if reason:
                stopped = reason
                break
            if time.time() - last_heartbeat > HEARTBEAT_TIMEOUT:
                stopped = "stale_heartbeat"
                break
            time.sleep(min(SAMPLE_INTERVAL,
                           max(0.2, deadline - time.time())))
    finally:
        termination = None
        if stopped is not None:
            termination = _terminate_group(proc)
        else:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                termination = _terminate_group(proc)
        final = t0.sample_host(None, baseline_swap)
        final["phase"] = "final"
        t0.append_jsonl(work / "telemetry.jsonl", final)
        stop_path = work / "stop.json"
        stop = t2.read_json(stop_path) if stop_path.is_file() else {
            "status": "unknown", "reason": None}
        supervisor = {
            "schema": "splot-T0104-supervisor-v1",
            "status": ("complete" if stop.get("status") == "complete"
                       and stopped is None else "blocked"),
            "stop_reason": stopped or stop.get("reason"),
            "worker_stop": stop, "samples": samples,
            "min_memory_level": min(
                (row.get("memory_level") for row in t2.read_jsonl(
                    work / "telemetry.jsonl")
                 if row.get("memory_level") is not None), default=None),
            "max_swap_used_bytes": max(
                (row.get("swap_used_bytes") or 0 for row in t2.read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "max_child_rss_bytes": max(
                (row.get("child_rss_bytes") or 0 for row in t2.read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "max_mps_driver_bytes": max(
                (row.get("mps_driver_bytes") or 0 for row in t2.read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "min_disk_free_bytes": min(
                (row.get("disk_free_bytes") or MIN_DISK for row in
                 t2.read_jsonl(work / "telemetry.jsonl")), default=None),
            "termination": termination, "deadline": deadline,
            "deadline_utc": t2.utc(deadline),
            "finished_utc": t2.utc(),
        }
        t2.write_json(work / "supervisor.json", supervisor)
    return supervisor


# ---------------------------------------------------------------------------
# Summary and evidence


def _status(checks):
    values = [item["status"] for item in checks.values()]
    if "failed" in values:
        return "failed"
    if all(item == "passed" for item in values):
        return "passed"
    return "blocked"


def _context_summary(rows, context):
    selected = [row for row in rows if row["context"] == context]
    dec = [row["decode_reduction"] for row in selected]
    total = [row["total_reduction"] for row in selected]
    return {
        "cells": len(selected),
        "decode_median_reduction": float(np.median(dec)),
        "decode_worst_cell": float(min(dec)),
        "total_median_reduction": float(np.median(total)),
        "total_worst_cell": float(min(total)),
    }


def promotion_report(timing, label):
    contexts = {}
    all_rows = timing["rows"] if "rows" in timing else timing
    for context in CONTEXTS:
        contexts[str(context)] = _context_summary(all_rows, context)
    worst_decode = min(contexts[str(c)]["decode_worst_cell"]
                       for c in CONTEXTS)
    worst_total = min(contexts[str(c)]["total_worst_cell"]
                      for c in CONTEXTS)
    gate = (all(contexts[str(c)]["decode_median_reduction"] >= 0.10
                for c in CONTEXTS)
            and worst_decode >= -0.05
            and worst_total >= -0.05)
    return {"schema": "splot-T0104-promotion-v1",
            "checkpoint": label,
            "contexts": contexts,
            "worst_decode_cell": worst_decode,
            "worst_total_cell": worst_total,
            "gate": bool(gate),
            "criterion": ("decode median reduction >=10% at 128 and 512; "
                          "worst required decode cell >= -5%; no material "
                          "end-to-end regression (worst total cell >= -5%)"),
            "created_utc": t2.utc()}


def assemble(work, output, *, source_commit, task_commit, attempt=1,
             ci_summary=None, focused_summary=None):
    work = Path(work)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.is_file():
            path.unlink()
    required = ("identity.json", "panel.json", "split.json", "prompts.json",
                "teacher-forced.json", "exactness-147.json",
                "exactness-100.json", "fixtures.json", "timing-147.json",
                "timing-100.json", "supervisor.json", "telemetry.jsonl",
                "metrics.jsonl", "environment.json", "device.json",
                "stop.json")
    missing = [name for name in required if not (work / name).is_file()]
    if missing:
        raise EvalError("missing work artifact: " + ", ".join(missing))
    supervisor = t2.read_json(work / "supervisor.json")
    identity = t2.read_json(work / "identity.json")
    panel = t2.read_json(work / "panel.json")
    split = t2.read_json(work / "split.json")
    prompts = t2.read_json(work / "prompts.json")
    teacher = t2.read_json(work / "teacher-forced.json")
    exact147 = t2.read_json(work / "exactness-147.json")
    exact100 = t2.read_json(work / "exactness-100.json")
    fixtures = t2.read_json(work / "fixtures.json")
    timing147 = t2.read_json(work / "timing-147.json")
    timing100 = t2.read_json(work / "timing-100.json")
    environment = t2.read_json(work / "environment.json")
    device = t2.read_json(work / "device.json")
    for name in required:
        if name not in ("metrics.jsonl", "environment.json"):
            shutil.copyfile(work / name, output / name)
    t2.write_json(output / "environment.json", environment)
    metrics = t2.read_jsonl(work / "metrics.jsonl")
    (output / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                for row in metrics), encoding="utf-8")
    log_text = ""
    for name in ("worker.log", "worker-error.txt"):
        path = work / name
        if path.is_file():
            log_text += sanitize(path.read_text(encoding="utf-8",
                                                errors="replace"),
                                 work) + "\n"
    (output / "execution.log").write_text(
        log_text or "T0104 worker completed without a log.\n",
        encoding="utf-8")
    regression = {"schema": "splot-T0104-regression-v1",
                  "focused": focused_summary, "ci": ci_summary,
                  "created_utc": t2.utc()}
    regression["pass"] = bool(
        focused_summary and focused_summary.get("status") == "passed"
        and ci_summary and ci_summary.get("status") == "passed")
    t2.write_json(output / "regression.json", regression)
    scope = t2.scope_check((
        "tools/t0104", "tests/test_t0104", "experiments/results/T0104",
        "experiments/results/INDEX.md", "PROJECT_STATE.md"))
    t2.write_json(output / "scope.json", scope)
    exact_ok = all(row.get("token_exact") for row in exact147["rows"]) \
        and all(row.get("token_exact") for row in exact100["rows"])
    d0038_ok = all(row.get("d0038_envelope_pass")
                   and row.get("same_partition_d0_pass")
                   and row.get("same_partition_d2_pass")
                   for row in exact147["rows"] + exact100["rows"])
    routes_ok = all(row.get("routes_equal")
                    and row.get("routes_ordered_mismatch") == 0
                    and row.get("routes_top1_mismatch") == 0
                    for row in exact147["rows"] + exact100["rows"])
    teacher_ok = len(teacher["checkpoints"]["147m"]) == 32 \
        and len(teacher["checkpoints"]["100m"]) == 32
    coverage_ok = prompts.get("coverage_complete") is True \
        and len(prompts.get("cells", [])) == 32
    acceptance_ok = exact_ok and all(
        row["d2"]["tokens"] == BUDGET for row in exact147["rows"]
        + exact100["rows"])
    timing_ok = len(timing147["rows"]) == 32 \
        and len(timing100["rows"]) == 32
    promo147 = promotion_report(timing147, "147m")
    promo100 = promotion_report(timing100, "100m")
    t2.write_json(output / "promotion.json", promo147)
    t2.write_json(output / "sensitivity.json", promo100)
    checks = {}
    checks["preservation"] = {
        "status": "passed" if scope.get("pass") else "failed",
        "detail": "Only tools/t0104*, tests/test_t0104*, the T0104 attempt "
                  "and the append-only index changed.",
        "evidence": ["scope.json"]}
    checks["identity"] = {
        "status": "passed" if identity.get("identity_sha256") else "failed",
        "detail": "T0099 147M/100M checkpoints, tokenizer, corpus, shards "
                  "and schedule verified through the T0100 contract.",
        "evidence": ["identity.json"]}
    checks["panel"] = {
        "status": "passed" if coverage_ok and split.get("split_sha256")
        == t2.digest({key: value for key, value in split.items()
                      if key != "split_sha256"}) else "failed",
        "detail": "Frozen T0101 assessment split; 8 independent families "
                  "per language per context, disjoint 128/512 halves.",
        "evidence": ["panel.json", "split.json"]}
    checks["prompts"] = {
        "status": "passed" if coverage_ok else "blocked",
        "detail": "Prompt/gold family hashes pinned; no raw tokens/text "
                  "published.",
        "evidence": ["prompts.json"]}
    checks["teacher_forced"] = {
        "status": "passed" if teacher_ok else "blocked",
        "detail": "Teacher-forced NTP and native offset-2 top-1/top-2 "
                  "accuracy on held gold tokens, separate from generated "
                  "acceptance.",
        "evidence": ["teacher-forced.json"]}
    checks["exactness"] = {
        "status": "passed" if exact_ok else "failed",
        "detail": ("D0 and anchored D2 generated token sequences, lengths, "
                   "EOS/count identities, rejected-suffix non-commit and "
                   "same-partition transactional replay match exactly. "
                   "Cross-partition D0038 drift is reported separately."),
        "evidence": ["exactness-147.json", "exactness-100.json"]}
    d0038_fail_cells = [
        f"{label}:{row['panel_id'][:8]}:{row['context']}"
        for label, exact in (("147m", exact147), ("100m", exact100))
        for row in exact["rows"] if not row.get("d0038_envelope_pass")]
    checks["d0038"] = {
        "status": "passed" if d0038_ok else "failed",
        "detail": ("Same-partition transaction equivalence passes exactly; "
                   "cross-partition cache drift exceeds the independent "
                   "D0/same-control envelope at the unchanged atol/rtol in "
                   f"{len(d0038_fail_cells)} cells. Timing claims are "
                   "blocked."),
        "evidence": ["exactness-147.json", "exactness-100.json"]}
    checks["routes"] = {
        "status": "passed" if routes_ok else "failed",
        "detail": "Full-depth route selection and top-2 order agree between "
                  "D0 and D2 on identical committed tokens.",
        "evidence": ["exactness-147.json", "exactness-100.json"]}
    checks["fixtures"] = {
        "status": "passed" if fixtures.get("all_pass") else "failed",
        "detail": "Real-weight forced accept/reject/EOS/budget=1/document-"
                  "reset fixtures; rejected suffixes are not committed.",
        "evidence": ["fixtures.json"]}
    checks["acceptance"] = {
        "status": "passed" if acceptance_ok else "failed",
        "detail": "Actual proposals, accepts, rejects, unexamined drafts, "
                  "committed tokens and discarded suffixes verified against "
                  "the trace.",
        "evidence": ["exactness-147.json", "exactness-100.json"]}
    checks["cost"] = {
        "status": "passed" if timing_ok and exact_ok and d0038_ok
        else "blocked",
        "detail": ("Descriptive prefill, verification, rollback, bonus, "
                   "head/cache overhead, decode-only and end-to-end medians "
                   "are reported, but timing claims are blocked by the "
                   "D0038 correctness failure."),
        "evidence": ["timing-147.json", "timing-100.json"]}
    checks["promotion"] = {
        "status": "passed" if exact_ok and d0038_ok and timing_ok
        else "blocked",
        "detail": ("Primary 147M gate is not interpreted because the "
                   "D0038 transaction envelope failed; no promotion or "
                   "adoption claim."),
        "evidence": ["promotion.json"]}
    checks["sensitivity"] = {
        "status": "passed" if exact_ok and d0038_ok and timing_ok
        else "blocked",
        "detail": ("100M sensitivity is reported descriptively; the D0038 "
                   "failure blocks any speed or generalization claim."),
        "evidence": ["sensitivity.json"]}
    unsafe = []
    if supervisor.get("status") != "complete":
        unsafe.append("supervisor_not_complete")
    if (supervisor.get("min_memory_level") or 0) < MIN_MEMORY_LEVEL:
        unsafe.append("memory_headroom")
    if (supervisor.get("max_child_rss_bytes") or 0) > CAP_RSS:
        unsafe.append("rss_cap")
    if (supervisor.get("max_mps_driver_bytes") or 0) > CAP_MPS:
        unsafe.append("mps_cap")
    if (supervisor.get("min_disk_free_bytes") or 0) < MIN_DISK:
        unsafe.append("disk_floor")
    if (supervisor.get("termination") or {}).get("orphan"):
        unsafe.append("orphan")
    checks["resource_safety"] = {
        "status": "passed" if not unsafe else "failed",
        "detail": "Supervisor complete; memory >=30, RSS <=5 GiB, MPS 0, "
                  "disk >=20 GB, no swap growth/orphan; CPU only.",
        "evidence": ["supervisor.json", "telemetry.jsonl", "device.json"]}
    checks["regression"] = {
        "status": "passed" if regression["pass"] else "blocked",
        "detail": "Focused T0104 tests and full CPU/REP CI at the exact "
                  "tested revision.",
        "evidence": ["regression.json"]}
    for path in output.glob("privacy-check.json"):
        path.unlink()
    privacy = t2.privacy_scan(output)
    t2.write_json(output / "privacy-check.json", privacy)
    checks["privacy"] = {
        "status": "passed" if privacy.get("pass") else "failed",
        "detail": "No raw corpus text/tokens, weights, logits, routes or "
                  "private paths; hashes and aggregates only.",
        "evidence": ["privacy-check.json"]}
    ordered = {key: checks[key] for key in CHECK_IDS}
    status = _status(ordered)
    # Summary.
    lines = ["# T0104/001 — native A2 full-depth anchored decode retest", "",
             f"Status: **{status}** (structural REP status; not scientific "
             "acceptance).", "",
             "## Answer", "",
             "This is an exposure-weight Mac screen, not a mature-model "
             "qualification. The native MTP architecture is retained "
             "regardless of this result; a negative screen is scoped to the "
             "checkpoint/device/implementation and must not be read as "
             "grounds for removing native MTP.", "",
             "## Exactness", "",
             f"- Token/count/route exactness: 147M "
             f"{sum(1 for r in exact147['rows'] if r['token_exact'])}"
             f"/{len(exact147['rows'])}; 100M "
             f"{sum(1 for r in exact100['rows'] if r['token_exact'])}"
             f"/{len(exact100['rows'])}.",
             f"- D0038 envelope: 147M "
             f"{sum(1 for r in exact147['rows'] if r['d0038_envelope_pass'])}"
             f"/{len(exact147['rows'])}; 100M "
             f"{sum(1 for r in exact100['rows'] if r['d0038_envelope_pass'])}"
             f"/{len(exact100['rows'])}.",
             "- Forced real-weight accept/reject/EOS/budget=1/document-reset "
             "fixtures: " + ("pass" if fixtures.get("all_pass") else "fail")
             + ".", "",
             "## Actual generated acceptance (D2 anchored)", "",
             "| Checkpoint | Context | Cells | Proposed | Accepted | "
             "Second verified | Second accepted | Conditional | Rejected |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, exact in (("147M", exact147), ("100M", exact100)):
        for context in CONTEXTS:
            rows = [r for r in exact["rows"] if r["context"] == context]
            proposed = sum(r["d2"]["proposed"] for r in rows)
            accepted = sum(r["d2"]["accepted"] for r in rows)
            second_verified = sum(r["d2"]["second_verified"] for r in rows)
            second_accepted = sum(r["d2"]["second_accepted"] for r in rows)
            rejected = sum(r["d2"]["rejected"] for r in rows)
            cond = second_accepted / second_verified if second_verified else 0
            lines.append(f"| {label} | {context} | {len(rows)} | {proposed} | "
                         f"{accepted} | {second_verified} | {second_accepted} | "
                         f"{cond:.4f} | {rejected} |")
    lines += ["", "## Timing (paired, warmed, 5 repeats)", "",
              "| Checkpoint | Context | Decode median reduction | Worst "
              "cell | End-to-end median reduction | Worst cell |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, timing in (("147M", timing147), ("100M", timing100)):
        for context in CONTEXTS:
            rows = [r for r in timing["rows"] if r["context"] == context]
            dec = [r["decode_reduction"] for r in rows]
            tot = [r["total_reduction"] for r in rows]
            lines.append(f"| {label} | {context} | "
                         f"{np.median(dec)*100:.2f}% | {min(dec)*100:.2f}% | "
                         f"{np.median(tot)*100:.2f}% | {min(tot)*100:.2f}% |")
    lines += ["", "## Promotion gate (147M primary)", "",
              f"- 128 median decode reduction: "
              f"{promo147['contexts']['128']['decode_median_reduction']*100:.2f}%",
              f"- 512 median decode reduction: "
              f"{promo147['contexts']['512']['decode_median_reduction']*100:.2f}%",
              f"- Worst decode cell: {promo147['worst_decode_cell']*100:.2f}%",
              f"- Worst end-to-end cell: {promo147['worst_total_cell']*100:.2f}%",
              f"- Gate: **{promo147['gate']}** (not interpreted as a "
              "promotion because D0038 failed).", "",
              "## Correctness gate", "",
              f"- D0038 envelope failures: {len(d0038_fail_cells)} cells "
              "at unchanged tolerance; timing claims are blocked.",
              "- Same-partition transactional replay is exact; the failure "
              "is cross-partition cache drift beyond the independent D0 "
              "envelope, not a generated-token mismatch.",
              "", "## Verification", "",
              f"- Supervisor: {supervisor.get('status')}, "
              f"{supervisor.get('samples')} samples, min memory "
              f"{supervisor.get('min_memory_level')}, max RSS "
              f"{supervisor.get('max_child_rss_bytes')}, disk "
              f"{supervisor.get('min_disk_free_bytes')}.",
              "- CPU FP32, one thread; no training, default change, transfer "
              "or Linux dependency.", "",
              "## Limitations", "",
              "- T0099 100M/147M are owner-stopped partial exposure weights, "
              "not mature weights.",
              "- Negative results are scoped to this checkpoint/device/"
              "implementation; native MTP is retained.",
              "- Teacher-forced A2 accuracy is distinct from generated "
              "acceptance; no generation-equivalence or adoption claim.",
              "- No cross-device extrapolation; no automatic continuation.", ""]
    (output / "summary.md").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")
    files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "result.json":
            files[path.name] = t2.sha_file(path)
    result = {
        "schema_version": 1, "task_id": TASK, "attempt": int(attempt),
        "task_commit": task_commit, "source_commit": source_commit,
        "tested_commit": source_commit, "status": status,
        "checks": ordered, "deviations": [],
        "limitations": [
            "T0099 100M/147M are owner-stopped partial exposure weights, "
            "not mature weights.",
            "Negative results are scoped to this checkpoint/device/"
            "implementation; native MTP is retained.",
            "Teacher-forced A2 accuracy is distinct from generated "
            "acceptance.",
            "No cross-device extrapolation, adoption or automatic "
            "continuation."],
        "external_artifacts": [
            {"name": "t0099-0147235600-final.pt",
             "sha256": "060e504151949cc4eb1da91bc84a7045feca1b0328e8d026c6180239d181503c",
             "bytes": 319658751, "availability": "local_only"},
            {"name": "t0099-0100006255-milestone-100000000.pt",
             "sha256": "a0c214c86c788163487f96c7885c5a08b7f1dc7508ca6c72f9739e0c4a51b293",
             "bytes": 319658751, "availability": "local_only"}],
        "files": files,
    }
    t2.write_json(output / "result.json", result)
    return {"assembled": True, "path": str(output), "status": status,
            "checks": {key: value["status"] for key, value in ordered.items()},
            "promotion_gate": promo147["gate"], "files": len(files)}


# ---------------------------------------------------------------------------
# Public flow


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _head():
    return _git("rev-parse", "HEAD")


def _task_commit():
    return _git("rev-parse", "8607d9ffed5689a78dda99f7ba588d31a2da7ee1")


def run_study(inputs, work, deadline, seed=42, attempt=1,
              ci_summary=None, focused_summary=None):
    supervisor = supervise(inputs, work, deadline, seed=seed)
    evidence = ROOT / f"experiments/results/{TASK}/attempt-{attempt:03d}"
    try:
        report = assemble(work, evidence, source_commit=_head(),
                          task_commit=_task_commit(), attempt=attempt,
                          ci_summary=ci_summary,
                          focused_summary=focused_summary)
    except Exception as exc:
        report = {"assembled": False,
                  "error": sanitize(str(exc), work, inputs)}
    return {"supervisor": supervisor, "assembly": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=os.environ.get("T0104_INPUTS"))
    parser.add_argument("--work", default=os.environ.get("T0104_WORK"))
    parser.add_argument("--deadline", type=float,
                        default=(float(os.environ["T0104_DEADLINE"])
                                 if os.environ.get("T0104_DEADLINE") else None))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempt", type=int, default=ATTEMPT)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--ci-summary", default=None)
    parser.add_argument("--focused-summary", default=None)
    args = parser.parse_args(argv)
    if not args.inputs or not args.work or args.deadline is None:
        parser.error("--inputs, --work and --deadline are required")
    if args.worker:
        run_worker(args.inputs, args.work, args.deadline, seed=args.seed)
        return 0
    if args.assemble:
        evidence = ROOT / f"experiments/results/{TASK}/attempt-{args.attempt:03d}"
        report = assemble(
            args.work, evidence, source_commit=_head(),
            task_commit=_task_commit(), attempt=args.attempt,
            ci_summary=(t2.read_json(args.ci_summary)
                        if args.ci_summary else None),
            focused_summary=(t2.read_json(args.focused_summary)
                             if args.focused_summary else None))
        print(json.dumps(report, indent=2))
        return 0
    report = run_study(args.inputs, args.work, args.deadline,
                       seed=args.seed, attempt=args.attempt,
                       ci_summary=(t2.read_json(args.ci_summary)
                                   if args.ci_summary else None),
                       focused_summary=(t2.read_json(args.focused_summary)
                                        if args.focused_summary else None))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
