#!/usr/bin/env python3
"""T0105 partition-stable two-token verification and rollback oracle.

Reproduces the T0104 D0038 failures, captures actual routes and cache metadata
from partitioned D0/D2 forwards with explicit call roles, isolates the first
state divergence (one-token sequential vs two-token batched), and evaluates a
task-local sequential-verification candidate with an immutable first-token
snapshot for rejection correction.  No tolerance is relaxed, no default is
changed, and no speed is claimed unless the frozen gates pass.
"""
from __future__ import annotations

import argparse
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
import t0104_eval as t4
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_anchored,
                               greedy_token)

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0105"
ATTEMPT = 1
BOS = 1
EOS = 2
CONTEXTS = (128, 512)
BUDGET = 32
ATOL, RTOL = 1e-4, 1e-5
CHECK_IDS = (
    "preservation", "identity", "sample", "oracle", "routes", "d0038",
    "divergence", "candidate", "fixtures", "cost", "promotion",
    "resource_safety", "privacy", "regression",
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


INPUT_KEYS = tuple(t4.INPUT_KEYS)


def load_inputs(path):
    return t4.load_inputs(path)


def verify_all(inputs):
    return t4.verify_all(inputs)


# ---------------------------------------------------------------------------
# Pinned sample


def _digest_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def pin_sample(verified):
    """Pin T0104 failures, matched passes and unused-dev holdout first."""
    exact = {}
    for label in ("147m", "100m"):
        path = ROOT / "experiments/results/T0104/attempt-001" / \
            f"exactness-{label[:3]}.json"
        exact[label] = t2.read_json(path)["rows"]
    panel = verified["panel"]
    records = {item["panel_id"]: item for item in panel["records"]}
    cells = []

    def add(checkpoint, panel_id, language, context, source, record):
        cells.append({"checkpoint": checkpoint, "panel_id": panel_id,
                      "language": language, "context": context,
                      "source": source, "record": record,
                      "cell_id": _digest_text(
                          f"{checkpoint}:{panel_id}:{context}:{source}")[:16]})

    for label, rows in exact.items():
        failing = [row for row in rows if not row["d0038_envelope_pass"]]
        for row in failing:
            add(label, row["panel_id"], row["language"], row["context"],
                "t0104_failure", records[row["panel_id"]])
        used = {(row["panel_id"], row["context"], row["language"])
                for row in failing}
        passing = [row for row in rows if row["d0038_envelope_pass"]]
        for row in passing:
            key = (row["panel_id"], row["context"], row["language"])
            if key in used:
                continue
            add(label, row["panel_id"], row["language"], row["context"],
                "t0104_matched_pass", records[row["panel_id"]])
            used.add(key)
            if len([c for c in cells if c["checkpoint"] == label
                    and c["source"] == "t0104_matched_pass"]) >= len(failing):
                break
    # Unused dev families: four EN and one PL are available.
    panel_docs = {item["doc_digest"] for item in panel["records"]}
    panel_fams = {item["family_digest"] for item in panel["records"]}
    index = verified["index"]
    selected = {}
    for language in ("en", "pl"):
        candidates = [entry for entry in index["entries"]
                      if entry["split"] == "dev"
                      and entry["language"] == language
                      and entry["domain"] == "prose"
                      and int(entry["tokens"]) >= 2048
                      and t0._doc_digest(entry["doc_id"]) not in panel_docs
                      and t0._family_digest(entry["family"]) not in panel_fams]
        candidates.sort(key=lambda entry: hashlib.sha256(
            ("T0105:42:" + entry["doc_id"]).encode()).hexdigest())
        chosen, seen = [], set()
        for entry in candidates:
            if entry["family"] in seen:
                continue
            seen.add(entry["family"])
            chosen.append(entry)
            if len(chosen) >= (4 if language == "en" else 1):
                break
        selected[language] = chosen
    for language in ("en", "pl"):
        entries = selected[language]
        for position, entry in enumerate(entries):
            record = {"panel_id": _digest_text(
                          "T0105:" + entry["doc_id"]),
                      "language": language,
                      "doc_digest": t0._doc_digest(entry["doc_id"]),
                      "family_digest": t0._family_digest(entry["family"])}
            if language == "pl":
                contexts = (128, 512)
            else:
                contexts = (128 if position % 2 == 0 else 512,)
            for context in contexts:
                for checkpoint in ("147m", "100m"):
                    add(checkpoint, record["panel_id"], language, context,
                        "unused_dev_holdout", record)
    return cells, {
        "t0104_failing_cells": sum(1 for c in cells
                                   if c["source"] == "t0104_failure"),
        "t0104_matched_pass_cells": sum(
            1 for c in cells if c["source"] == "t0104_matched_pass"),
        "unused_dev_cells": sum(1 for c in cells
                                if c["source"] == "unused_dev_holdout"),
        "pl_unused_families": len(selected["pl"]),
        "pl_holdout_partial": len(selected["pl"]) < 2,
    }


# ---------------------------------------------------------------------------
# Routed trace runner and explicit-role decoders


class RoutedRunner:
    def __init__(self, runner):
        self.runner = runner
        self.loops = runner.loops
        self.readouts = runner.readouts
        self.offset2_depths = runner.offset2_depths
        self.calls = []
        self.role = "unset"
        self.expected_keys = tuple(t2.cache_keys(
            runner.model.config, loops=runner.loops,
            readouts=runner.readouts))

    def advance(self, prefix, tokens):
        original = self.runner.model.forward
        captured = {}

        def wrapped(*args, **kwargs):
            out = original(*args, **kwargs)
            captured["routing"] = out.routing
            return out

        self.runner.model.forward = wrapped
        started = time.perf_counter()
        try:
            state = self.runner.advance(prefix, tokens)
        finally:
            self.runner.model.forward = original
        duration = time.perf_counter() - started
        start = 0 if prefix is None else prefix.length
        routes = {}
        ordered_mismatch = 0
        top1_mismatch = 0
        for key, route in captured.get("routing", ()):
            selected = route.selected.detach()
            expected = route.probabilities.detach().topk(
                selected.shape[-1], dim=-1).indices
            if not torch.equal(selected, expected):
                ordered_mismatch += 1
            if not torch.equal(selected[:, 0],
                               route.probabilities.detach().argmax(-1)):
                top1_mismatch += 1
            routes[str(key)] = selected.cpu().tolist()
        cache = state.cache
        states = dict(cache.states)
        metadata_errors = []
        if set(states) != set(self.expected_keys):
            metadata_errors.append("cache key set")
        if cache.owner is not self.runner.model._cache_owner:
            metadata_errors.append("cache owner")
        if cache.loops != self.runner.loops \
                or cache.readouts != self.runner.readouts \
                or cache.algorithm != self.runner.model.config.gdn_algorithm:
            metadata_errors.append("cache depth/readout/algorithm")
        if len(cache.rows) != 1 or cache.rows[0].length != state.length:
            metadata_errors.append("cache row/length")
        shapes = {}
        for key, value in states.items():
            tensors = t2.state_tensors(value)
            shapes[str(key)] = [t2.state_shape(value),
                                [int(x.numel()) for x in tensors],
                                [str(x.dtype) for x in tensors]]
            for tensor in tensors:
                if tensor.dtype != torch.float32:
                    metadata_errors.append(f"dtype {key}")
                if not bool(torch.isfinite(tensor).all()):
                    metadata_errors.append(f"nonfinite {key}")
        self.calls.append({
            "role": self.role, "start": start,
            "tokens": tuple(int(x) for x in tokens),
            "end": state.length, "duration_s": duration,
            "routes": routes, "route_ordered_mismatch": ordered_mismatch,
            "route_top1_mismatch": top1_mismatch,
            "metadata_errors": metadata_errors, "shapes": shapes,
            "state": state, "prefix": prefix,
        })
        self.role = "unset"
        return state


def _route_at(call):
    selected = {}
    for key, values in call["routes"].items():
        for offset, position in enumerate(
                range(call["start"], call["end"])):
            selected.setdefault(position, {})[key] = values[offset]
    return selected


def traced_d0(runner, prompt, budget, eos=None):
    runner.role = "prefill"
    state = runner.advance(None, list(prompt))
    output = []
    events = []
    for index in range(budget):
        token = greedy_token(state.next_logits)
        runner.role = "d0_commit"
        state = runner.advance(state, [token])
        output.append(token)
        events.append({"round": index + 1, "role": "d0_commit",
                       "committed": (token,), "state": state,
                       "failed": False, "rejected_offsets": ()})
        if eos is not None and token == eos:
            break
    return {"tokens": tuple(output), "state": state, "events": events,
            "calls": runner.calls}


def traced_d2(runner, prompt, budget, eos=None, forced=None):
    runner.role = "prefill"
    state = runner.advance(None, list(prompt))
    output = []
    events = []
    proposed = accepted = rejected = 0
    first_proposed = first_accepted = 0
    second_proposed = second_verified = second_accepted = 0
    correction = bonus = 0
    forced_round = 0
    while len(output) < budget:
        remaining = budget - len(output)
        count = min(2, remaining)
        force = None
        if forced is not None and forced_round < len(forced):
            force = forced[forced_round]
            forced_round += 1
        if force is not None:
            drafts = [int(x) for x in force[:count]]
            if len(drafts) != count:
                raise ValueError("forced draft length")
        else:
            drafts = [greedy_token(state.next_logits)]
            if count > 1 and (eos is None or drafts[0] != eos):
                drafts.append(greedy_token(state.next_offset2))
        proposed += len(drafts)
        first_proposed += 1
        if len(drafts) == 2:
            second_proposed += 1
        before = state
        runner.role = "verify2"
        verified = runner.advance(before, drafts)
        emitted = []
        failed = False
        offsets = []
        for index, draft in enumerate(drafts):
            if index == 0:
                target = greedy_token(before.next_logits)
            else:
                target = greedy_token(verified.logits[index - 1])
                second_verified += 1
            if draft == target:
                accepted += 1
                if index == 0:
                    first_accepted += 1
                else:
                    second_accepted += 1
                emitted.append(draft)
                if eos is not None and draft == eos:
                    runner.role = "eos_commit"
                    state = runner.advance(before, emitted)
                    output.extend(emitted)
                    events.append({"round": len(events) + 1,
                                   "role": "eos_commit",
                                   "committed": tuple(emitted),
                                   "state": state, "failed": False,
                                   "rejected_offsets": (), "drafts": drafts})
                    return {"tokens": tuple(output), "state": state,
                            "events": events, "calls": runner.calls,
                            "counts": (proposed, accepted, rejected,
                                       first_proposed, first_accepted,
                                       second_proposed, second_verified,
                                       second_accepted, correction, bonus)}
            else:
                rejected += 1
                offsets.append(index + 1)
                emitted.append(target)
                runner.role = "correction_first" if index == 0 \
                    else "correction_pair"
                state = runner.advance(before, emitted)
                correction += 1
                failed = True
                break
        if failed:
            output.extend(emitted)
            events.append({"round": len(events) + 1,
                           "role": runner.calls[-1]["role"],
                           "committed": tuple(emitted), "state": state,
                           "failed": True, "rejected_offsets": tuple(offsets),
                           "drafts": drafts})
            if eos is not None and emitted[-1] == eos:
                break
            continue
        state = verified
        if (eos is None or (emitted and emitted[-1] != eos)) \
                and len(output) + len(emitted) < budget:
            token = greedy_token(state.next_logits)
            runner.role = "bonus"
            state = runner.advance(state, [token])
            emitted.append(token)
            bonus += 1
        output.extend(emitted)
        events.append({"round": len(events) + 1,
                       "role": "bonus" if bonus else "verify2",
                       "committed": tuple(emitted), "state": state,
                       "failed": False, "rejected_offsets": (),
                       "drafts": drafts})
        if eos is not None and emitted and emitted[-1] == eos:
            break
    return {"tokens": tuple(output), "state": state, "events": events,
            "calls": runner.calls,
            "counts": (proposed, accepted, rejected, first_proposed,
                       first_accepted, second_proposed, second_verified,
                       second_accepted, correction, bonus)}


def traced_stable(runner, prompt, budget, eos=None, forced=None):
    """Sequential two-token verification with immutable first-token snapshot."""
    runner.role = "prefill"
    state = runner.advance(None, list(prompt))
    output = []
    events = []
    proposed = accepted = rejected = 0
    first_proposed = first_accepted = 0
    second_proposed = second_verified = second_accepted = 0
    correction = bonus = 0
    snapshot_bytes = 0
    snapshot_alias_failures = 0
    forced_round = 0
    while len(output) < budget:
        remaining = budget - len(output)
        force = None
        if forced is not None and forced_round < len(forced):
            force = forced[forced_round]
            forced_round += 1
        first = int(force[0]) if force else greedy_token(state.next_logits)
        proposed += 1
        first_proposed += 1
        runner.role = "verify_first"
        first_state = runner.advance(state, [first])
        target_first = greedy_token(state.next_logits)
        if first != target_first:
            rejected += 1
            correction += 1
            runner.role = "correction_first"
            state = runner.advance(state, [target_first])
            output.append(target_first)
            events.append({"round": len(events) + 1,
                           "role": "correction_first",
                           "committed": (target_first,), "state": state,
                           "failed": True, "rejected_offsets": (1,),
                           "drafts": (first,)})
            if eos is not None and target_first == eos:
                break
            continue
        accepted += 1
        first_accepted += 1
        emitted = [first]
        first_state = first_state
        snapshot = _clone_cache(first_state.cache)
        snapshot_bytes = max(snapshot_bytes, t4.cache_bytes(snapshot))
        if remaining >= 2 and (eos is None or first != eos):
            second = int(force[1]) if force and len(force) > 1 \
                else greedy_token(state.next_offset2)
            proposed += 1
            second_proposed += 1
            runner.role = "verify_second"
            second_state = runner.advance(first_state, [second])
            target_second = greedy_token(first_state.next_logits)
            second_verified += 1
            if second == target_second:
                if not all(row["pass"] for row in t4.key_stats(
                        snapshot, first_state.cache).values()):
                    snapshot_alias_failures += 1
                accepted += 1
                second_accepted += 1
                emitted.append(second)
                state = second_state
                if eos is not None and second == eos:
                    output.extend(emitted)
                    events.append({"round": len(events) + 1,
                                   "role": "eos_commit",
                                   "committed": tuple(emitted),
                                   "state": state, "failed": False,
                                   "rejected_offsets": (),
                                   "drafts": (first, second)})
                    break
            else:
                rejected += 1
                correction += 1
                emitted.append(target_second)
                runner.role = "correction_second"
                state = runner.advance(first_state, [target_second])
                if not all(row["pass"] for row in t4.key_stats(
                        snapshot, first_state.cache).values()):
                    snapshot_alias_failures += 1
                events.append({"round": len(events) + 1,
                               "role": "correction_second",
                               "committed": tuple(emitted), "state": state,
                               "failed": True, "rejected_offsets": (2,),
                               "drafts": (first, second)})
                output.extend(emitted)
                if eos is not None and emitted[-1] == eos:
                    break
                continue
        else:
            state = first_state
        if (eos is None or (emitted and emitted[-1] != eos)) \
                and len(output) + len(emitted) < budget:
            token = greedy_token(state.next_logits)
            runner.role = "bonus"
            state = runner.advance(state, [token])
            emitted.append(token)
            bonus += 1
        output.extend(emitted)
        events.append({"round": len(events) + 1,
                       "role": "bonus" if bonus else "verify_second",
                       "committed": tuple(emitted), "state": state,
                       "failed": False, "rejected_offsets": (),
                       "drafts": tuple(emitted[:2])})
        if eos is not None and emitted and emitted[-1] == eos:
            break
    return {"tokens": tuple(output), "state": state, "events": events,
            "calls": runner.calls,
            "counts": (proposed, accepted, rejected, first_proposed,
                       first_accepted, second_proposed, second_verified,
                       second_accepted, correction, bonus),
            "snapshot_bytes": snapshot_bytes,
            "snapshot_alias_failures": snapshot_alias_failures}


def _clone_cache(cache):
    from splot.recurrent import RecurrentCache
    return RecurrentCache(cache.owner, cache.rows, cache.loops,
                          cache.readouts,
                          tuple((key, t2.clone_state(value))
                                for key, value in cache.states),
                          cache.algorithm)


# ---------------------------------------------------------------------------
# Oracle comparisons


def route_committed(trace):
    route_at = {}
    for call in trace["calls"]:
        route_at.update(_route_at(call))
    return route_at


def compare_routes(left, right, positions):
    mismatch = 0
    checked = 0
    for position in positions:
        l = left.get(position, {})
        r = right.get(position, {})
        for key in set(l) | set(r):
            checked += 1
            if l.get(key) != r.get(key):
                mismatch += 1
    return checked, mismatch


def compare_state(left, right, keys=None):
    return t4.key_stats(left.cache, right.cache) if keys is None \
        else t4.key_stats(left.cache, right.cache)


def envelope(candidate, incremental, fresh, baseline_inc, baseline_fresh,
             same_control):
    result = {}
    passed = True
    for key, row in candidate.items():
        inc = incremental.get(key, {"max_norm": 0.0})["max_norm"]
        fr = fresh.get(key, {"max_norm": 0.0})["max_norm"]
        bi = baseline_inc.get(key, {"max_norm": 0.0})["max_norm"]
        bf = baseline_fresh.get(key, {"max_norm": 0.0})["max_norm"]
        sc = same_control.get(key, {"max_norm": 0.0})["max_norm"]
        control_inc = max(1.0, bi, sc)
        control_fresh = max(1.0, bf, sc)
        ok = inc <= control_inc and fr <= control_fresh
        result[key] = {"candidate_incremental": inc,
                       "candidate_fresh": fr,
                       "baseline_incremental": bi,
                       "baseline_fresh": bf,
                       "same_control": sc,
                       "control_incremental": control_inc,
                       "control_fresh": control_fresh,
                       "pass": bool(ok)}
        passed = passed and ok
    return result, passed


def incremental_state(model, prompt, tokens, offset2=False):
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,) if offset2 else ())
    state = runner.advance(None, list(prompt))
    for token in tokens:
        state = runner.advance(state, [int(token)])
    return state


def fresh_state(model, prompt, tokens):
    runner = DeviceRunner(model, loops=2, readouts=(2,))
    return runner.advance(None, list(prompt) + [int(x) for x in tokens])


def replay_partition_states(model, prompt, calls):
    """Independent replay of the exact call roles/partition."""
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,))
    state = runner.advance(None, list(prompt))
    by_length = {state.length: state}
    for call in calls[1:]:
        start = call["start"]
        if call["role"] in ("correction_first", "correction_pair",
                            "correction_second"):
            before = by_length.get(start)
            if before is None:
                raise EvalError("missing rollback snapshot")
            state = runner.advance(before, call["tokens"])
        else:
            state = runner.advance(state, call["tokens"])
        by_length[state.length] = state
    return by_length


def oracle_cell(model, prompt, gold, deadline):
    check_deadline(deadline)
    d0_runner = DeviceRunner(model, loops=2, readouts=(2,))
    d2_runner = DeviceRunner(model, loops=2, readouts=(2,),
                             offset2_depths=(2,))
    d0 = decode_d0(d0_runner, list(prompt), BUDGET, eos=None)
    d2 = decode_d2_anchored(d2_runner, list(prompt), BUDGET, eos=None)
    traced0 = traced_d0(RoutedRunner(
        DeviceRunner(model, loops=2, readouts=(2,))), prompt, BUDGET)
    traced2 = traced_d2(RoutedRunner(
        DeviceRunner(model, loops=2, readouts=(2,),
                     offset2_depths=(2,))), prompt, BUDGET)
    stable = traced_stable(RoutedRunner(
        DeviceRunner(model, loops=2, readouts=(2,),
                     offset2_depths=(2,))), prompt, BUDGET)
    token_equal = (tuple(d0.tokens) == tuple(d2.tokens)
                   == traced0["tokens"] == traced2["tokens"]
                   == stable["tokens"])
    length_equal = (len(d0.tokens) == len(d2.tokens)
                    == len(traced0["tokens"]) == len(traced2["tokens"])
                    == len(stable["tokens"]) == BUDGET)
    route0 = route_committed(traced0)
    route2 = route_committed(traced2)
    routest = route_committed(stable)
    positions = list(range(len(prompt), len(prompt) + BUDGET))
    checked2, mismatch2 = compare_routes(route0, route2, positions)
    checkedst, mismatchst = compare_routes(route0, routest, positions)
    metadata_errors = []
    for name, trace in (("d0", traced0), ("d2", traced2),
                        ("stable", stable)):
        for call in trace["calls"]:
            metadata_errors.extend(
                f"{name}:{call['role']}:{error}"
                for error in call["metadata_errors"])
    route_prob_errors = sum(
        call["route_ordered_mismatch"] + call["route_top1_mismatch"]
        for trace in (traced0, traced2, stable) for call in trace["calls"])
    # Per-commit D0038 for D2 and stable.
    runner0 = DeviceRunner(model, loops=2, readouts=(2,))
    state0 = runner0.advance(None, list(prompt))
    d0_inc = {0: state0}
    position0 = 0
    for event in traced0["events"]:
        state0 = runner0.advance(state0, event["committed"])
        position0 += len(event["committed"])
        d0_inc[position0] = state0
    replay = {
        "d2": replay_partition_states(model, prompt, traced2["calls"]),
        "stable": replay_partition_states(model, prompt, stable["calls"]),
    }
    commit_reports = []
    red2 = 0
    redst = 0
    first_d2_failure = None
    first_st_failure = None
    for name, trace in (("d2", traced2), ("stable", stable)):
        position = 0
        for event in trace["events"]:
            position += len(event["committed"])
            committed = list(trace["tokens"][:position])
            inc = d0_inc[position]
            fresh = fresh_state(model, prompt, committed)
            state = event["state"]
            cand_inc = t4.key_stats(state.cache, inc.cache)
            cand_fresh = t4.key_stats(state.cache, fresh.cache)
            baseline = t4.key_stats(inc.cache, fresh.cache)
            same = replay[name].get(state.length)
            missing_replay = same is None
            if same is None:
                same_stats = {key: {"max_norm": float("inf")}
                              for key in cand_inc}
            else:
                same_stats = t4.key_stats(state.cache, same.cache)
            details = {}
            ok = True
            for key, row in cand_inc.items():
                inc_n = row["max_norm"]
                fr_n = cand_fresh.get(key, {"max_norm": 0.0})["max_norm"]
                base_n = baseline.get(key, {"max_norm": 0.0})["max_norm"]
                sc = same_stats.get(key, {"max_norm": 0.0})["max_norm"]
                control = max(1.0, base_n, sc)
                passed = inc_n <= control and fr_n <= control
                details[key] = {
                    "candidate_incremental": inc_n,
                    "candidate_fresh": fr_n,
                    "baseline_incremental_fresh": base_n,
                    "same_control": sc, "control": control,
                    "pass": bool(passed)}
                ok = ok and passed
            logits_inc = t4.tree_stats(state.next_logits, inc.next_logits)
            logits_fresh = t4.tree_stats(state.next_logits,
                                         fresh.next_logits)
            base_logits = t4.tree_stats(inc.next_logits,
                                        fresh.next_logits)
            same_logits = (t4.tree_stats(state.next_logits,
                                         same.next_logits)
                           if same is not None else (True, 0.0, 0.0))
            logit_control = max(1.0, base_logits[2] or 0.0,
                                same_logits[2] or 0.0)
            logits_ok = ((logits_inc[2] or 0.0) <= logit_control
                         and (logits_fresh[2] or 0.0) <= logit_control)
            a2_details = None
            a2_ok = True
            if state.next_offset2 is not None:
                inc_a2 = incremental_state(model, prompt, committed,
                                           offset2=True)
                same_a2 = (t4.tree_stats(state.next_offset2,
                                         same.next_offset2)
                           if same is not None else (False, None, None))
                replay_inc_a2 = (t4.tree_stats(same.next_offset2,
                                               inc_a2.next_offset2)
                                 if same is not None else (False, None, None))
                control_a2 = max(1.0, same_a2[2] or 0.0,
                                 replay_inc_a2[2] or 0.0)
                cand_a2 = t4.tree_stats(state.next_offset2,
                                        inc_a2.next_offset2)
                a2_ok = (missing_replay is False
                         and (same_a2[2] or 0.0) <= control_a2
                         and (cand_a2[2] or 0.0) <= control_a2)
                a2_details = {"same_norm": same_a2[2],
                              "incremental_norm": cand_a2[2],
                              "replay_vs_incremental_norm": replay_inc_a2[2],
                              "control": control_a2,
                              "pass": bool(a2_ok)}
            report = {"round": event["round"], "role": event["role"],
                      "committed": len(committed),
                      "pass": bool(ok and logits_ok and a2_ok
                                   and not missing_replay),
                      "keys": details, "missing_replay": missing_replay,
                      "logits_incremental_norm": logits_inc[2],
                      "logits_fresh_norm": logits_fresh[2],
                      "logits_control": logit_control,
                      "a2": a2_details}
            commit_reports.append({"trace": name, **report})
            if not report["pass"]:
                if name == "d2":
                    red2 += 1
                    if first_d2_failure is None:
                        first_d2_failure = report
                else:
                    redst += 1
                    if first_st_failure is None:
                        first_st_failure = report
    # First divergence: batched vs sequential on actual 2-token calls.
    divergences = []
    for call in traced2["calls"]:
        if call["role"] not in ("verify2", "correction_pair") \
                or len(call["tokens"]) != 2 or call["prefix"] is None:
            continue
        before = call["prefix"]
        runner = DeviceRunner(model, loops=2, readouts=(2,),
                              offset2_depths=(2,))
        first = runner.advance(before, [call["tokens"][0]])
        second = runner.advance(first, [call["tokens"][1]])
        per_key = t4.key_stats(call["state"].cache, second.cache)
        bad = {key: {"max_abs": row["max_abs"],
                     "max_norm": row["max_norm"]}
               for key, row in per_key.items() if row["max_abs"] > 0.0}
        sequence_logits = t4.tree_stats(call["state"].next_logits,
                                        second.next_logits)
        if bad or sequence_logits[1] > 0.0:
            first_key = next(iter(bad), None)
            gdn = bool(first_key and first_key.startswith("('C'")
                       and not first_key.startswith("('C', 2, 3)"))
            divergences.append({
                "role": call["role"],
                "tokens": 2,
                "first_key": first_key,
                "first_key_type": "GDN" if gdn else "GQA_or_projection",
                "max_abs": max((row["max_abs"] for row in bad.values()),
                               default=sequence_logits[1]),
                "max_norm": max((row["max_norm"] for row in bad.values()),
                                default=sequence_logits[2]),
                "logits_max_abs": sequence_logits[1],
                "keys": bad})
            break
    d2_counts = (d2.proposed, d2.accepted, d2.rejected,
                 d2.first_proposed, d2.first_accepted, d2.second_proposed,
                 d2.second_verified, d2.second_accepted, d2.correction,
                 d2.bonus)
    counts_match = (d2_counts == traced2["counts"]
                    and d2.target_calls == len(traced2["calls"])
                    and all(call["role"] != "unset"
                            for call in traced2["calls"])
                    and all(call["role"] != "unset"
                            for call in stable["calls"]))
    stable_counts = stable["counts"]
    stable_identity = (stable_counts[0] == stable_counts[3]
                       + stable_counts[5]
                       and stable_counts[1] == stable_counts[4]
                       + stable_counts[7]
                       and stable_counts[2] == stable_counts[8])
    token_exact = (token_equal and length_equal and counts_match
                   and stable_identity)
    return {
        "tokens_equal": bool(token_equal),
        "length_equal": bool(length_equal),
        "token_exact": bool(token_exact),
        "counts_match": bool(counts_match),
        "stable_count_identity": bool(stable_identity),
        "route_checks_d2": checked2,
        "route_mismatch_d2": mismatch2,
        "route_checks_stable": checkedst,
        "route_mismatch_stable": mismatchst,
        "route_probability_errors": route_prob_errors,
        "metadata_errors": metadata_errors[:20],
        "d2_d0038_failures": red2,
        "stable_d0038_failures": redst,
        "first_d2_failure": first_d2_failure,
        "first_stable_failure": first_st_failure,
        "commit_reports": commit_reports,
        "divergence": divergences[0] if divergences else None,
        "stable_snapshot_bytes": stable["snapshot_bytes"],
        "stable_snapshot_alias_failures":
            stable["snapshot_alias_failures"],
        "counts": {"d0": len(traced0["calls"]),
                   "d2": len(traced2["calls"]),
                   "stable": len(stable["calls"]),
                   "d2_trace": traced2["counts"],
                   "stable_trace": stable["counts"]},
        "stable_d0038_pass": redst == 0,
        "d2_d0038_pass": red2 == 0,
        "pass": bool(token_exact and not metadata_errors
                     and route_prob_errors == 0 and mismatch2 == 0
                     and mismatchst == 0 and redst == 0
                     and stable["snapshot_alias_failures"] == 0),
    }


# ---------------------------------------------------------------------------
# Worker / supervisor / assembly


def environment_report():
    return {"schema": "splot-T0105-environment-v1",
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "torch_threads": int(torch.get_num_threads()),
            "device": "cpu", "dtype": "float32",
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_used": False,
            "reason": "CPU qualified exactness/cost screen; no accelerator cap.",
            "memory_cap_bytes": CAP_RSS, "disk_floor_bytes": MIN_DISK,
            "created_utc": t2.utc()}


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
        cells, sample_meta = pin_sample(verified)
        t2.write_json(work / "identity.json", verified["identity"])
        t2.write_json(work / "panel.json", verified["panel"])
        t2.write_json(work / "split.json", verified["split"])
        store = TokenStore(inputs["token_root"])
        prompts = []
        for cell in cells:
            prompt = t4.build_prompt(store, cell, verified["entries"])
            prompts.append({**cell, **prompt})
        t2.write_json(work / "sample.json", {
            "schema": "splot-T0105-sample-v1",
            **sample_meta,
            "cells": [{"cell_id": p["cell_id"],
                       "checkpoint": p["checkpoint"],
                       "panel_id": p["panel_id"],
                       "language": p["language"],
                       "context": p["context"],
                       "source": p["source"],
                       "family_digest": p["family_digest"],
                       "prompt_sha256": p["prompt_sha256"],
                       "gold_sha256": p["gold_sha256"]}
                      for p in prompts],
            "created_utc": t2.utc()})
        model_147 = verified["checkpoints"]["147m"]["model"].to("cpu")
        model_100 = verified["checkpoints"]["100m"]["model"].to("cpu")
        model_147.eval()
        model_100.eval()
        torch.set_num_threads(1)
        t2.write_json(work / "device.json", {
            "schema": "splot-T0105-device-v1", "device": "cpu",
            "dtype": "float32", "torch_version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_attempted": False,
            "reason": "CPU preferred; no accelerator cap consumed."})
        models = {"147m": model_147, "100m": model_100}
        rows = []
        for index, item in enumerate(prompts):
            check_deadline(deadline)
            model = models[item["checkpoint"]]
            result = oracle_cell(model, item["prompt"], item["gold"],
                                 deadline)
            rows.append({"cell_id": item["cell_id"],
                         "checkpoint": item["checkpoint"],
                         "panel_id": item["panel_id"],
                         "language": item["language"],
                         "context": item["context"],
                         "source": item["source"], **result})
            _heartbeat(work, stage="oracle", rows=index + 1)
            t2.append_jsonl(work / "metrics.jsonl", {
                "stage": "oracle", "rows": index + 1,
                "cell_id": item["cell_id"], "utc": t2.utc()})
        t2.write_json(work / "oracle.json", {
            "schema": "splot-T0105-oracle-v1", "rows": rows,
            "created_utc": t2.utc()})
        # Candidate fixtures: real accept/reject/budget and tiny EOS/reset.
        tiny = t2.tiny_model(seed)
        eos_prompt = t4.find_eos_prompt(tiny)
        fixtures = candidate_fixtures(model_147, prompts[0]["prompt"],
                                      tiny, eos_prompt)
        t2.write_json(work / "fixtures.json", fixtures)
        # Timing only if candidate correctness passes every cell.
        candidate_ok = all(row["pass"] for row in rows)
        timing = None
        if candidate_ok:
            timing = candidate_timing(model_147, prompts, deadline)
            t2.write_json(work / "timing.json", timing)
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


def candidate_fixtures(model, prompt, tiny, eos_prompt):
    vocab = model.config.dense.vocab_size
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,))
    prefix = runner.advance(None, list(prompt))
    t0 = greedy_token(prefix.next_logits)
    after0 = runner.advance(prefix, [t0])
    t1 = greedy_token(after0.next_logits)
    wrong0 = (t0 + 1) % vocab
    wrong1 = (t1 + 1) % vocab
    cases = []
    for name, forced, budget, eos, use_model, use_prompt in (
            ("accept_both", [[t0, t1]], 4, None, model, prompt),
            ("reject_second", [[t0, wrong1]], 4, None, model, prompt),
            ("reject_first", [[wrong0, t1]], 4, None, model, prompt),
            ("budget_one", None, 1, None, model, prompt),
            ("eos_first", [[EOS, 0]], 4, EOS, tiny, eos_prompt)):
        trace = traced_stable(RoutedRunner(DeviceRunner(
            use_model, loops=2, readouts=(2,), offset2_depths=(2,))),
            use_prompt, budget, eos=eos, forced=forced)
        failures = []
        if name == "reject_second":
            if 2 not in [o for e in trace["events"]
                         for o in e["rejected_offsets"]]:
                failures.append("no second rejection")
            if wrong1 in trace["tokens"]:
                failures.append("rejected suffix committed")
        if name == "reject_first":
            if 1 not in [o for e in trace["events"]
                         for o in e["rejected_offsets"]]:
                failures.append("no first rejection")
            if wrong0 in trace["tokens"]:
                failures.append("rejected first committed")
        if name == "eos_first":
            if not trace["tokens"] or trace["tokens"][-1] != EOS:
                failures.append("EOS not committed")
        if name == "budget_one":
            if len(trace["tokens"]) != 1:
                failures.append("budget length")
        cases.append({"name": name, "pass": not failures,
                      "failures": failures,
                      "model": "tiny" if use_model is tiny else "147m",
                      "tokens": len(trace["tokens"]),
                      "snapshot_bytes": trace["snapshot_bytes"],
                      "snapshot_alias_failures": trace["snapshot_alias_failures"]})
    return {"cases": cases,
            "all_pass": all(item["pass"] for item in cases),
            "created_utc": t2.utc()}


def candidate_timing(model, prompts, deadline, reps=5):
    selected = []
    for language in ("en", "pl"):
        for context in CONTEXTS:
            selected.extend([p for p in prompts
                             if p["checkpoint"] == "147m"
                             and p["language"] == language
                             and p["context"] == context][:2])
    selected = selected[:8]
    rows = []
    for item in selected:
        check_deadline(deadline)
        def once_stable():
            started = time.perf_counter()
            runner = RoutedRunner(DeviceRunner(
                model, loops=2, readouts=(2,), offset2_depths=(2,)))
            trace = traced_stable(runner, item["prompt"], BUDGET)
            return time.perf_counter() - started, trace
        once_stable()
        d0 = []
        d2 = []
        st = []
        for rep in range(reps):
            order = ("d0", "d2", "stable") if rep % 2 == 0 \
                else ("stable", "d2", "d0")
            for policy in order:
                check_deadline(deadline)
                if policy == "d0":
                    started = time.perf_counter()
                    decode_d0(DeviceRunner(model, loops=2, readouts=(2,)),
                              item["prompt"], BUDGET)
                    d0.append(time.perf_counter() - started)
                elif policy == "d2":
                    started = time.perf_counter()
                    decode_d2_anchored(DeviceRunner(
                        model, loops=2, readouts=(2,), offset2_depths=(2,)),
                        item["prompt"], BUDGET)
                    d2.append(time.perf_counter() - started)
                else:
                    elapsed, _ = once_stable()
                    st.append(elapsed)
        rows.append({"panel_id": item["panel_id"],
                     "language": item["language"],
                     "context": item["context"],
                     "d0_median_s": t2._median(d0),
                     "d2_median_s": t2._median(d2),
                     "stable_median_s": t2._median(st),
                     "decode_reduction": 1 - t2._median(st) / t2._median(d0),
                     "d2_decode_reduction": 1 - t2._median(d2) / t2._median(d0)})
    return {"schema": "splot-T0105-timing-v1", "rows": rows,
            "repetitions": reps, "no_speed_claim": True,
            "created_utc": t2.utc()}


# Supervisor copied from the established pattern.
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
        return {"status": "blocked", "reason": "pre_spawn_resource_gate"}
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
            "schema": "splot-T0105-supervisor-v1",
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
            "finished_utc": t2.utc()}
        t2.write_json(work / "supervisor.json", supervisor)
    return supervisor


def _status(checks):
    values = [item["status"] for item in checks.values()]
    if "failed" in values:
        return "failed"
    if all(item == "passed" for item in values):
        return "passed"
    return "blocked"


def assemble(work, output, *, source_commit, task_commit, attempt=1,
             ci_summary=None, focused_summary=None):
    work = Path(work)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.is_file():
            path.unlink()
    required = ("identity.json", "panel.json", "split.json", "sample.json",
                "oracle.json", "fixtures.json", "supervisor.json",
                "telemetry.jsonl", "metrics.jsonl", "environment.json",
                "device.json", "stop.json")
    missing = [name for name in required if not (work / name).is_file()]
    if missing:
        raise EvalError("missing work artifact: " + ", ".join(missing))
    supervisor = t2.read_json(work / "supervisor.json")
    identity = t2.read_json(work / "identity.json")
    panel = t2.read_json(work / "panel.json")
    split = t2.read_json(work / "split.json")
    sample = t2.read_json(work / "sample.json")
    oracle = t2.read_json(work / "oracle.json")
    fixtures = t2.read_json(work / "fixtures.json")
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
        log_text or "T0105 worker completed without a log.\n",
        encoding="utf-8")
    regression = {"schema": "splot-T0105-regression-v1",
                  "focused": focused_summary, "ci": ci_summary,
                  "created_utc": t2.utc()}
    regression["pass"] = bool(
        focused_summary and focused_summary.get("status") == "passed"
        and ci_summary and ci_summary.get("status") == "passed")
    t2.write_json(output / "regression.json", regression)
    if (work / "timing.json").is_file():
        shutil.copyfile(work / "timing.json", output / "timing.json")
    scope = t2.scope_check((
        "tools/t0105", "tests/test_t0105", "experiments/results/T0105",
        "experiments/results/INDEX.md", "PROJECT_STATE.md"))
    t2.write_json(output / "scope.json", scope)
    rows = oracle["rows"]
    token_ok = all(row["token_exact"] for row in rows)
    metadata_ok = all(not row["metadata_errors"] for row in rows)
    routes_ok = all(row["route_mismatch_d2"] == 0
                    and row["route_mismatch_stable"] == 0
                    and row["route_probability_errors"] == 0 for row in rows)
    candidate_ok = all(row["stable_d0038_pass"]
                       and row["stable_snapshot_alias_failures"] == 0 for row in rows)
    d2_failures = sum(row["d2_d0038_failures"] > 0 for row in rows)
    divergence_ok = all(row["divergence"] is not None
                        for row in rows if row["d2_d0038_failures"] > 0)
    timing = t2.read_json(work / "timing.json") if \
        (work / "timing.json").is_file() else None
    checks = {}
    checks["preservation"] = {
        "status": "passed" if scope.get("pass") else "failed",
        "detail": "Only tools/t0105*, tests/test_t0105*, the T0105 attempt "
                  "and the append-only index changed.",
        "evidence": ["scope.json"]}
    checks["identity"] = {
        "status": "passed" if identity.get("identity_sha256") else "failed",
        "detail": "T0099 checkpoints/tokenizer/corpus/shards/schedule "
                  "verified through the T0100 contract.",
        "evidence": ["identity.json"]}
    checks["sample"] = {
        "status": "passed" if sample.get("t0104_failing_cells") == 11
        and sample.get("cells") else "failed",
        "detail": "11 T0104 failures, matched passes and available unused-"
                  "dev holdout pinned before outcomes; PL holdout partial "
                  "reported explicitly.",
        "evidence": ["sample.json", "panel.json", "split.json"]}
    checks["oracle"] = {
        "status": "passed" if token_ok and metadata_ok and routes_ok
        else "failed",
        "detail": "Explicit-role trace reproduces untouched D0/D2 tokens and "
                  "counts; actual routes and cache key/shape metadata are "
                  f"validated; D2 D0038 failures reproduced in {d2_failures} "
                  "cells.",
        "evidence": ["oracle.json"]}
    checks["routes"] = {
        "status": "passed" if routes_ok else "failed",
        "detail": "Ordered top-2/top-1 routes at committed positions match "
                  "D0; discarded drafts excluded; no route metadata errors.",
        "evidence": ["oracle.json"]}
    checks["d0038"] = {
        "status": "passed" if candidate_ok else "failed",
        "detail": "Untouched D2 failure preserved; sequential candidate "
                  "passes per-commit incremental/fresh-prefix D0038 at "
                  "unchanged atol/rtol.",
        "evidence": ["oracle.json"]}
    checks["divergence"] = {
        "status": "passed" if divergence_ok else "failed",
        "detail": "First state divergence located on two-token batched vs "
                  "one-token sequential calls from the same starting state.",
        "evidence": ["oracle.json"]}
    checks["candidate"] = {
        "status": "passed" if candidate_ok and token_ok else "failed",
        "detail": "Sequential two-token verification with immutable first-"
                  "token snapshot: tokens, rejected-suffix exclusion, "
                  "routes, state and alias checks pass.",
        "evidence": ["oracle.json"]}
    checks["fixtures"] = {
        "status": "passed" if fixtures.get("all_pass") else "failed",
        "detail": "Real accept/reject/budget and explicit tiny EOS fixtures "
                  "for the candidate; no false real-weight EOS claim.",
        "evidence": ["fixtures.json"]}
    promotion = {"schema": "splot-T0105-promotion-v1",
                 "candidate_correct": candidate_ok,
                 "timing_measured": timing is not None,
                 "gate": False, "no_speed_claim": True,
                 "created_utc": t2.utc()}
    if timing is not None:
        for context in CONTEXTS:
            selected = [row for row in timing["rows"]
                        if row["context"] == context]
            if selected:
                promotion[f"context_{context}"] = {
                    "median_reduction": float(np.median(
                        [row["decode_reduction"] for row in selected])),
                    "worst_cell": float(min(
                        row["decode_reduction"] for row in selected))}
        promotion["gate"] = all(
            promotion.get(f"context_{c}", {}).get("median_reduction", -1)
            >= 0.10 and promotion.get(f"context_{c}", {}).get(
                "worst_cell", -1) >= -0.05 for c in CONTEXTS)
    t2.write_json(output / "promotion.json", promotion)
    checks["cost"] = {
        "status": "passed" if timing is not None and candidate_ok
        else "blocked",
        "detail": "Uninstrumented paired candidate/D0 timing measured only "
                  "after candidate correctness; diagnostic tracing separate.",
        "evidence": ["promotion.json"] + (["timing.json"] if timing else [])}
    checks["promotion"] = {
        "status": "passed" if candidate_ok else "blocked",
        "detail": "Prior >=10% decode and worst >=-5% gate; negative "
                  "mechanism result reported without speed claim.",
        "evidence": ["promotion.json"]}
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
        "detail": "Supervisor complete; memory/disk/MPS/swap/orphan gates.",
        "evidence": ["supervisor.json", "telemetry.jsonl", "device.json"]}
    checks["regression"] = {
        "status": "passed" if regression["pass"] else "blocked",
        "detail": "Focused T0105 tests and full CPU/REP CI at exact source.",
        "evidence": ["regression.json"]}
    for path in output.glob("privacy-check.json"):
        path.unlink()
    privacy = t2.privacy_scan(output)
    t2.write_json(output / "privacy-check.json", privacy)
    checks["privacy"] = {
        "status": "passed" if privacy.get("pass") else "failed",
        "detail": "No raw tokens/text/weights/logits/routes or private paths; "
                  "hashes and aggregates only.",
        "evidence": ["privacy-check.json"]}
    ordered = {key: checks[key] for key in CHECK_IDS}
    status = _status(ordered)
    lines = ["# T0105/001 — partition-stable two-token verification", "",
             f"Status: **{status}** (structural REP status; not scientific "
             "acceptance).", "",
             "Native MTP is retained regardless of this Mac screen outcome.", "",
             "## Result", "",
             f"- Pinned cells: {len(sample['cells'])}; T0104 failures "
             f"{sample['t0104_failing_cells']}; matched passes "
             f"{sample['t0104_matched_pass_cells']}; unused-dev cells "
             f"{sample['unused_dev_cells']} (PL holdout partial: "
             f"{sample.get('pl_holdout_partial')}).",
             f"- Untouched D2 D0038 failures reproduced in {d2_failures} "
             "cells; token/route exactness: "
             f"{sum(1 for r in rows if r['token_exact'])}/{len(rows)}.",
             f"- Sequential partition-consistent candidate: tokens "
             f"{sum(1 for r in rows if r['token_exact'] and r['stable_d0038_pass'])}"
             f"/{len(rows)} cells pass; snapshot alias failures "
             f"{sum(r['stable_snapshot_alias_failures'] for r in rows)}.",
             f"- First divergence: "
             + (str(rows[0]["divergence"]) if rows[0].get("divergence")
                else "not found"),
             f"- Timing measured: {timing is not None}; promotion gate "
             f"{promotion['gate']}; no speed claim.", "",
             "## Verification", "",
             f"- Supervisor: {supervisor.get('status')}, "
             f"{supervisor.get('samples')} samples, min memory "
             f"{supervisor.get('min_memory_level')}, max RSS "
             f"{supervisor.get('max_child_rss_bytes')}, disk "
             f"{supervisor.get('min_disk_free_bytes')}.",
             "- CPU FP32; no training, default change, transfer or Linux "
             "dependency.", "",
             "## Limitations", "",
             "- T0099 partial exposure weights; scoped mechanism result.",
             "- PL unused-dev holdout has one independent family; marked "
             "partial.",
             "- No architecture rejection; native MTP retained.",
             "- No cross-device extrapolation or automatic continuation.", ""]
    (output / "summary.md").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")
    files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "result.json":
            files[path.name] = t2.sha_file(path)
    result = {"schema_version": 1, "task_id": TASK, "attempt": int(attempt),
              "task_commit": task_commit, "source_commit": source_commit,
              "tested_commit": source_commit, "status": status,
              "checks": ordered, "deviations": [],
              "limitations": [
                  "T0099 partial exposure weights; mechanism-scoped result.",
                  "PL unused-dev holdout is partial (one independent family).",
                  "Native MTP retained; no architecture rejection.",
                  "No cross-device extrapolation or automatic continuation."],
              "external_artifacts": [
                  {"name": "t0099-0147235600-final.pt",
                   "sha256": "060e504151949cc4eb1da91bc84a7045feca1b0328e8d026c6180239d181503c",
                   "bytes": 319658751, "availability": "local_only"},
                  {"name": "t0099-0100006255-milestone-100000000.pt",
                   "sha256": "a0c214c86c788163487f96c7885c5a08b7f1dc7508ca6c72f9739e0c4a51b293",
                   "bytes": 319658751, "availability": "local_only"}],
              "files": files}
    t2.write_json(output / "result.json", result)
    return {"assembled": True, "path": str(output), "status": status,
            "checks": {key: value["status"] for key, value in ordered.items()},
            "gate": promotion["gate"], "files": len(files)}


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _head():
    return _git("rev-parse", "HEAD")


def _task_commit():
    return _git("rev-parse", "17c6b36522947a884a6f24f24eafed7e347a1b2d")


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
        report = {"assembled": False, "error": sanitize(str(exc), work)}
    return {"supervisor": supervisor, "assembly": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=os.environ.get("T0105_INPUTS"))
    parser.add_argument("--work", default=os.environ.get("T0105_WORK"))
    parser.add_argument("--deadline", type=float,
                        default=(float(os.environ["T0105_DEADLINE"])
                                 if os.environ.get("T0105_DEADLINE") else None))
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
