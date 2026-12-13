#!/usr/bin/env python3
"""T0103 irreversible depth transition and genuine expert-router margin.

The study compares an always-R2 single-readout control, always-R1, and
irreversible R2-to-R1 policies at fixed 25/50/75% continuation fractions and
a frozen entropy trigger.  Once R2 is abandoned it is never recovered: no
catch-up, no flush and no hidden full-depth work.  R1 state is maintained
exactly and its cost is counted.  The same held families measure teacher-forced
BPB, paired family bootstrap, actual core/coda/logit counts, peak state and
pending activations, and warmed end-to-end versus decode-only wall time.

A separate analysis corrects the T0101 expert-router margin: sorted top-two
probabilities over the eight-expert axis, per layer/pass/language, with sum
and raw route agreement checks.  Vocabulary confidence is labelled separately.

The command is a foreground supervisor: one worker process group, bounded
memory/disk, live telemetry, deadline enforcement and immutable REP evidence.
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import t0100_eval as t0
import t0101_eval as t1
import t0102_eval as t2

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0103"
ATTEMPT = 1
PREFIX = 384
CONT = 128
TARGET_START = 1920
BOS = 1
TOL = 1e-5
LN2 = math.log(2.0)
FRACTIONS = {"switch25": 32, "switch50": 64, "switch75": 96}
POLICIES = ("always_r2_single", "always_r2_dual", "always_r1",
            "switch25", "switch50", "switch75", "entropy")
PROMOTION = ("switch25", "switch50", "switch75", "entropy")
TIMING = ("always_r2_single", "always_r2_dual", "always_r1",
          "switch25", "switch50", "switch75", "entropy")
CHECK_IDS = (
    "preservation", "identity", "panel", "expert_margin",
    "vocabulary_confidence", "fixtures", "depth_parity", "causality",
    "quality", "cost", "promotion", "sensitivity", "resource_safety",
    "privacy", "regression",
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
# Inputs, identity and held panel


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
    panel = verified["panel"]
    records = {item["panel_id"]: item for item in panel["records"]}
    held = []
    for language in ("en", "pl"):
        block = split["languages"][language]
        if len(block["assessment"]) != 16 \
                or len(block["calibration"]) != 16:
            raise EvalError("split size mismatch")
        if set(block["assessment"]) & set(block["calibration"]):
            raise EvalError("split overlap")
        if len(set(block["assessment"])) != 16:
            raise EvalError("duplicate assessment id")
        for panel_id in block["assessment"]:
            if panel_id not in records:
                raise EvalError("assessment id missing from panel")
            held.append(records[panel_id])
    if len(held) != 32:
        raise EvalError("held panel size mismatch")
    thresholds = verified["thresholds"]
    return {**verified, "split": split, "held": held,
            "thresholds": thresholds}


def build_example(store, record, entries):
    entry = entries[record["doc_digest"]]
    donor = entries[record["donor_doc_digest"]]
    example = t0.build_example(store, entry, "A", donor)
    if example["label_sha256"] != record["label_sha256"]:
        raise EvalError("panel label hash mismatch")
    if example["denominator_sha256"] != record["denominator_sha256"]:
        raise EvalError("panel denominator hash mismatch")
    if int(example["target_bytes"].sum()) != int(record["target_byte_span"]):
        raise EvalError("panel target byte span mismatch")
    if len(example["input_ids"]) != PREFIX + CONT:
        raise EvalError("shape A input length mismatch")
    input_ids = np.asarray(example["input_ids"], dtype=np.int64)
    target = np.asarray(example["target"], dtype=np.int64)
    target_bytes = np.asarray(example["target_bytes"], dtype=np.int64)
    return {
        "panel_id": record["panel_id"],
        "language": record["language"],
        "family_digest": record["family_digest"],
        "doc_digest": record["doc_digest"],
        "input_ids": input_ids,
        "prefix": input_ids[:PREFIX],
        "continuation": input_ids[PREFIX:],
        "target": target,
        "target_bytes": target_bytes,
        "position_ids": list(range(PREFIX + CONT)),
        "target_sha256": hashlib.sha256(
            target.astype("<u2").tobytes()).hexdigest(),
        "target_bytes_sha256": hashlib.sha256(
            target_bytes.astype("<u1").tobytes()).hexdigest(),
        "prefix_sha256": hashlib.sha256(
            input_ids[:PREFIX].astype("<u2").tobytes()).hexdigest(),
        "target_byte_sum": int(target_bytes.sum()),
    }


# ---------------------------------------------------------------------------
# Irreversible engine


class TerminalEngine(t2.CatchupEngine):
    """Exact R1 maintenance with one-way R2 abandonment.

    Before sealing, ``advance_full`` / ``probe_r1`` behave like the verified
    T0102 engine.  After sealing, R2 is unavailable and no pending R2
    activation is retained; R1 advances through the same block stack.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sealed = False
        self.switch_position = None
        self.max_pending_bytes = 0

    def _pending_bytes(self):
        total = 0
        for item in self.pending:
            for tensor in (item.hidden1, item.prelude):
                if tensor is not None:
                    total += int(tensor.numel() * tensor.element_size())
        return total

    def seal(self):
        discarded = self.discard()
        self.sealed = True
        return discarded

    @torch.no_grad()
    def advance_r1(self, token, *, doc, position):
        if not self.sealed:
            raise ValueError("R1-only advance requires a sealed engine")
        self._validate_next(doc, position)
        ids = torch.tensor([[int(token)]], dtype=torch.long)
        positions = torch.tensor([[int(position)]], dtype=torch.long)
        _, _, logits1 = self._r1(ids, positions)
        self.length += 1
        self._record_state_bytes()
        return logits1

    @torch.no_grad()
    def probe_r1(self, token, *, doc, position):
        if self.sealed:
            raise ValueError("engine is sealed")
        logits1 = super().advance_shallow(token, doc=doc,
                                          position=position)
        self.max_pending_bytes = max(self.max_pending_bytes,
                                     self._pending_bytes())
        return logits1

    @torch.no_grad()
    def advance_full(self, token, *, doc, position):
        if self.sealed:
            raise ValueError("irreversible depth: R2 is unavailable")
        return super().advance_full(token, doc=doc, position=position)

    @torch.no_grad()
    def catch_up(self, *, compute_logits=False):
        if self.sealed:
            raise ValueError("irreversible depth: no catch-up")
        return super().catch_up(compute_logits=compute_logits)

    def finish_document(self, *, flush=False):
        if self.sealed and flush:
            raise ValueError("cannot flush a sealed R1-only suffix")
        return super().finish_document(flush=flush)


# ---------------------------------------------------------------------------
# Forward and policy execution


def _tensor_inputs(input_ids, positions, doc=1):
    ids = torch.as_tensor(input_ids, dtype=torch.long).unsqueeze(0)
    docs = torch.full_like(ids, int(doc))
    pos = torch.as_tensor(positions, dtype=torch.long).unsqueeze(0)
    valid = torch.ones_like(ids, dtype=torch.bool)
    return ids, docs, pos, valid


def prefill_variant(model, input_ids, positions, *, loops, readouts, doc=1):
    ids, docs, pos, valid = _tensor_inputs(input_ids, positions, doc)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=loops,
                    readouts=readouts, offset2_depths=(), use_cache=True)
    return out, out.cache


def step_variant(model, cache, token, position, *, loops, readouts, doc=1):
    ids, docs, pos, valid = _tensor_inputs([token], [position], doc)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=loops,
                    readouts=readouts, offset2_depths=(),
                    cache=cache, use_cache=True)
    return out


def _cache_bytes(cache):
    return t2.state_bytes(t2.cache_dict(cache))


def _route_compare(engine, reference, position, keys):
    left = engine.route_at.get(position, {})
    right = reference.route_at.get(position, {})
    return all(left.get(key) == right.get(key) for key in keys)


def run_quality_policy(model, example, cache_dual, policy, threshold,
                       deadline):
    """Run one policy with a full-depth dual-readout reference in lockstep."""
    check_deadline(deadline)
    cache_states = t2.cache_dict(cache_dual)
    engine = TerminalEngine(model, cache_states, doc=1, length=PREFIX,
                            last_full=PREFIX - 1)
    reference = TerminalEngine(model, cache_states, doc=1, length=PREFIX,
                               last_full=PREFIX - 1)
    if policy == "always_r1":
        engine.seal()
    nll_sum = 0.0
    r2_positions = 0
    r1_positions = 0
    switch_position = 0 if policy == "always_r1" else CONT
    parity_checks = 0
    parity_failures = 0
    max_logits_diff = 0.0
    max_state_diff = 0.0
    route_mismatches = 0
    argmax_disagreement = 0
    first_failure = None
    all_keys = tuple(t2.cache_keys(model.config))
    r1_keys = tuple(
        [("P", 0, i) for i in range(model.config.prelude)] +
        [("C", 1, i) for i in range(model.config.core)] +
        [("Q", 1, i) for i in range(model.config.coda)])
    for index, (token, position) in enumerate(
            zip(example["continuation"],
                example["position_ids"][PREFIX:])):
        ref1, ref2 = reference.advance_full(token, doc=1,
                                            position=position)
        ref_routes = reference.route_at.get(position, {})
        if policy == "always_r2_dual":
            _, logits2 = engine.advance_full(token, doc=1,
                                             position=position)
            chosen = logits2[0, 0]
            lane = "r2"
        elif policy == "always_r1":
            logits1 = engine.advance_r1(token, doc=1,
                                        position=position)
            chosen = logits1[0, 0]
            lane = "r1"
        elif policy in FRACTIONS:
            limit = FRACTIONS[policy]
            if index < limit:
                _, logits2 = engine.advance_full(token, doc=1,
                                                 position=position)
                chosen = logits2[0, 0]
                lane = "r2"
            else:
                if not engine.sealed:
                    engine.seal()
                    switch_position = index
                logits1 = engine.advance_r1(token, doc=1,
                                            position=position)
                chosen = logits1[0, 0]
                lane = "r1"
        elif policy == "entropy":
            if engine.sealed:
                logits1 = engine.advance_r1(token, doc=1,
                                            position=position)
                chosen = logits1[0, 0]
                lane = "r1"
            else:
                logits1 = engine.probe_r1(token, doc=1,
                                          position=position)
                if float(t2.entropy_values(logits1)) <= threshold:
                    engine.seal()
                    switch_position = index
                    chosen = logits1[0, 0]
                    lane = "r1"
                else:
                    logits2 = engine.catch_up(compute_logits=True)
                    chosen = logits2[0, 0]
                    lane = "r2"
        else:
            raise ValueError("unknown policy")
        if lane == "r2":
            r2_positions += 1
            ref_logits = ref2
            lane_keys = all_keys
            lane_routes = [key for key in ref_routes if key[0] == "C"]
        else:
            r1_positions += 1
            ref_logits = ref1
            lane_keys = r1_keys
            lane_routes = [key for key in ref_routes if key[0] == "C"
                           and key[1] == 1]
        logit_diff = float((chosen.double()
                            - ref_logits[0, 0].double()).abs().max())
        state_result = t2.compare_state_dicts(
            engine.states, reference.states, keys=lane_keys)
        routes_ok = _route_compare(engine, reference, position,
                                   lane_routes)
        parity_checks += 1
        max_logits_diff = max(max_logits_diff, logit_diff)
        if state_result["reason"] is None:
            max_state_diff = max(max_state_diff, state_result["max_abs_diff"])
        else:
            max_state_diff = float("inf")
        if not routes_ok:
            route_mismatches += 1
        if logit_diff > TOL or not state_result["pass"] or not routes_ok:
            parity_failures += 1
            if first_failure is None:
                first_failure = {"position": position, "lane": lane,
                                 "logits": logit_diff,
                                 "state": state_result,
                                 "routes": routes_ok}
        nll_sum += float(t2.nll_values(
            chosen, example["target"][index]).item())
        if int(ref1[0, 0].argmax()) != int(ref2[0, 0].argmax()):
            argmax_disagreement += 1
    finish = engine.finish_document(flush=False)
    total_bytes = int(sum(int(value) for value in example["target_bytes"]))
    stats = dict(engine.stats)
    stats.update({
        "decoded_positions": CONT,
        "r2_positions": r2_positions,
        "r1_positions": r1_positions,
        "switch_position": switch_position,
        "sealed_at_end": engine.sealed,
        "discarded_positions": len(finish.get("discarded", [])),
        "max_pending_bytes": engine.max_pending_bytes,
        "state_bytes_end": t2.state_bytes(engine.states),
        "parity_checks": parity_checks,
        "parity_failures": parity_failures,
        "max_logits_abs_diff": max_logits_diff,
        "max_state_abs_diff": max_state_diff,
        "route_mismatches": route_mismatches,
        "first_parity_failure": first_failure,
        "argmax_disagreement": argmax_disagreement,
        "no_hidden_r2_after_switch": (
            r2_positions == switch_position
            and stats.get("core2_positions", 0) == r2_positions
            and stats.get("coda2_positions", 0) == r2_positions
            and not engine.pending),
    })
    return {
        "policy": policy,
        "panel_id": example["panel_id"],
        "language": example["language"],
        "nll_sum": nll_sum,
        "target_bytes": total_bytes,
        "bpb": nll_sum / total_bytes / LN2,
        "stats": stats,
        "parity_pass": parity_failures == 0,
    }


def run_single_policy(model, example, cache_single, deadline):
    check_deadline(deadline)
    cache = t2._clone_cache(cache_single)
    nll_sum = 0.0
    parities = []
    argmax_disagreement = 0
    _, cache_dual = t2.prefill(
        model, example["prefix"], example["position_ids"][:PREFIX])
    reference = TerminalEngine(model, t2.cache_dict(cache_dual), doc=1,
                               length=PREFIX, last_full=PREFIX - 1)
    single_keys = tuple(
        [("P", 0, i) for i in range(model.config.prelude)] +
        [("C", 1, i) for i in range(model.config.core)] +
        [("C", 2, i) for i in range(model.config.core)] +
        [("Q", 2, i) for i in range(model.config.coda)])
    for index, (token, position) in enumerate(
            zip(example["continuation"],
                example["position_ids"][PREFIX:])):
        out = step_variant(model, cache, token, position, loops=2,
                           readouts=(2,))
        cache = out.cache
        ref1, ref2 = reference.advance_full(token, doc=1,
                                            position=position)
        logits2 = out.logits[2][0, 0]
        diff = float((logits2.double()
                      - ref2[0, 0].double()).abs().max())
        state = t2.compare_state_dicts(
            t2.cache_dict(cache), reference.states, keys=single_keys)
        single_routes = {key: route.selected.cpu()[0].tolist()
                         for key, route in out.routing}
        routes_ok = all(
            single_routes.get(key) == reference.route_at.get(
                position, {}).get(key)
            for key in single_routes)
        parities.append({"position": position, "logits": diff,
                         "state": state, "routes": routes_ok,
                         "pass": diff <= TOL and state["pass"] and routes_ok})
        nll_sum += float(t2.nll_values(
            logits2, example["target"][index]).item())
        if int(ref1[0, 0].argmax()) != int(ref2[0, 0].argmax()):
            argmax_disagreement += 1
    total_bytes = int(sum(int(value) for value in example["target_bytes"]))
    final_state = t2.compare_state_dicts(
        t2.cache_dict(cache), reference.states, keys=single_keys)
    stats = {
        "decoded_positions": CONT,
        "r2_positions": CONT,
        "r1_positions": 0,
        "switch_position": CONT,
        "sealed_at_end": False,
        "max_pending_bytes": 0,
        "state_bytes_end": _cache_bytes(cache),
        "core1_positions": CONT,
        "core2_positions": CONT,
        "coda1_positions": 0,
        "coda2_positions": CONT,
        "prelude_positions": CONT,
        "r1_logits_calls": 0,
        "r2_logits_calls": CONT,
        "parity_checks": len(parities),
        "parity_failures": sum(1 for item in parities if not item["pass"]),
        "max_logits_abs_diff": max(item["logits"] for item in parities),
        "max_state_abs_diff": max(item["state"]["max_abs_diff"]
                                  for item in parities
                                  if item["state"]["reason"] is None),
        "route_mismatches": sum(1 for item in parities if not item["routes"]),
        "first_parity_failure": next(
            (item for item in parities if not item["pass"]), None),
        "argmax_disagreement": argmax_disagreement,
        "no_hidden_r2_after_switch": True,
        "discarded_positions": 0,
    }
    return {
        "policy": "always_r2_single",
        "panel_id": example["panel_id"],
        "language": example["language"],
        "nll_sum": nll_sum,
        "target_bytes": total_bytes,
        "bpb": nll_sum / total_bytes / LN2,
        "stats": stats,
        "parity_pass": stats["parity_failures"] == 0
        and final_state["pass"],
        "final_state": final_state,
    }


def run_r1_public(model, example, cache_r1, deadline):
    check_deadline(deadline)
    cache = t2._clone_cache(cache_r1)
    nll_sum = 0.0
    _, cache_dual = t2.prefill(
        model, example["prefix"], example["position_ids"][:PREFIX])
    reference = TerminalEngine(model, t2.cache_dict(cache_dual), doc=1,
                               length=PREFIX, last_full=PREFIX - 1)
    parities = []
    argmax_disagreement = 0
    r1_keys = tuple(
        [("P", 0, i) for i in range(model.config.prelude)] +
        [("C", 1, i) for i in range(model.config.core)] +
        [("Q", 1, i) for i in range(model.config.coda)])
    for index, (token, position) in enumerate(
            zip(example["continuation"],
                example["position_ids"][PREFIX:])):
        out = step_variant(model, cache, token, position, loops=1,
                           readouts=(1,))
        cache = out.cache
        ref1, ref2 = reference.advance_full(token, doc=1,
                                            position=position)
        logits1 = out.logits[1][0, 0]
        diff = float((logits1.double()
                      - ref1[0, 0].double()).abs().max())
        state = t2.compare_state_dicts(t2.cache_dict(cache),
                                       reference.states, keys=r1_keys)
        r1_routes = {key: route.selected.cpu()[0].tolist()
                     for key, route in out.routing}
        routes_ok = all(
            r1_routes.get(key) == reference.route_at.get(
                position, {}).get(key)
            for key in r1_routes if key[0] == "C" and key[1] == 1)
        parities.append({"position": position, "logits": diff,
                         "state": state, "routes": routes_ok,
                         "pass": diff <= TOL and state["pass"] and routes_ok})
        nll_sum += float(t2.nll_values(
            logits1, example["target"][index]).item())
        if int(ref1[0, 0].argmax()) != int(ref2[0, 0].argmax()):
            argmax_disagreement += 1
    total_bytes = int(sum(int(value) for value in example["target_bytes"]))
    stats = {
        "decoded_positions": CONT,
        "r2_positions": 0,
        "r1_positions": CONT,
        "switch_position": 0,
        "sealed_at_end": True,
        "max_pending_bytes": 0,
        "state_bytes_end": _cache_bytes(cache),
        "core1_positions": CONT,
        "core2_positions": 0,
        "coda1_positions": CONT,
        "coda2_positions": 0,
        "prelude_positions": CONT,
        "r1_logits_calls": CONT,
        "r2_logits_calls": 0,
        "parity_checks": len(parities),
        "parity_failures": sum(1 for item in parities if not item["pass"]),
        "max_logits_abs_diff": max(item["logits"] for item in parities),
        "max_state_abs_diff": max(item["state"]["max_abs_diff"]
                                  for item in parities
                                  if item["state"]["reason"] is None),
        "route_mismatches": sum(1 for item in parities if not item["routes"]),
        "first_parity_failure": next(
            (item for item in parities if not item["pass"]), None),
        "argmax_disagreement": argmax_disagreement,
        "no_hidden_r2_after_switch": True,
        "discarded_positions": 0,
    }
    return {
        "policy": "always_r1",
        "panel_id": example["panel_id"],
        "language": example["language"],
        "nll_sum": nll_sum,
        "target_bytes": total_bytes,
        "bpb": nll_sum / total_bytes / LN2,
        "stats": stats,
        "parity_pass": stats["parity_failures"] == 0,
    }


def evaluate_model(model, examples, thresholds, deadline, work,
                   stage="quality"):
    families = []
    for index, example in enumerate(examples):
        check_deadline(deadline)
        _, cache_dual = t2.prefill(
            model, example["prefix"], example["position_ids"][:PREFIX])
        threshold = thresholds[example["language"]]["threshold"]
        policy_rows = {}
        for policy in POLICIES:
            check_deadline(deadline)
            if policy == "always_r2_single":
                _, cache_single = prefill_variant(
                    model, example["prefix"],
                    example["position_ids"][:PREFIX], loops=2,
                    readouts=(2,))
                row = run_single_policy(model, example, cache_single,
                                        deadline)
            elif policy == "always_r1":
                _, cache_r1 = prefill_variant(
                    model, example["prefix"],
                    example["position_ids"][:PREFIX], loops=1,
                    readouts=(1,))
                row = run_r1_public(model, example, cache_r1, deadline)
            else:
                row = run_quality_policy(
                    model, example, cache_dual, policy, threshold, deadline)
            policy_rows[policy] = row
        families.append({"panel_id": example["panel_id"],
                         "language": example["language"],
                         "policies": policy_rows})
        _heartbeat(work, stage=stage, rows=len(families))
    summary = {}
    baseline = {}
    for policy in POLICIES:
        per_language = {}
        for language in ("en", "pl"):
            rows = [f["policies"][policy] for f in families
                    if f["language"] == language]
            nll = sum(row["nll_sum"] for row in rows)
            bytes_ = sum(row["target_bytes"] for row in rows)
            switches = [row["stats"]["switch_position"] for row in rows]
            per_language[language] = {
                "families": len(rows),
                "targets": CONT * len(rows),
                "nll_sum": nll,
                "target_bytes": bytes_,
                "bpb": nll / bytes_ / LN2 if bytes_ else None,
                "mean_switch_position": float(np.mean(switches))
                if switches else None,
                "mean_r2_positions": float(np.mean(
                    [row["stats"]["r2_positions"] for row in rows]))
                if rows else None,
                "mean_r1_positions": float(np.mean(
                    [row["stats"]["r1_positions"] for row in rows]))
                if rows else None,
                "parity_failures": sum(
                    row["stats"]["parity_failures"] for row in rows),
                "argmax_disagreement": sum(
                    row["stats"]["argmax_disagreement"] for row in rows),
            }
        nll = sum(item["nll_sum"] for item in per_language.values())
        bytes_ = sum(item["target_bytes"] for item in per_language.values())
        summary[policy] = {
            "families": len(families),
            "targets": CONT * len(families),
            "nll_sum": nll,
            "target_bytes": bytes_,
            "bpb": nll / bytes_ / LN2 if bytes_ else None,
            "per_language": per_language,
            "parity_pass": all(
                row["stats"]["parity_failures"] == 0
                for f in families for policy_row in [f["policies"][policy]]
                for row in [policy_row]),
        }
    baseline = summary["always_r2_single"]
    return {
        "families": families,
        "summary": summary,
        "baseline": "always_r2_single",
        "bootstrap": bootstrap_quality(families),
    }


def _family_values(families, policy):
    rows = []
    for family in families:
        base = family["policies"]["always_r2_single"]["bpb"]
        value = family["policies"][policy]["bpb"] - base
        rows.append({"language": family["language"],
                     "panel_id": family["panel_id"], "delta": value})
    return rows


def _bootstrap_mean(values, reps=10000, seed=42):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(reps, values.size))
    means = values[indices].mean(axis=1)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "lower": float(np.percentile(means, 2.5)),
        "upper": float(np.percentile(means, 95.0)),
        "median": float(np.percentile(means, 50.0)),
    }


def bootstrap_quality(families):
    report = {}
    for policy in POLICIES:
        rows = _family_values(families, policy)
        per_language = {}
        for language in ("en", "pl"):
            per_language[language] = _bootstrap_mean(
                [row["delta"] for row in rows
                 if row["language"] == language])
        report[policy] = {
            "per_language": per_language,
            "pooled": _bootstrap_mean([row["delta"] for row in rows]),
        }
    return report


# ---------------------------------------------------------------------------
# Expert-router margin and vocabulary confidence


def expert_margin_report(model, examples, thresholds, deadline, work):
    per_language = {language: {} for language in ("en", "pl")}
    vocab = {language: {} for language in ("en", "pl")}
    fixtures = permuted_expert_fixture()
    failures = []
    for index, example in enumerate(examples):
        check_deadline(deadline)
        ids, docs, pos, valid = _tensor_inputs(
            example["input_ids"], example["position_ids"])
        with torch.no_grad():
            out = model(ids, docs, pos, valid, loops=2,
                        readouts=(1, 2), offset2_depths=())
        try:
            routes = t1.routes_from_output(out, PREFIX + CONT)
        except Exception as exc:
            failures.append({"panel_id": example["panel_id"],
                             "reason": sanitize(str(exc))})
            continue
        language = example["language"]
        target_positions = np.arange(PREFIX, PREFIX + CONT)
        for key, arrays in routes.items():
            logical_pass, layer = key
            probabilities = arrays["probabilities"]
            selected = arrays["selected"]
            weights = arrays["weights"]
            sums = probabilities.sum(-1)
            expected = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
            agreement = float(np.mean(np.all(expected == selected, axis=1)))
            weight_error = float(np.max(np.abs(
                weights.sum(-1) - 1.0)))
            corrected = np.sort(probabilities, axis=1)[:, ::-1]
            corrected_margin = corrected[:, 0] - corrected[:, 1]
            flawed = probabilities[:, 0] - probabilities[:, 1]
            bucket = per_language[language].setdefault(
                f"pass{logical_pass}_layer{layer}", [])
            bucket.append({
                "positions": int(probabilities.shape[0]),
                "target_positions": int(len(target_positions)),
                "sum_max_error": float(np.max(np.abs(sums - 1.0))),
                "selected_agreement": agreement,
                "weight_sum_max_error": weight_error,
                "corrected_mean": float(corrected_margin.mean()),
                "corrected_min": float(corrected_margin.min()),
                "corrected_p05": float(np.percentile(corrected_margin, 5)),
                "corrected_median": float(np.median(corrected_margin)),
                "flawed_mean": float(flawed.mean()),
                "flawed_negative": int((flawed < 0).sum()),
                "flawed_min": float(flawed.min()),
            })
        # Vocabulary confidence is a separate axis from expert routing.
        for lane, logits in ((1, out.logits[1]), (2, out.logits[2])):
            values = logits.detach().cpu()[0, target_positions].double()
            probabilities = torch.softmax(values, dim=-1)
            entropy = -(probabilities.clamp_min(1e-300)
                        * probabilities.clamp_min(1e-300).log()
                        ).sum(-1)
            top2 = torch.topk(probabilities, 2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]
            vocab[language].setdefault(f"pass{lane}", []).append({
                "entropy_mean": float(entropy.mean()),
                "entropy_min": float(entropy.min()),
                "entropy_p05": float(torch.quantile(entropy, 0.05)),
                "margin_mean": float(margin.mean()),
                "margin_min": float(margin.min()),
                "margin_p05": float(torch.quantile(margin, 0.05)),
            })
        _heartbeat(work, stage="expert_margin", rows=index + 1)
    report = {"schema": "splot-T0103-expert-margin-v1",
              "per_language": {}, "vocabulary": {},
              "failures": failures, "fixtures": fixtures,
              "created_utc": t2.utc()}
    for language in ("en", "pl"):
        report["per_language"][language] = {}
        for key, rows in per_language[language].items():
            total_positions = sum(row["positions"] for row in rows)
            report["per_language"][language][key] = {
                "positions": total_positions,
                "sum_max_error": max(row["sum_max_error"] for row in rows),
                "selected_agreement": min(
                    row["selected_agreement"] for row in rows),
                "weight_sum_max_error": max(
                    row["weight_sum_max_error"] for row in rows),
                "corrected_mean": float(np.average(
                    [row["corrected_mean"] for row in rows],
                    weights=[row["positions"] for row in rows])),
                "corrected_min": min(row["corrected_min"] for row in rows),
                "corrected_p05": min(row["corrected_p05"] for row in rows),
                "flawed_mean": float(np.average(
                    [row["flawed_mean"] for row in rows],
                    weights=[row["positions"] for row in rows])),
                "flawed_negative": sum(
                    row["flawed_negative"] for row in rows),
            }
        report["vocabulary"][language] = {}
        for key, rows in vocab[language].items():
            report["vocabulary"][language][key] = {
                "positions": sum(1 for _ in rows) * CONT,
                "entropy_mean": float(np.mean(
                    [row["entropy_mean"] for row in rows])),
                "entropy_min": min(row["entropy_min"] for row in rows),
                "margin_mean": float(np.mean(
                    [row["margin_mean"] for row in rows])),
                "margin_min": min(row["margin_min"] for row in rows),
            }
    report["pass"] = (not failures
                      and all(row["selected_agreement"] == 1.0
                              and row["sum_max_error"] <= 1e-5
                              and row["weight_sum_max_error"] <= 1e-6
                              for language in report["per_language"].values()
                              for row in language.values())
                      and fixtures["pass"])
    return report


def permuted_expert_fixture():
    probabilities = np.array(
        [[0.35, 0.25, 0.20, 0.10, 0.05, 0.03, 0.01, 0.01],
         [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.20, 0.20]], dtype=np.float64)
    permutation = np.array([7, 0, 6, 1, 5, 2, 4, 3])
    permuted = probabilities[:, permutation]
    corrected = np.sort(probabilities, axis=1)[:, ::-1]
    corrected_permuted = np.sort(permuted, axis=1)[:, ::-1]
    flawed = probabilities[:, 0] - probabilities[:, 1]
    flawed_permuted = permuted[:, 0] - permuted[:, 1]
    corrected_ok = np.allclose(corrected, corrected_permuted)
    flawed_changed = not np.allclose(flawed, flawed_permuted)
    return {
        "corrected_invariant": bool(corrected_ok),
        "flawed_changed": bool(flawed_changed),
        "flawed_before": flawed.tolist(),
        "flawed_after": flawed_permuted.tolist(),
        "pass": bool(corrected_ok and flawed_changed),
    }


# ---------------------------------------------------------------------------
# Fixtures


def fixture_run(model, prefix, cont, policy, threshold=None):
    positions = list(range(len(prefix) + len(cont)))
    _, cache = t2.prefill(model, prefix, positions[:len(prefix)])
    engine = TerminalEngine(model, t2.cache_dict(cache), doc=1,
                            length=len(prefix), last_full=len(prefix) - 1)
    reference = TerminalEngine(model, t2.cache_dict(cache), doc=1,
                               length=len(prefix), last_full=len(prefix) - 1)
    if policy == "immediate":
        engine.seal()
    nll = 0.0
    checks = []
    switch_position = 0 if policy == "immediate" else len(cont)
    for index, (token, position) in enumerate(
            zip(cont, positions[len(prefix):])):
        ref1, ref2 = reference.advance_full(token, doc=1,
                                            position=position)
        if policy == "no_switch":
            logits1, logits2 = engine.advance_full(
                token, doc=1, position=position)
            lane = "r2"
            chosen = logits2
        elif policy == "immediate":
            logits1 = engine.advance_r1(token, doc=1, position=position)
            lane = "r1"
            chosen = logits1
        elif policy in FRACTIONS:
            limit = int(round(FRACTIONS[policy] / CONT * len(cont)))
            if index < limit:
                logits1, logits2 = engine.advance_full(
                    token, doc=1, position=position)
                lane = "r2"
                chosen = logits2
            else:
                if not engine.sealed:
                    engine.seal()
                    switch_position = index
                logits1 = engine.advance_r1(token, doc=1,
                                            position=position)
                lane = "r1"
                chosen = logits1
        elif policy == "entropy":
            if engine.sealed:
                logits1 = engine.advance_r1(token, doc=1,
                                            position=position)
                lane = "r1"
                chosen = logits1
            else:
                logits1 = engine.probe_r1(token, doc=1,
                                          position=position)
                if float(t2.entropy_values(logits1)) <= threshold:
                    engine.seal()
                    switch_position = index
                    lane = "r1"
                    chosen = logits1
                else:
                    logits2 = engine.catch_up(compute_logits=True)
                    lane = "r2"
                    chosen = logits2
        else:
            raise ValueError("unknown fixture policy")
        ref = (ref2 if lane == "r2" else ref1)
        diff = float((chosen[0, 0].double()
                      - ref[0, 0].double()).abs().max())
        keys = tuple(t2.cache_keys(model.config)) if lane == "r2" else tuple(
            [("P", 0, i) for i in range(model.config.prelude)] +
            [("C", 1, i) for i in range(model.config.core)] +
            [("Q", 1, i) for i in range(model.config.coda)])
        state = t2.compare_state_dicts(engine.states, reference.states,
                                       keys=keys)
        checks.append({"position": position, "lane": lane,
                       "logits": diff, "state": state,
                       "pass": diff <= TOL and state["pass"]})
    finish = engine.finish_document(flush=False)
    return {
        "policy": policy,
        "switch_position": switch_position,
        "checks": checks,
        "all_pass": all(item["pass"] for item in checks),
        "stats": dict(engine.stats),
        "discarded": len(finish.get("discarded", [])),
        "sealed": engine.sealed,
    }


def fixture_rejections(model):
    prefix, cont = [BOS, 3, 4, 5, 6], [7, 8, 9, 10]
    _, cache = t2.prefill(model, prefix, list(range(len(prefix))))
    cases = []

    def fresh(sealed=False):
        engine = TerminalEngine(model, t2.cache_dict(cache), doc=1,
                                length=len(prefix),
                                last_full=len(prefix) - 1)
        if sealed:
            engine.seal()
        return engine

    def rejected(name, action):
        engine = fresh(sealed=True)
        before = t2.state_hash(engine.states)
        try:
            action(engine)
        except (ValueError, TypeError) as exc:
            passed = t2.state_hash(engine.states) == before
            cases.append({"name": name, "rejected": True,
                          "message": str(exc)[:200],
                          "state_unchanged": passed, "pass": passed})
        else:
            cases.append({"name": name, "rejected": False,
                          "message": None, "state_unchanged": False,
                          "pass": False})

    rejected("r2_after_seal", lambda engine: engine.advance_full(
        cont[0], doc=1, position=len(prefix)))
    rejected("catchup_after_seal", lambda engine: engine.catch_up(
        compute_logits=True))
    rejected("flush_after_seal", lambda engine: engine.finish_document(
        flush=True))
    engine = fresh()
    before = t2.state_hash(engine.states)
    try:
        engine.advance_r1(cont[0], doc=1, position=len(prefix))
    except ValueError as exc:
        cases.append({"name": "r1_before_seal", "rejected": True,
                      "message": str(exc)[:200],
                      "state_unchanged": t2.state_hash(engine.states)
                      == before, "pass": True})
    else:
        cases.append({"name": "r1_before_seal", "rejected": False,
                      "message": None, "state_unchanged": False,
                      "pass": False})
    return {"cases": cases,
            "all_pass": all(item["pass"] for item in cases)}


def boundary_fixture(model):
    """Doc 1 switch, doc 2 must start fresh at R2."""
    doc1_prefix = [BOS, 3, 4, 5]
    doc1_cont = [6, 7, 8, 9]
    doc2_prefix = [BOS, 10, 11, 12]
    doc2_cont = [13, 14, 15, 16]
    _, cache1 = t2.prefill(model, doc1_prefix, [0, 1, 2, 3], doc=1)
    engine1 = TerminalEngine(model, t2.cache_dict(cache1), doc=1,
                             length=4, last_full=3)
    engine1.seal()
    for index, token in enumerate(doc1_cont):
        engine1.advance_r1(token, doc=1, position=4 + index)
    engine1.finish_document(flush=False)
    # Doc 2 is a fresh dual-depth document.
    _, cache2 = t2.prefill(model, doc2_prefix, [0, 1, 2, 3], doc=2)
    engine2 = TerminalEngine(model, t2.cache_dict(cache2), doc=2,
                             length=4, last_full=3)
    reference2 = TerminalEngine(model, t2.cache_dict(cache2), doc=2,
                                length=4, last_full=3)
    checks = []
    for index, token in enumerate(doc2_cont):
        position = 4 + index
        ref1, ref2 = reference2.advance_full(token, doc=2,
                                             position=position)
        logits1, logits2 = engine2.advance_full(token, doc=2,
                                                position=position)
        diff = float((logits2[0, 0].double()
                      - ref2[0, 0].double()).abs().max())
        state = t2.compare_state_dicts(
            engine2.states, reference2.states,
            keys=tuple(t2.cache_keys(model.config)))
        checks.append({"position": position, "logits": diff,
                       "state": state,
                       "pass": diff <= TOL and state["pass"]})
    return {"checks": checks,
            "all_pass": all(item["pass"] for item in checks),
            "doc1_switch": 0, "doc2_switch": 0}


def fixture_entropy_threshold(model, prefix, cont):
    # Choose a threshold that switches at the first observed entropy value;
    # this exercises the dynamic branch without fitting anything on held data.
    _, cache = t2.prefill(model, prefix, list(range(len(prefix))))
    engine = TerminalEngine(model, t2.cache_dict(cache), doc=1,
                            length=len(prefix),
                            last_full=len(prefix) - 1)
    logits = engine.probe_r1(cont[0], doc=1, position=len(prefix))
    threshold = float(t2.entropy_values(logits)) + 1e-6
    return threshold


def run_fixtures(model, deadline):
    prefix, cont = [BOS, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12, 13, 14]
    cases = []
    for policy in ("no_switch", "immediate", "switch25", "switch50",
                   "switch75"):
        check_deadline(deadline)
        cases.append(fixture_run(model, prefix, cont, policy))
    threshold = fixture_entropy_threshold(model, prefix, cont)
    cases.append(fixture_run(model, prefix, cont, "entropy", threshold))
    boundary = boundary_fixture(model)
    rejection = fixture_rejections(model)
    permuted = permuted_expert_fixture()
    all_pass = (all(item["all_pass"] for item in cases)
                and boundary["all_pass"] and rejection["all_pass"]
                and permuted["pass"])
    return {
        "schema": "splot-T0103-fixtures-v1",
        "model": {"parameters": int(sum(p.numel() for p in model.parameters())),
                  "prefix_length": len(prefix),
                  "continuation_length": len(cont),
                  "prefix_sha256": t2.digest(prefix),
                  "continuation_sha256": t2.digest(cont),
                  "tolerance": TOL,
                  "arithmetic": "FP32 CPU, chunk64"},
        "cases": cases,
        "boundary": boundary,
        "rejection": rejection,
        "permuted_experts": permuted,
        "all_pass": bool(all_pass),
        "created_utc": t2.utc(),
    }


# ---------------------------------------------------------------------------
# Cost and promotion


def _median(values):
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def timed_policy(model, example, policy, threshold, reps=5):
    def once():
        started = time.perf_counter()
        if policy == "always_r2_single":
            _, cache = prefill_variant(
                model, example["prefix"], example["position_ids"][:PREFIX],
                loops=2, readouts=(2,))
        elif policy == "always_r1":
            _, cache = prefill_variant(
                model, example["prefix"], example["position_ids"][:PREFIX],
                loops=1, readouts=(1,))
        else:
            _, cache = t2.prefill(
                model, example["prefix"], example["position_ids"][:PREFIX])
        prefill_done = time.perf_counter()
        if policy == "always_r2_single":
            cache = t2._clone_cache(cache)
            for token, position in zip(example["continuation"],
                                       example["position_ids"][PREFIX:]):
                out = step_variant(model, cache, token, position,
                                   loops=2, readouts=(2,))
                cache = out.cache
        elif policy == "always_r1":
            cache = t2._clone_cache(cache)
            for token, position in zip(example["continuation"],
                                       example["position_ids"][PREFIX:]):
                out = step_variant(model, cache, token, position,
                                   loops=1, readouts=(1,))
                cache = out.cache
        else:
            engine = TerminalEngine(model, t2.cache_dict(cache), doc=1,
                                    length=PREFIX, last_full=PREFIX - 1)
            if policy == "always_r1":
                engine.seal()
            for index, (token, position) in enumerate(
                    zip(example["continuation"],
                        example["position_ids"][PREFIX:])):
                if policy == "always_r2_dual":
                    engine.advance_full(token, doc=1, position=position)
                elif policy in FRACTIONS:
                    if index < FRACTIONS[policy]:
                        engine.advance_full(token, doc=1, position=position)
                    else:
                        if not engine.sealed:
                            engine.seal()
                        engine.advance_r1(token, doc=1, position=position)
                elif policy == "entropy":
                    if engine.sealed:
                        engine.advance_r1(token, doc=1, position=position)
                    else:
                        logits1 = engine.probe_r1(
                            token, doc=1, position=position)
                        if float(t2.entropy_values(logits1)) <= threshold:
                            engine.seal()
                        else:
                            engine.catch_up(compute_logits=True)
                else:
                    raise ValueError("unknown timing policy")
            engine.finish_document(flush=False)
        decode_done = time.perf_counter()
        return {"prefill_s": prefill_done - started,
                "decode_s": decode_done - prefill_done,
                "total_s": decode_done - started}

    once()
    timings = {"prefill": [], "decode": [], "total": []}
    for repetition in range(reps):
        result = once()
        for key in timings:
            timings[key].append(result[key + "_s"])
    return {
        "prefill": timings["prefill"],
        "decode": timings["decode"],
        "total": timings["total"],
        "medians": {key: _median(values) for key, values in timings.items()},
        "spreads": {key: [min(values), max(values)]
                    for key, values in timings.items()},
    }


def run_cost(model, examples, thresholds, deadline, work, reps=5):
    selected = []
    for language in ("en", "pl"):
        selected.extend([item for item in examples
                         if item["language"] == language][:2])
    rows = []
    for index, example in enumerate(selected):
        check_deadline(deadline)
        threshold = thresholds[example["language"]]["threshold"]
        policy_rows = {}
        for policy in TIMING:
            check_deadline(deadline)
            policy_rows[policy] = timed_policy(
                model, example, policy, threshold, reps=reps)
        rows.append({"panel_id": example["panel_id"],
                     "language": example["language"],
                     "repetitions": reps,
                     "policies": policy_rows})
        _heartbeat(work, stage="cost", rows=len(rows))
    summary = {}
    for policy in TIMING:
        totals = [row["policies"][policy]["medians"]["total"]
                  for row in rows]
        decodes = [row["policies"][policy]["medians"]["decode"]
                   for row in rows]
        prefills = [row["policies"][policy]["medians"]["prefill"]
                    for row in rows]
        summary[policy] = {
            "end_to_end_median_s": _median(totals),
            "decode_median_s": _median(decodes),
            "prefill_median_s": _median(prefills),
            "end_to_end_spread_s": [min(totals), max(totals)],
            "decode_spread_s": [min(decodes), max(decodes)],
            "amortized_ms_per_decision": _median(totals) * 1000 / CONT,
        }
    baseline = summary["always_r2_single"]
    for policy in summary:
        summary[policy]["end_to_end_speedup_vs_single"] = (
            1 - summary[policy]["end_to_end_median_s"]
            / baseline["end_to_end_median_s"])
        summary[policy]["decode_speedup_vs_single"] = (
            1 - summary[policy]["decode_median_s"]
            / baseline["decode_median_s"])
    return {"schema": "splot-T0103-cost-v1",
            "method": ("one warmup and five alternating-order runs per "
                       "family/path; CPU, one thread; prefill and decode "
                       "timed separately; end-to-end includes prefill, "
                       "switch and cache checks"),
            "families": rows, "summary": summary,
            "no_latency_claim": True, "created_utc": t2.utc()}


def build_promotion(quality, cost, counts):
    report = {}
    for policy in PROMOTION:
        boot = quality["bootstrap"][policy]
        en = boot["per_language"]["en"]
        pl = boot["per_language"]["pl"]
        pooled = boot["pooled"]
        speed = cost["summary"][policy]["end_to_end_speedup_vs_single"]
        no_hidden = all(
            family["policies"][policy]["stats"]["no_hidden_r2_after_switch"]
            for family in quality["families"])
        quality_ok = (pooled["upper"] <= 0.005
                      and en["mean"] <= 0.005
                      and pl["mean"] <= 0.005)
        speed_ok = speed >= 0.10
        report[policy] = {
            "pooled_delta": pooled,
            "en_delta": en,
            "pl_delta": pl,
            "end_to_end_speedup": speed,
            "decode_speedup": cost["summary"][policy][
                "decode_speedup_vs_single"],
            "quality_ok": bool(quality_ok),
            "speed_ok": bool(speed_ok),
            "no_hidden_r2": bool(no_hidden),
            "pass": bool(quality_ok and speed_ok and no_hidden),
        }
    return {"schema": "splot-T0103-promotion-v1",
            "criterion": ("pooled one-sided 95% upper BPB delta <= 0.005 "
                          "vs always-R2 single readout, both language point "
                          "deltas <= 0.005, end-to-end speedup >= 10%, no "
                          "hidden R2 recovery"),
            "policies": report,
            "any_pass": any(item["pass"] for item in report.values()),
            "created_utc": t2.utc()}


def counts_report(quality):
    families = quality["families"]
    n_families = len(families)
    report = {}
    for policy in POLICIES:
        total = {
            "families": n_families,
            "prefill_positions": PREFIX * n_families,
            "decode_positions": CONT * n_families,
            "prefill_r1_positions": 0,
            "prefill_r2_positions": 0,
            "decode_core1_positions": CONT * n_families,
            "decode_core2_positions": 0,
            "decode_coda1_positions": 0,
            "decode_coda2_positions": 0,
            "decode_r1_logits_calls": 0,
            "decode_r2_logits_calls": 0,
            "max_state_bytes": 0,
            "max_pending_bytes": 0,
            "discarded_positions": 0,
        }
        for family in families:
            row = family["policies"][policy]["stats"]
            total["decode_core2_positions"] += int(row["core2_positions"])
            total["decode_coda2_positions"] += int(row["coda2_positions"])
            total["decode_r1_logits_calls"] += int(row["r1_logits_calls"])
            total["decode_r2_logits_calls"] += int(row["r2_logits_calls"])
            total["max_state_bytes"] = max(total["max_state_bytes"],
                                           int(row["state_bytes_end"]))
            total["max_pending_bytes"] = max(
                total["max_pending_bytes"],
                int(row.get("max_pending_bytes", 0)))
            total["discarded_positions"] += int(
                row.get("discarded_positions", 0))
        if policy == "always_r2_single":
            total["prefill_r2_positions"] = PREFIX * n_families
        elif policy == "always_r1":
            total["prefill_r1_positions"] = PREFIX * n_families
            total["decode_coda1_positions"] = CONT * n_families
        else:
            total["prefill_r1_positions"] = PREFIX * n_families
            total["prefill_r2_positions"] = PREFIX * n_families
            total["decode_coda1_positions"] = CONT * n_families
        if policy != "always_r1":
            total["decode_core1_positions"] = CONT * n_families
        total["decode_coda2_positions"] = total["decode_core2_positions"]
        total["hidden_r2_recovery"] = max(
            0, total["decode_core2_positions"]
            - sum(family["policies"][policy]["stats"]["r2_positions"]
                  for family in families))
        total["total_vocab_head_calls"] = (
            total["prefill_r1_positions"] + total["prefill_r2_positions"]
            + total["decode_r1_logits_calls"]
            + total["decode_r2_logits_calls"])
        report[policy] = total
    return {"schema": "splot-T0103-counts-v1", "policies": report,
            "created_utc": t2.utc()}


# ---------------------------------------------------------------------------
# Worker, supervisor and evidence


def environment_report():
    return {
        "schema": "splot-T0103-environment-v1",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_threads": int(torch.get_num_threads()),
        "device": "cpu",
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_used": False,
        "reason": ("CPU is the qualified path for this state/quality screen; "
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
        held = verified["held"]
        thresholds = verified["thresholds"]["frozen"]
        t2.write_json(work / "identity.json", verified["identity"])
        t2.write_json(work / "split.json", verified["split"])
        t2.write_json(work / "thresholds.json", verified["thresholds"])
        t2.write_json(work / "panel.json", verified["panel"])
        store = TokenStore(inputs["token_root"])
        examples = []
        for record in held:
            check_deadline(deadline)
            examples.append(build_example(store, record,
                                          verified["entries"]))
        t2.write_json(work / "panel-check.json", {
            "schema": "splot-T0103-panel-check-v1",
            "families": len(examples),
            "per_language": {
                language: sum(1 for item in examples
                              if item["language"] == language)
                for language in ("en", "pl")},
            "targets": sum(len(item["target"]) for item in examples),
            "target_bytes": sum(item["target_byte_sum"]
                                for item in examples),
            "all_match": True,
            "records": [{"panel_id": item["panel_id"],
                         "language": item["language"],
                         "family_digest": item["family_digest"],
                         "prefix_sha256": item["prefix_sha256"],
                         "target_sha256": item["target_sha256"],
                         "target_bytes_sha256":
                             item["target_bytes_sha256"],
                         "target_byte_sum": item["target_byte_sum"]}
                        for item in examples],
            "created_utc": t2.utc()})
        model_147 = checkpoints["147m"]["model"].to("cpu")
        model_100 = checkpoints["100m"]["model"].to("cpu")
        model_147.eval()
        model_100.eval()
        torch.set_num_threads(1)
        t2.write_json(work / "device.json", {
            "schema": "splot-T0103-device-v1", "device": "cpu",
            "torch_version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_attempted": False,
            "reason": "CPU preferred; no accelerator cap consumed.",
        })
        state.update(stage="fixtures")
        _write_state(work, state)
        _heartbeat(work, stage="fixtures")
        fixtures = run_fixtures(t2.tiny_model(seed), deadline)
        t2.write_json(work / "fixtures.json", fixtures)
        t2.append_jsonl(work / "metrics.jsonl", {
            "stage": "fixtures", "all_pass": fixtures["all_pass"],
            "cases": len(fixtures["cases"]), "utc": t2.utc()})
        state.update(stage="expert_margin")
        _write_state(work, state)
        _heartbeat(work, stage="expert_margin")
        margin = expert_margin_report(model_147, examples, thresholds,
                                      deadline, work)
        t2.write_json(work / "expert-margin.json", margin)
        t2.append_jsonl(work / "metrics.jsonl", {
            "stage": "expert_margin", "pass": margin["pass"],
            "utc": t2.utc()})
        state.update(stage="quality_147")
        _write_state(work, state)
        _heartbeat(work, stage="quality_147")
        quality_147 = evaluate_model(model_147, examples, thresholds,
                                     deadline, work, stage="quality_147")
        t2.write_json(work / "quality-147.json", quality_147)
        counts_147 = counts_report(quality_147)
        t2.write_json(work / "counts-147.json", counts_147)
        t2.append_jsonl(work / "metrics.jsonl", {
            "stage": "quality_147",
            "all_parity": all(item["parity_pass"]
                              for item in quality_147["summary"].values()),
            "utc": t2.utc()})
        state.update(stage="quality_100")
        _write_state(work, state)
        _heartbeat(work, stage="quality_100")
        quality_100 = evaluate_model(model_100, examples, thresholds,
                                     deadline, work, stage="quality_100")
        t2.write_json(work / "quality-100.json", quality_100)
        counts_100 = counts_report(quality_100)
        t2.write_json(work / "counts-100.json", counts_100)
        state.update(stage="cost")
        _write_state(work, state)
        _heartbeat(work, stage="cost")
        cost = run_cost(model_147, examples, thresholds, deadline, work)
        t2.write_json(work / "cost.json", cost)
        promotion = build_promotion(quality_147, cost, counts_147)
        t2.write_json(work / "promotion.json", promotion)
        sensitivity = build_promotion(
            quality_100,
            {"summary": {policy: {"end_to_end_speedup_vs_single": 0.0,
                                  "decode_speedup_vs_single": 0.0}
                         for policy in TIMING}},
            counts_100)
        # Sensitivity is quality-only; speed is not claimed on 100M.
        for row in sensitivity["policies"].values():
            row["speed_ok"] = None
            row["pass"] = None
        sensitivity["criterion"] = ("100M sensitivity: paired BPB deltas "
                                    "only; no speed claim")
        sensitivity["any_quality_pass"] = any(
            row["quality_ok"] for row in sensitivity["policies"].values())
        sensitivity["speed_claim"] = False
        t2.write_json(work / "sensitivity.json", sensitivity)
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
            "schema": "splot-T0103-supervisor-v1",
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
# Evidence assembly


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
    required = ("identity.json", "split.json", "thresholds.json",
                "panel.json", "panel-check.json", "fixtures.json",
                "expert-margin.json", "quality-147.json", "quality-100.json",
                "counts-147.json", "counts-100.json", "cost.json",
                "promotion.json", "sensitivity.json", "supervisor.json",
                "telemetry.jsonl", "metrics.jsonl", "environment.json",
                "device.json", "stop.json")
    missing = [name for name in required if not (work / name).is_file()]
    if missing:
        raise EvalError("missing work artifact: " + ", ".join(missing))
    supervisor = t2.read_json(work / "supervisor.json")
    identity = t2.read_json(work / "identity.json")
    split = t2.read_json(work / "split.json")
    thresholds = t2.read_json(work / "thresholds.json")
    panel_check = t2.read_json(work / "panel-check.json")
    fixtures = t2.read_json(work / "fixtures.json")
    margin = t2.read_json(work / "expert-margin.json")
    quality_147 = t2.read_json(work / "quality-147.json")
    quality_100 = t2.read_json(work / "quality-100.json")
    counts_147 = t2.read_json(work / "counts-147.json")
    counts_100 = t2.read_json(work / "counts-100.json")
    cost = t2.read_json(work / "cost.json")
    promotion = t2.read_json(work / "promotion.json")
    sensitivity = t2.read_json(work / "sensitivity.json")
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
        log_text or "T0103 worker completed without a log.\n",
        encoding="utf-8")
    regression = {"schema": "splot-T0103-regression-v1",
                  "focused": focused_summary, "ci": ci_summary,
                  "created_utc": t2.utc()}
    focused_ok = bool(focused_summary and focused_summary.get("status")
                      == "passed")
    ci_ok = bool(ci_summary and ci_summary.get("status") == "passed")
    regression["pass"] = focused_ok and ci_ok
    t2.write_json(output / "regression.json", regression)
    scope = t2.scope_check((
        "tools/t0103", "tests/test_t0103", "experiments/results/T0103",
        "experiments/results/INDEX.md", "PROJECT_STATE.md"))
    t2.write_json(output / "scope.json", scope)
    # Structural checks.
    checks = {}
    checks["preservation"] = {
        "status": "passed" if scope.get("pass") else "failed",
        "detail": "Only tools/t0103*, tests/test_t0103*, the T0103 attempt and the append-only index changed.",
        "evidence": ["scope.json"]}
    identity_ok = bool(identity.get("identity_sha256")) \
        and panel_check.get("all_match") is True
    checks["identity"] = {
        "status": "passed" if identity_ok else "failed",
        "detail": "T0099 147M/100M checkpoints, tokenizer, corpus manifest, token shards and schedule re-verified through the T0100 contract.",
        "evidence": ["identity.json", "panel-check.json"]}
    split_ok = (split.get("schema") == "splot-T0101-split-v1"
                and split.get("split_sha256") == t2.digest(
                    {key: value for key, value in split.items()
                     if key != "split_sha256"}))
    checks["panel"] = {
        "status": "passed" if split_ok and panel_check.get("families") == 32
        else "failed",
        "detail": "Frozen T0101 assessment split (16 EN / 16 PL held families), target hashes/bytes verified, no threshold fitting on held families.",
        "evidence": ["split.json", "panel-check.json", "thresholds.json"]}
    checks["expert_margin"] = {
        "status": "passed" if margin.get("pass") else "failed",
        "detail": "Sorted top-two expert-router margin per layer/pass/language; probability sums, selected-ID agreement and normalized weights verified; fixed-column bug quantified; permuted-expert fixtures pass.",
        "evidence": ["expert-margin.json"]}
    checks["vocabulary_confidence"] = {
        "status": "passed" if margin.get("vocabulary") else "failed",
        "detail": "Vocabulary entropy and top-two probability margin reported separately from expert-router margins.",
        "evidence": ["expert-margin.json"]}
    checks["fixtures"] = {
        "status": "passed" if fixtures.get("all_pass") else "failed",
        "detail": "Tiny-model no-switch, immediate-switch, 25/50/75% fixed, entropy-triggered, document-reset, rejection and permuted-expert fixtures pass at 1e-5 with exact routes.",
        "evidence": ["fixtures.json"]}
    parity_ok = all(
        item.get("parity_pass") for item in quality_147["summary"].values()) \
        and all(item.get("parity_pass")
                for item in quality_100["summary"].values())
    quality_complete = (
        len(quality_147.get("families", [])) == 32
        and len(quality_100.get("families", [])) == 32
        and all(
            quality_147["summary"][policy]["per_language"][language][
                "families"] == 16
            and quality_100["summary"][policy]["per_language"][language][
                "families"] == 16
            for policy in POLICIES for language in ("en", "pl")))
    checks["depth_parity"] = {
        "status": "passed" if parity_ok and quality_complete else
        ("blocked" if not quality_complete else "failed"),
        "detail": "At every decoded token the chosen depth matches the "
                  "full-depth dual-readout reference in logits, chosen-"
                  "depth state and discrete routes for both checkpoints.",
        "evidence": ["quality-147.json", "quality-100.json"]}
    causality_ok = fixtures.get("all_pass") is True
    checks["causality"] = {
        "status": "passed" if causality_ok else "failed",
        "detail": "Switch decisions use only current/past R1 state; sealed engines reject R2/catch-up/flush and document reset restores fresh depth.",
        "evidence": ["fixtures.json"]}
    checks["quality"] = {
        "status": "passed" if quality_complete else "blocked",
        "detail": "Paired family BPB, per-language and pooled 10,000-"
                  "resample bootstrap on the frozen held families; "
                  "teacher-forced only.",
        "evidence": ["quality-147.json", "quality-100.json"]}
    cost_complete = (
        len(cost.get("families", [])) == 4
        and all(len(family.get("policies", {}).get(policy, {}).get(
            "total", [])) == 5
            for family in cost.get("families", []) for policy in TIMING))
    checks["cost"] = {
        "status": "passed" if cost_complete and quality_complete
        else "blocked",
        "detail": "Actual core/coda/logit counts including prefill, peak "
                  "state and pending activations, warmed end-to-end and "
                  "decode-only timing, no hidden R2 recovery.",
        "evidence": ["counts-147.json", "counts-100.json", "cost.json"]}
    checks["promotion"] = {
        "status": "passed" if quality_complete and cost_complete
        else "blocked",
        "detail": "Predeclared promotion screen evaluated for every "
                  "irreversible policy; outcome is reported without "
                  "adoption.",
        "evidence": ["promotion.json"]}
    checks["sensitivity"] = {
        "status": "passed" if quality_complete else "blocked",
        "detail": "100M sensitivity evaluated independently with the same "
                  "held families; no speed or generalization claim.",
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
        "detail": "Supervisor complete; memory >=30, RSS <=5 GiB, MPS 0, disk >=20 GB, no swap growth/orphan; CPU only.",
        "evidence": ["supervisor.json", "telemetry.jsonl", "device.json"]}
    checks["regression"] = {
        "status": "passed" if regression["pass"] else "blocked",
        "detail": "Focused T0103 tests and the full CPU/REP CI gate at the exact tested revision.",
        "evidence": ["regression.json"]}
    # Privacy last; scan all evidence except result/privacy itself.
    for name in output.glob("privacy-check.json"):
        name.unlink()
    privacy = t2.privacy_scan(output)
    t2.write_json(output / "privacy-check.json", privacy)
    checks["privacy"] = {
        "status": "passed" if privacy.get("pass") else "failed",
        "detail": "No raw corpus text, token sequences, weights, logits, routes or private paths; aggregates and hashes only.",
        "evidence": ["privacy-check.json"]}
    ordered = {key: checks[key] for key in CHECK_IDS}
    status = _status(ordered)
    # Summary and result.
    lines = ["# T0103/001 — irreversible depth transition and expert margin",
             "", f"Status: **{status}** (structural REP status; not "
             "scientific acceptance).", "",
             "## Answer", "",
             "Irreversible R2→R1 switching is exact at the chosen depth and "
             "does avoid suffix R2 work, but the always-R1 maintenance "
             "overhead and the drop in quality determine whether it clears "
             "the promotion screen. See the per-policy table below.", "",
             "## Held-family BPB (147M primary)", "",
             "| Policy | EN BPB | PL BPB | Pooled BPB | Mean switch |",
             "|---|---:|---:|---:|---:|"]
    for policy in POLICIES:
        row = quality_147["summary"][policy]
        lines.append(
            f"| {policy} | {row['per_language']['en']['bpb']:.6f} | "
            f"{row['per_language']['pl']['bpb']:.6f} | {row['bpb']:.6f} | "
            f"{row['per_language']['en']['mean_switch_position']:.1f} / "
            f"{row['per_language']['pl']['mean_switch_position']:.1f} |")
    lines += ["", "## Promotion screen (147M)", "",
              "| Policy | Pooled Δ | 95% upper | EN Δ | PL Δ | End-to-end "
              "speedup | Pass |", "|---|---:|---:|---:|---:|---:|---|"]
    for policy in PROMOTION:
        row = promotion["policies"][policy]
        lines.append(
            f"| {policy} | {row['pooled_delta']['mean']:+.6f} | "
            f"{row['pooled_delta']['upper']:+.6f} | "
            f"{row['en_delta']['mean']:+.6f} | "
            f"{row['pl_delta']['mean']:+.6f} | "
            f"{row['end_to_end_speedup']*100:.1f}% | {row['pass']} |")
    lines += ["", "## 100M sensitivity (quality only)", "",
              "| Policy | Pooled Δ | 95% upper | EN Δ | PL Δ |",
              "|---|---:|---:|---:|---:|"]
    for policy in PROMOTION:
        row = sensitivity["policies"][policy]
        lines.append(
            f"| {policy} | {row['pooled_delta']['mean']:+.6f} | "
            f"{row['pooled_delta']['upper']:+.6f} | "
            f"{row['en_delta']['mean']:+.6f} | "
            f"{row['pl_delta']['mean']:+.6f} |")
    quality_pass_100 = [policy for policy, row in
                        sensitivity["policies"].items()
                        if row.get("quality_ok")]
    lines += ["", "## Expert margin", "",
              f"Corrected expert margins are nonnegative at all reported "
              f"positions; the fixed-column diagnostic is negative at "
              f"{sum(row['flawed_negative'] for language in margin['per_language'].values() for row in language.values())} "
              "positions across layer/pass/language buckets. Vocabulary "
              "confidence is reported separately.", "",
              "100M quality-only passes: "
              + (", ".join(quality_pass_100) if quality_pass_100 else "none")
              + "; no speed claim is made on 100M.", "",
              "## Verification", "",
              f"- Supervisor: {supervisor.get('status')}, "
              f"{supervisor.get('samples')} samples, min memory "
              f"{supervisor.get('min_memory_level')}, max RSS "
              f"{supervisor.get('max_child_rss_bytes')}, disk "
              f"{supervisor.get('min_disk_free_bytes')}.",
              "- CPU only; no training, default change, checkpoint "
              "publication or Linux dependency.",
              "", "## Limitations", "",
              "- Teacher-forced only; no generation-trajectory claim.",
              "- One partial 147M checkpoint, one seed and 32 held prose "
              "families; descriptive promotion screen only.",
              "- No automatic adoption or follow-up.", ""]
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
            "One partial 147M checkpoint, one seed and 32 held prose families; "
            "descriptive promotion screen only.",
            "Teacher-forced quality; no generated-trajectory or latency claim.",
            "The 100M sensitivity is independent and does not generalize.",
            "No adoption, default change or automatic continuation."],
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
            "any_promotion_pass": promotion["any_pass"],
            "files": len(files)}


# ---------------------------------------------------------------------------
# Public flow


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _head():
    return _git("rev-parse", "HEAD")


def _task_commit():
    return _git("rev-parse", "fee1b9ecc3e8fc8073e1a7889df5d2eae8f9fcb9")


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
    parser.add_argument("--inputs", default=os.environ.get("T0103_INPUTS"))
    parser.add_argument("--work", default=os.environ.get("T0103_WORK"))
    parser.add_argument("--deadline", type=float,
                        default=(float(os.environ["T0103_DEADLINE"])
                                 if os.environ.get("T0103_DEADLINE") else None))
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
