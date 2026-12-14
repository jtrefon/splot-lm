#!/usr/bin/env python3
"""T0107 Stage C: fail-closed A2/MTP oracle repair on tiny fixtures.

Repairs the T0106/T0105 A2 oracle defects task-locally: missing or nonfinite
A2/control next-logits are failures, cache keys/shapes/dtypes are exact,
same-partition tolerance (fixed 1e-4/1e-5) is separate from an independently
frozen D0038 cross-partition envelope computed only from baseline controls,
and commit/event/call alignment is checked explicitly.  No self-derived
candidate/replay comparator is allowed to inflate the cross-partition tolerance.
Tiny deterministic model fixtures only; no timing, real checkpoint, or
architecture claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

SCHEMA = "splot-T0107-stageC-mtp-oracle-v1"
ATOL = 1e-4
RTOL = 1e-5
TRACE_ROLES = {"prefill", "d0_commit", "d2_commit", "verify2", "bonus",
               "verify_first", "verify_second", "correction_first",
               "correction_second", "correction_pair", "eos_commit",
               "verify2_commit"}


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def cache_states(state):
    if state is None:
        raise ValueError("missing_state")
    cache = getattr(state, "cache", None)
    if cache is None:
        raise ValueError("missing_cache")
    raw = getattr(cache, "states", None)
    if raw is None:
        raise ValueError("missing_cache_states")
    if isinstance(raw, dict):
        return dict(raw)
    try:
        return dict(raw)
    except Exception as exc:
        raise ValueError("invalid_cache_states") from exc


def _flatten(value, path=()):
    if torch.is_tensor(value):
        return [(path, value)]
    if isinstance(value, tuple):
        rows = []
        for index, item in enumerate(value):
            rows.extend(_flatten(item, path + ("tuple", index)))
        return rows
    if isinstance(value, list):
        rows = []
        for index, item in enumerate(value):
            rows.extend(_flatten(item, path + ("list", index)))
        return rows
    if isinstance(value, dict):
        rows = []
        for key in sorted(value, key=repr):
            rows.extend(_flatten(value[key], path + ("dict", str(key))))
        return rows
    raise ValueError("unsupported_state_leaf:" + type(value).__name__)


def _descriptor(state):
    states = cache_states(state)
    cache_desc = {}
    for key in sorted(states, key=repr):
        leaves = _flatten(states[key])
        cache_desc[str(key)] = {
            "leaves": [(list(map(str, path)), tuple(tensor.shape),
                        str(tensor.dtype))
                       for path, tensor in leaves],
            "all_finite": all(bool(torch.isfinite(tensor).all())
                              for _, tensor in leaves),
        }
    next_logits = getattr(state, "next_logits", None)
    next_offset2 = getattr(state, "next_offset2", None)
    def tensor_desc(value):
        if not isinstance(value, torch.Tensor):
            return {"present": False, "type": type(value).__name__}
        return {"present": True, "shape": tuple(value.shape),
                "dtype": str(value.dtype),
                "finite": bool(torch.isfinite(value).all())}
    return {"cache": cache_desc,
            "cache_keys": sorted(str(key) for key in states),
            "next_logits": tensor_desc(next_logits),
            "next_offset2": tensor_desc(next_offset2)}


def validate_structure(states, *, require_a2=True):
    """Validate exact keys/shapes/dtypes and finiteness across named states."""
    errors = []
    descriptors = {}
    for label, state in states.items():
        if state is None:
            errors.append(f"{label}:missing_state")
            descriptors[label] = None
            continue
        try:
            desc = _descriptor(state)
        except ValueError as exc:
            errors.append(f"{label}:{exc}")
            descriptors[label] = None
            continue
        descriptors[label] = desc
        if not desc["cache_keys"]:
            errors.append(f"{label}:empty_cache_keys")
        if not desc["next_logits"]["present"]:
            errors.append(f"{label}:missing_next_logits")
        else:
            if not desc["next_logits"]["finite"]:
                errors.append(f"{label}:nonfinite_next_logits")
            if desc["next_logits"]["dtype"] != "torch.float32":
                errors.append(f"{label}:unexpected_next_logits_dtype")
        if require_a2:
            if not desc["next_offset2"]["present"]:
                errors.append(f"{label}:missing_a2_next_logits")
            else:
                if not desc["next_offset2"]["finite"]:
                    errors.append(f"{label}:nonfinite_a2_next_logits")
                if desc["next_offset2"]["dtype"] != "torch.float32":
                    errors.append(f"{label}:unexpected_a2_dtype")
                if desc["next_logits"]["present"] and \
                        desc["next_offset2"]["shape"] != desc[
                            "next_logits"]["shape"]:
                    errors.append(f"{label}:a2_shape_mismatch")
    labels = [label for label, desc in descriptors.items() if desc is not None]
    if len(labels) >= 2:
        reference = labels[0]
        ref = descriptors[reference]
        for label in labels[1:]:
            desc = descriptors[label]
            if desc["cache_keys"] != ref["cache_keys"]:
                errors.append(f"cache_keys_mismatch:{reference}:{label}")
            else:
                for key in ref["cache_keys"]:
                    left = ref["cache"][key]
                    right = desc["cache"][key]
                    if not left["all_finite"]:
                        errors.append(f"{reference}:nonfinite_cache:{key}")
                    if not right["all_finite"]:
                        errors.append(f"{label}:nonfinite_cache:{key}")
                    if left["leaves"] != right["leaves"]:
                        errors.append(
                            f"cache_structure_mismatch:{reference}:{label}:{key}")
            if desc["next_logits"]["present"] and \
                    ref["next_logits"]["present"] and (
                        desc["next_logits"]["shape"]
                        != ref["next_logits"]["shape"]
                        or desc["next_logits"]["dtype"]
                        != ref["next_logits"]["dtype"]):
                errors.append(
                    f"next_logits_shape_dtype_mismatch:{reference}:{label}")
            if require_a2 and desc["next_offset2"]["present"] and \
                    ref["next_offset2"]["present"] and (
                        desc["next_offset2"]["shape"]
                        != ref["next_offset2"]["shape"]
                        or desc["next_offset2"]["dtype"]
                        != ref["next_offset2"]["dtype"]):
                errors.append(
                    f"a2_shape_dtype_mismatch:{reference}:{label}")
    return {
        "pass": not errors,
        "errors": errors,
        "labels": sorted(states),
        "cache_keys": (descriptors[labels[0]]["cache_keys"]
                       if labels else []),
        "tensor_shapes_dtypes": {
            label: {
                "next_logits": descriptors[label]["next_logits"],
                "next_offset2": descriptors[label]["next_offset2"],
                "cache_leaves": {
                    key: descriptors[label]["cache"][key]["leaves"]
                    for key in descriptors[label]["cache_keys"]},
            } for label in labels},
    }


def tree_compare(left, right):
    """Fixed-tolerance tensor-tree comparison with strict structure checks."""
    if torch.is_tensor(left) or torch.is_tensor(right):
        if not (torch.is_tensor(left) and torch.is_tensor(right)):
            return {"structural": False, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "tensor_vs_non_tensor"}
        if left.shape != right.shape:
            return {"structural": False, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "shape_mismatch"}
        if left.dtype != right.dtype:
            return {"structural": False, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "dtype_mismatch"}
        if not bool(torch.isfinite(left).all()) or \
                not bool(torch.isfinite(right).all()):
            return {"structural": True, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "nonfinite"}
        if left.numel() == 0:
            return {"structural": True, "pass": True, "max_abs": 0.0,
                    "max_norm": 0.0, "reason": None}
        diff = (left.double() - right.double()).abs()
        denominator = ATOL + RTOL * right.double().abs()
        maximum = float(diff.max().item())
        normalized = float((diff / denominator).max().item())
        return {"structural": True,
                "pass": bool((diff <= denominator).all().item()),
                "max_abs": maximum, "max_norm": normalized,
                "reason": None}
    if type(left) is not type(right):
        return {"structural": False, "pass": False, "max_abs": None,
                "max_norm": None, "reason": "type_mismatch"}
    if isinstance(left, tuple):
        if len(left) != len(right):
            return {"structural": False, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "tuple_length"}
        rows = [tree_compare(a, b) for a, b in zip(left, right)]
    elif isinstance(left, list):
        if len(left) != len(right):
            return {"structural": False, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "list_length"}
        rows = [tree_compare(a, b) for a, b in zip(left, right)]
    elif isinstance(left, dict):
        if set(left) != set(right):
            return {"structural": False, "pass": False, "max_abs": None,
                    "max_norm": None, "reason": "dict_keys"}
        rows = [tree_compare(left[key], right[key]) for key in left]
    else:
        equal = left == right
        return {"structural": True, "pass": bool(equal),
                "max_abs": 0.0 if equal else None,
                "max_norm": 0.0 if equal else None,
                "reason": None if equal else "value_mismatch"}
    if not all(row["structural"] for row in rows):
        return {"structural": False, "pass": False, "max_abs": None,
                "max_norm": None, "reason": "nested_structural_mismatch"}
    if not rows:
        return {"structural": True, "pass": True, "max_abs": 0.0,
                "max_norm": 0.0, "reason": None}
    return {
        "structural": True,
        "pass": all(row["pass"] for row in rows),
        "max_abs": max((row["max_abs"] for row in rows
                        if row["max_abs"] is not None), default=0.0),
        "max_norm": max((row["max_norm"] for row in rows
                         if row["max_norm"] is not None), default=0.0),
        "reason": next((row["reason"] for row in rows
                        if row["reason"] is not None), None),
    }


def _compare_caches(left_state, right_state):
    left = cache_states(left_state)
    right = cache_states(right_state)
    if set(left) != set(right):
        return {"pass": False, "structural": False,
                "errors": ["cache_key_set_mismatch"]}
    rows = {}
    ok = True
    structural = True
    for key in sorted(left, key=repr):
        stats = tree_compare(left[key], right[key])
        rows[str(key)] = stats
        ok = ok and bool(stats["pass"])
        structural = structural and bool(stats["structural"])
    return {"pass": ok, "structural": structural, "errors": [],
            "keys": rows}


def _compare_tensor(left, right, name):
    stats = tree_compare(left, right)
    return stats


def same_partition_check(candidate, replay, *, require_a2=True):
    """Fixed matched-partition tolerance (unchanged 1e-4/1e-5)."""
    structure = validate_structure(
        {"candidate": candidate, "replay": replay},
        require_a2=require_a2)
    errors = list(structure["errors"])
    result = {
        "mode": "same_partition_fixed_tolerance",
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "same_tolerance_as_d0038": True,
        "structure_errors": list(structure["errors"]),
        "cache": None, "next_logits": None, "a2": None,
    }
    if structure["pass"]:
        cache = _compare_caches(candidate, replay)
        result["cache"] = cache
        result["next_logits"] = _compare_tensor(
            candidate.next_logits, replay.next_logits, "next_logits")
        if require_a2:
            result["a2"] = _compare_tensor(
                candidate.next_offset2, replay.next_offset2, "a2")
        errors.extend(cache.get("errors", []))
        for field in ("cache", "next_logits", "a2"):
            value = result[field]
            if value is None:
                continue
            if field == "cache":
                if not value.get("structural", False) or \
                        not value.get("pass", False):
                    errors.append("same_partition_cache_failure")
            elif not value.get("structural", False) or \
                    not value.get("pass", False):
                errors.append("same_partition_%s_failure" % field)
    result["errors"] = errors
    result["pass"] = bool(not errors and structure["pass"]
                          and result["cache"] is not None
                          and result["cache"]["pass"]
                          and result["next_logits"]["pass"]
                          and (not require_a2 or result["a2"]["pass"]))
    return result


def cross_partition_envelope(baseline_incremental, baseline_fresh, *,
                             require_a2=True):
    """Frozen D0038 envelope from independent baseline controls only."""
    structure = validate_structure(
        {"baseline_incremental": baseline_incremental,
         "baseline_fresh": baseline_fresh}, require_a2=require_a2)
    errors = list(structure["errors"])
    result = {
        "mode": "independent_baseline_d0038_envelope",
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "baseline_only": True,
        "candidate_or_replay_used": False,
        "structure_errors": list(structure["errors"]),
        "cache_envelopes": {}, "next_logits_envelope": None,
        "a2_envelope": None,
        "baseline_cache": {}, "baseline_next_logits": None,
        "baseline_a2": None,
    }
    if structure["pass"]:
        baseline_cache = _compare_caches(baseline_incremental,
                                         baseline_fresh)
        result["baseline_cache"] = baseline_cache
        for key, stats in (baseline_cache.get("keys") or {}).items():
            if not stats.get("structural") or stats.get("max_norm") is None:
                errors.append("baseline_cache_invalid:" + key)
            else:
                result["cache_envelopes"][key] = max(
                    1.0, float(stats["max_norm"]))
        logits = _compare_tensor(
            baseline_incremental.next_logits,
            baseline_fresh.next_logits, "baseline_logits")
        result["baseline_next_logits"] = logits
        if not logits.get("structural") or logits.get("max_norm") is None:
            errors.append("baseline_next_logits_invalid")
        else:
            result["next_logits_envelope"] = max(
                1.0, float(logits["max_norm"]))
        if require_a2:
            a2 = _compare_tensor(
                baseline_incremental.next_offset2,
                baseline_fresh.next_offset2, "baseline_a2")
            result["baseline_a2"] = a2
            if not a2.get("structural") or a2.get("max_norm") is None:
                errors.append("baseline_a2_invalid")
            else:
                result["a2_envelope"] = max(1.0, float(a2["max_norm"]))
    result["errors"] = errors
    result["pass"] = bool(not errors and structure["pass"]
                          and result["next_logits_envelope"] is not None
                          and (not require_a2 or result["a2_envelope"]
                               is not None))
    return result


def cross_partition_check(candidate, independent_incremental,
                          independent_fresh, envelope, *, require_a2=True):
    structure = validate_structure(
        {"candidate": candidate,
         "independent_incremental": independent_incremental,
         "independent_fresh": independent_fresh}, require_a2=require_a2)
    errors = list(structure["errors"])
    if not isinstance(envelope, dict) or not envelope.get("pass"):
        errors.append("envelope_invalid")
    result = {
        "mode": "independent_d0038_cross_partition",
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "structure_errors": list(structure["errors"]),
        "against_incremental": None,
        "against_fresh": None,
    }
    if structure["pass"] and isinstance(envelope, dict) and \
            envelope.get("pass"):
        checks = {}
        for name, control in (
                ("against_incremental", independent_incremental),
                ("against_fresh", independent_fresh)):
            cache = _compare_caches(candidate, control)
            logits = _compare_tensor(candidate.next_logits,
                                     control.next_logits, "next_logits")
            a2 = None
            if require_a2:
                a2 = _compare_tensor(candidate.next_offset2,
                                     control.next_offset2, "a2")
            cache_pass = True
            cache_values = {}
            for key, stats in (cache.get("keys") or {}).items():
                limit = envelope.get("cache_envelopes", {}).get(key)
                if not stats.get("structural") or limit is None or \
                        stats.get("max_norm") is None:
                    cache_pass = False
                    cache_values[key] = {"pass": False,
                                         "reason": "missing_or_invalid",
                                         "max_norm": stats.get("max_norm"),
                                         "envelope": limit}
                    continue
                passed = float(stats["max_norm"]) <= float(limit) + 1e-12
                cache_pass = cache_pass and passed
                cache_values[key] = {
                    "pass": bool(passed),
                    "max_norm": float(stats["max_norm"]),
                    "envelope": float(limit)}
            logits_limit = envelope.get("next_logits_envelope")
            logits_ok = bool(
                logits.get("structural") and logits_limit is not None
                and logits.get("max_norm") is not None
                and float(logits["max_norm"]) <= float(logits_limit) + 1e-12)
            a2_ok = True
            a2_limit = envelope.get("a2_envelope") if require_a2 else None
            if require_a2:
                a2_ok = bool(
                    a2 is not None and a2.get("structural")
                    and a2_limit is not None and a2.get("max_norm") is not None
                    and float(a2["max_norm"]) <= float(a2_limit) + 1e-12)
            checks[name] = {
                "pass": bool(cache_pass and logits_ok and a2_ok),
                "cache_pass": bool(cache_pass), "cache": cache_values,
                "logits_pass": bool(logits_ok),
                "logits_max_norm": logits.get("max_norm"),
                "logits_envelope": logits_limit,
                "a2_pass": bool(a2_ok),
                "a2_max_norm": a2.get("max_norm") if a2 else None,
                "a2_envelope": a2_limit,
            }
        result["against_incremental"] = checks["against_incremental"]
        result["against_fresh"] = checks["against_fresh"]
        for name in ("against_incremental", "against_fresh"):
            if not checks[name]["pass"]:
                errors.append("cross_partition_%s_failure" % name)
    result["errors"] = errors
    result["pass"] = bool(
        not errors and structure["pass"]
        and result["against_incremental"] is not None
        and result["against_incremental"]["pass"]
        and result["against_fresh"]["pass"])
    return result


def check_commit(candidate, replay, independent_incremental,
                 independent_fresh, *, require_a2=True):
    same = same_partition_check(candidate, replay, require_a2=require_a2)
    envelope = cross_partition_envelope(independent_incremental,
                                        independent_fresh,
                                        require_a2=require_a2)
    cross = cross_partition_check(candidate, independent_incremental,
                                  independent_fresh, envelope,
                                  require_a2=require_a2)
    errors = []
    if not same["pass"]:
        errors.extend(same["errors"] or ["same_partition_failure"])
    if not envelope["pass"]:
        errors.extend(envelope["errors"] or ["envelope_failure"])
    if not cross["pass"]:
        errors.extend(cross["errors"] or ["cross_partition_failure"])
    return {
        "pass": bool(same["pass"] and envelope["pass"] and cross["pass"]),
        "errors": errors,
        "require_a2": bool(require_a2),
        "same_partition": same,
        "cross_partition_envelope": envelope,
        "cross_partition": cross,
    }


# ---------------------------------------------------------------------------
# Actual aligned per-commit traces


def validate_trace_alignment(trace, prompt_length, replay_by_length=None):
    errors = []
    events = []
    calls = []
    tokens = []
    if not isinstance(trace, dict):
        return {"pass": False, "errors": ["trace_not_object"]}
    events = trace.get("events") or []
    calls = trace.get("calls") or []
    tokens = [int(token) for token in (trace.get("tokens") or [])]
    if not events:
        errors.append("missing_events")
    if not calls:
        errors.append("missing_calls")
    if not tokens:
        errors.append("missing_tokens")
    for index, call in enumerate(calls):
        role = call.get("role")
        if not role or role == "unset" or role not in TRACE_ROLES:
            errors.append(f"call_{index}_unexplicit_role:{role}")
        if not call.get("tokens"):
            errors.append(f"call_{index}_empty_tokens")
    cumulative = 0
    consumed = []
    aligned = []
    for index, event in enumerate(events):
        round_number = event.get("round")
        if round_number != index + 1:
            errors.append(f"event_{index}_round_mismatch")
        committed = tuple(int(x) for x in (event.get("committed") or ()))
        if not committed:
            errors.append(f"event_{index}_empty_commit")
        consumed.extend(committed)
        cumulative += len(committed)
        state = event.get("state")
        if state is None:
            errors.append(f"event_{index}_missing_state")
            state_length = None
        else:
            state_length = getattr(state, "length", None)
            if state_length != int(prompt_length) + cumulative:
                errors.append(f"event_{index}_state_length_misaligned")
        role = event.get("role")
        if not role or role == "unset" or role not in TRACE_ROLES:
            errors.append(f"event_{index}_unexplicit_role:{role}")
        replay_ok = None
        if replay_by_length is not None:
            key = int(prompt_length) + cumulative
            replay_state = replay_by_length.get(key)
            if replay_state is None:
                errors.append(f"event_{index}_missing_replay_state:{key}")
                replay_ok = False
            else:
                replay_ok = getattr(replay_state, "length", None) == key
                if not replay_ok:
                    errors.append(
                        f"event_{index}_replay_length_misaligned:{key}")
        aligned.append({
            "index": index, "round": index + 1, "role": role,
            "committed_length": len(committed),
            "committed_tokens": list(committed),
            "cumulative_committed": cumulative,
            "expected_state_length": int(prompt_length) + cumulative,
            "state_length": state_length,
            "replay_present": (None if replay_by_length is None
                               else replay_ok),
        })
    if consumed != tokens:
        errors.append("commit_tokens_do_not_match_trace_tokens")
    if cumulative != len(tokens):
        errors.append("commit_total_does_not_match_trace_length")
    if len(calls) < 1 + len(events):
        # Not every event requires a distinct call (bonus events can share),
        # but roles must be explicit and calls actually exist.
        pass
    return {
        "pass": not errors,
        "errors": errors,
        "prompt_length": int(prompt_length),
        "aligned_events": len(aligned),
        "calls": len(calls),
        "explicit_call_roles": all(
            call.get("role") not in (None, "unset") and
            call.get("role") in TRACE_ROLES for call in calls),
        "events": aligned,
    }


def independent_state(model, prompt, committed, *, fresh):
    from splot.fast_decode import DeviceRunner
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,))
    if fresh:
        return runner.advance(None, list(prompt) + list(committed))
    state = runner.advance(None, list(prompt))
    for token in committed:
        state = runner.advance(state, [int(token)])
    return state


def repaired_oracle_trace(model, prompt, budget=4, trace_name="stable"):
    import t0105_eval as t5
    from splot.fast_decode import DeviceRunner
    runner = t5.RoutedRunner(DeviceRunner(
        model, loops=2, readouts=(2,), offset2_depths=(2,)))
    if trace_name == "stable":
        trace = t5.traced_stable(runner, list(prompt), int(budget))
    elif trace_name == "d2":
        trace = t5.traced_d2(runner, list(prompt), int(budget))
    else:
        raise ValueError("unknown trace name")
    replay_by_length = t5.replay_partition_states(
        model, list(prompt), trace["calls"])
    alignment = validate_trace_alignment(
        trace, len(prompt), replay_by_length=replay_by_length)
    commits = []
    consumed = []
    for index, event in enumerate(trace["events"]):
        committed = tuple(int(x) for x in event["committed"])
        consumed.extend(committed)
        cumulative = len(consumed)
        candidate = event["state"]
        replay = replay_by_length.get(len(prompt) + cumulative)
        baseline_inc = independent_state(model, prompt, consumed, fresh=False)
        baseline_fresh = independent_state(model, prompt, consumed, fresh=True)
        report = check_commit(candidate, replay, baseline_inc,
                              baseline_fresh, require_a2=True)
        same = report["same_partition"]
        envelope = report["cross_partition_envelope"]
        cross = report["cross_partition"]
        commits.append({
            "index": index, "round": event.get("round"),
            "role": event.get("role"), "committed_length": len(committed),
            "cumulative_committed": cumulative,
            "state_length": getattr(candidate, "length", None),
            "replay_present": replay is not None,
            "pass": report["pass"],
            "errors": report["errors"],
            "same_partition": {
                "pass": same["pass"],
                "next_logits_max_norm": (
                    same["next_logits"] or {}).get("max_norm"),
                "a2_max_norm": (same["a2"] or {}).get("max_norm"),
                "cache_max_norm": max(
                    (row.get("max_norm") or 0.0 for row in
                     ((same["cache"] or {}).get("keys") or {}).values()),
                    default=0.0),
                "tolerance": same["tolerance"],
            },
            "cross_partition_envelope": {
                "pass": envelope["pass"],
                "baseline_only": envelope["baseline_only"],
                "next_logits_envelope": envelope.get(
                    "next_logits_envelope"),
                "a2_envelope": envelope.get("a2_envelope"),
                "cache_envelopes": envelope.get("cache_envelopes"),
            },
            "cross_partition": {
                "pass": cross["pass"],
                "against_incremental": (
                    None if cross["against_incremental"] is None else {
                        key: cross["against_incremental"].get(key)
                        for key in ("pass", "logits_pass", "logits_max_norm",
                                    "logits_envelope", "a2_pass",
                                    "a2_max_norm", "a2_envelope",
                                    "cache_pass")}),
                "against_fresh": (
                    None if cross["against_fresh"] is None else {
                        key: cross["against_fresh"].get(key)
                        for key in ("pass", "logits_pass", "logits_max_norm",
                                    "logits_envelope", "a2_pass",
                                    "a2_max_norm", "a2_envelope",
                                    "cache_pass")}),
            },
        })
    partition_calls = [
        {"role": call.get("role"), "start": call.get("start"),
         "tokens": [int(token) for token in (call.get("tokens") or ())],
         "end": call.get("end")}
        for call in trace["calls"]]
    partition_signature = __import__("hashlib").sha256(
        json.dumps(partition_calls, sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode("utf-8")).hexdigest()
    return {
        "trace": trace_name, "budget": int(budget),
        "alignment": alignment,
        "commits": commits,
        "partition_signature": partition_signature,
        "partition_call_count": len(partition_calls),
        "all_commits_pass": all(item["pass"] for item in commits),
        "all_passed": bool(alignment["pass"] and commits
                           and all(item["pass"] for item in commits)),
    }


# ---------------------------------------------------------------------------
# Synthetic perturbation checks and operator caveat


def _make_state(seed=3, value=1.0, keys=("P", "C")):
    generator = torch.Generator().manual_seed(int(seed))
    states = {}
    for key in keys:
        if key == "P":
            k = torch.randn(4, 2, 2, generator=generator) * 0.2 + value
            v = torch.randn(4, 2, 2, generator=generator) * 0.2 + value
            states[("P", 0, 0)] = (k, v)
        else:
            states[("C", 1, 0)] = (
                torch.randn(4, 2, 2, generator=generator) * 0.2 + value,)
    logits = (torch.randn(6, generator=generator) * 0.2 + value).reshape(1, 6)
    a2 = (torch.randn(6, generator=generator) * 0.2 + value).reshape(1, 6)
    return SimpleNamespace(cache=SimpleNamespace(states=states),
                           next_logits=logits, next_offset2=a2)


def _clone_state(state):
    return SimpleNamespace(
        cache=SimpleNamespace(states=copy.deepcopy(state.cache.states)),
        next_logits=state.next_logits.clone(),
        next_offset2=state.next_offset2.clone())


def perturbation_checks():
    base_fresh = _make_state(seed=5, value=1.0)
    base_inc = _clone_state(base_fresh)
    # Baseline drift is small enough to keep the frozen envelope modest.
    for key, value in base_inc.cache.states.items():
        base_inc.cache.states[key] = tuple(
            tensor + 1e-5 for tensor in value)
    base_inc.next_logits = base_inc.next_logits + 1e-5
    base_inc.next_offset2 = base_inc.next_offset2 + 1e-5
    candidate = _clone_state(base_inc)
    replay = _clone_state(candidate)
    fresh = _clone_state(base_fresh)
    incremental = _clone_state(base_inc)
    normal = check_commit(candidate, replay, incremental, fresh)
    rows = []

    def case(name, fn, expected_pass=False):
        mutated = fn()
        report = check_commit(**mutated)
        rows.append({
            "case": name, "expected_pass": bool(expected_pass),
            "actual_pass": bool(report["pass"]),
            "errors": report["errors"][:8],
            "as_expected": bool(bool(report["pass"]) == bool(expected_pass)),
        })

    def clone_all():
        return {
            "candidate": _clone_state(candidate),
            "replay": _clone_state(replay),
            "independent_incremental": _clone_state(incremental),
            "independent_fresh": _clone_state(fresh),
        }

    def missing_candidate_a2():
        values = clone_all()
        values["candidate"].next_offset2 = None
        return values
    case("missing_candidate_a2", missing_candidate_a2)

    def nan_candidate_a2():
        values = clone_all()
        values["candidate"].next_offset2[
            values["candidate"].next_offset2[0, 0].item() ==
            values["candidate"].next_offset2[0, 0].item()] = float("nan")
        return values
    case("nonfinite_candidate_a2", nan_candidate_a2)

    def nonfinite_control_a2():
        values = clone_all()
        values["independent_fresh"].next_offset2 = (
            values["independent_fresh"].next_offset2 * float("inf"))
        return values
    case("nonfinite_control_a2", nonfinite_control_a2)

    def missing_control_a2():
        values = clone_all()
        values["independent_incremental"].next_offset2 = None
        return values
    case("missing_control_a2", missing_control_a2)

    def wrong_a2_shape():
        values = clone_all()
        values["candidate"].next_offset2 = torch.zeros(1, 5)
        return values
    case("wrong_a2_shape", wrong_a2_shape)

    def wrong_state_dtype():
        values = clone_all()
        original = values["candidate"].cache.states[("P", 0, 0)]
        values["candidate"].cache.states[("P", 0, 0)] = (
            original[0].double(), original[1])
        return values
    case("wrong_cache_dtype", wrong_state_dtype)

    def extra_cache_key():
        values = clone_all()
        values["candidate"].cache.states[("Q", 9, 9)] = (
            torch.zeros(1, 2, 2),)
        return values
    case("extra_cache_key", extra_cache_key)

    def perturb_candidate_cache():
        values = clone_all()
        original = values["candidate"].cache.states[("C", 1, 0)]
        values["candidate"].cache.states[("C", 1, 0)] = (
            original[0] + 0.01,)
        return values
    case("perturbed_cache_beyond_tolerance", perturb_candidate_cache)

    def perturb_candidate_a2():
        values = clone_all()
        values["candidate"].next_offset2 = (
            values["candidate"].next_offset2 + 10.0)
        return values
    case("perturbed_a2_beyond_envelope", perturb_candidate_a2)

    def missing_replay():
        values = clone_all()
        values["replay"] = None
        return values
    case("missing_replay_state", missing_replay)

    # Independent-envelope non-inflation demonstration: candidate and replay
    # are identical, but both drift far from independent controls while the
    # independent baseline drift is small.  A comparator that includes the
    # candidate/replay-vs-incremental distance as tolerance would accept.
    baseline_small_fresh = _make_state(seed=7, value=2.0)
    baseline_small_inc = _clone_state(baseline_small_fresh)
    for key, value in baseline_small_inc.cache.states.items():
        baseline_small_inc.cache.states[key] = tuple(
            tensor + 1e-5 for tensor in value)
    baseline_small_inc.next_logits = baseline_small_inc.next_logits + 1e-5
    baseline_small_inc.next_offset2 = baseline_small_inc.next_offset2 + 1e-5
    far_candidate = _clone_state(baseline_small_inc)
    for key, value in far_candidate.cache.states.items():
        far_candidate.cache.states[key] = tuple(
            tensor + 5.0 for tensor in value)
    far_candidate.next_logits = far_candidate.next_logits + 5.0
    far_candidate.next_offset2 = far_candidate.next_offset2 + 5.0
    far_replay = _clone_state(far_candidate)
    no_inflation = check_commit(far_candidate, far_replay,
                                baseline_small_inc, baseline_small_fresh)
    envelope_a2 = no_inflation["cross_partition_envelope"]["a2_envelope"]
    replay_vs_inc_norm = tree_compare(
        far_replay.next_offset2,
        baseline_small_inc.next_offset2)["max_norm"]
    rows.append({
        "case": "self_derived_comparator_not_inflating",
        "expected_pass": False,
        "actual_pass": bool(no_inflation["pass"]),
        "as_expected": not no_inflation["pass"],
        "envelope_from_independent_baseline_a2": envelope_a2,
        "candidate_replay_a2_max_abs": tree_compare(
            far_candidate.next_offset2,
            far_replay.next_offset2)["max_abs"],
        "replay_vs_incremental_a2_max_norm": replay_vs_inc_norm,
        "comparator_including_replay_vs_inc_would_be": max(
            1.0, float(replay_vs_inc_norm or 0.0)),
        "errors": no_inflation["errors"][:8],
    })

    # High independent baseline drift legitimately raises only the frozen
    # independent envelope, allowing a candidate within that drift.
    high_fresh = _make_state(seed=9, value=1.0)
    high_inc = _clone_state(high_fresh)
    for key, value in high_inc.cache.states.items():
        high_inc.cache.states[key] = tuple(
            tensor + 0.5 for tensor in value)
    high_inc.next_logits = high_inc.next_logits + 0.5
    high_inc.next_offset2 = high_inc.next_offset2 + 0.5
    mid_candidate = _clone_state(high_fresh)
    for key, value in mid_candidate.cache.states.items():
        mid_candidate.cache.states[key] = tuple(
            tensor + 0.25 for tensor in value)
    mid_candidate.next_logits = mid_candidate.next_logits + 0.25
    mid_candidate.next_offset2 = mid_candidate.next_offset2 + 0.25
    high_envelope = cross_partition_envelope(high_inc, high_fresh)
    high_commit = check_commit(mid_candidate, _clone_state(mid_candidate),
                               high_inc, high_fresh)
    rows.append({
        "case": "high_independent_baseline_drift_raises_envelope",
        "expected_pass": True,
        "actual_pass": bool(high_commit["pass"]),
        "as_expected": bool(high_commit["pass"]),
        "independent_a2_envelope": high_envelope["a2_envelope"],
        "candidate_vs_incremental_a2_max_norm": high_commit[
            "cross_partition"]["against_incremental"]["a2_max_norm"],
        "candidate_vs_fresh_a2_max_norm": high_commit[
            "cross_partition"]["against_fresh"]["a2_max_norm"],
        "errors": high_commit["errors"],
    })
    return {
        "normal_check": {
            "pass": normal["pass"],
            "errors": normal["errors"],
            "same_partition_tolerance": normal["same_partition"]["tolerance"],
            "baseline_envelope_a2": normal["cross_partition_envelope"][
                "a2_envelope"],
        },
        "cases": rows,
        "all_as_expected": bool(normal["pass"] and all(
            row["as_expected"] for row in rows)),
    }


def operator_observation_fixture(seed=42):
    import t0102_eval as t2
    import t0106_a as t106
    from splot.fast_decode import DeviceRunner
    model = t2.tiny_model(seed)
    runner = DeviceRunner(model, loops=2, readouts=(2,),
                          offset2_depths=(2,))
    before = runner.advance(None, [1, 3, 4, 5])
    report = t106.operator_divergence(model, before, [6, 7])
    return {
        "fixture_only": True,
        "observed_hook_output_only": True,
        "proven_arithmetic_root": False,
        "first_operator": report.get("first_operator"),
        "operator_differences_count": len(
            report.get("operator_differences", [])),
        "state_max_norm": report.get("state_max_norm"),
        "note": ("Observed hook output on a tiny fixture only; this does "
                 "not prove an arithmetic root cause and does not alter the "
                 "historical T0106 observed prelude GQA hook result."),
    }


def run_stage_c(seed=42, budget=4):
    started = time.time()
    import t0102_eval as t2
    torch.set_num_threads(1)
    model = t2.tiny_model(seed)
    prompt = [t2.BOS] + [(index % 61) + 2 for index in range(7)]
    with torch.inference_mode():
        stable = repaired_oracle_trace(model, prompt, budget=budget,
                                       trace_name="stable")
        d2 = repaired_oracle_trace(model, prompt, budget=budget,
                                   trace_name="d2")
        perturbations = perturbation_checks()
        operator = operator_observation_fixture(seed=seed)
    checks = {
        "aligned_per_commit_traces": bool(
            stable["alignment"]["pass"] and d2["alignment"]["pass"]
            and stable["all_passed"] and d2["all_passed"]),
        "missing_or_nonfinite_a2_fails": all(
            row["as_expected"] for row in perturbations["cases"]),
        "separate_tolerance_and_independent_envelope": bool(
            perturbations["normal_check"]["pass"]
            and perturbations["normal_check"]["same_partition_tolerance"][
                "atol"] == ATOL
            and perturbations["normal_check"]["same_partition_tolerance"][
                "rtol"] == RTOL
            and any(row["case"] == "self_derived_comparator_not_inflating"
                    and row["as_expected"]
                    for row in perturbations["cases"])),
        "operator_observed_not_proven_root": bool(
            operator["observed_hook_output_only"]
            and operator["proven_arithmetic_root"] is False),
    }
    report = {
        "schema": SCHEMA,
        "fixture_only": True,
        "real_checkpoint_loaded": False,
        "accelerator_used": False,
        "timing_claimed": False,
        "architecture_claim": False,
        "seed": int(seed),
        "budget": int(budget),
        "traces": {"stable": stable, "d2": d2},
        "perturbations": perturbations,
        "operator_observation": operator,
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "no_real_weight_or_timing_claim": True,
        "started_utc": utc(started),
        "elapsed_seconds": time.time() - started,
        "finished_utc": utc(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "cpu",
            "mps_used": False,
        },
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True,
                        help="explicit output JSON path (required)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4)
    args = parser.parse_args(argv)
    report = run_stage_c(seed=args.seed, budget=args.budget)
    write_json_atomic(args.out, report)
    print(json.dumps({"all_checks_pass": report["all_checks_pass"],
                      "checks": report["checks"]}, sort_keys=True))
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
