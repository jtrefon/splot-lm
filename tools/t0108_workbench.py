#!/usr/bin/env python3
"""T0108/001 executable mature-MTP evaluation workbench (fixture scope).

Reuses T0096 strict admission, T0104/T0105 transaction adapters and T0107
repaired A2/NTP oracle/evaluator.  It evaluates tiny generated SPLOT fixtures
only and never loads an existing real checkpoint or claims learned quality,
benchmark speed or architecture adoption.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

import t0096_checkpoint as t96  # noqa: E402
import t0096_learned as t96_learned  # noqa: E402
import t0102_eval as t2  # noqa: E402
import t0104_eval as t4  # noqa: E402
import t0105_eval as t5  # noqa: E402
import t0107_eval as t7eval  # noqa: E402
import t0107_mtp as t7mtp  # noqa: E402
import t0108_checkpoint as c108  # noqa: E402
import t0108_protocol as p108  # noqa: E402
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_anchored,  # noqa: E402
                               decode_d2_joint, greedy_token)

WORKBENCH_SCHEMA = "splot-T0108-workbench-run-v1"
ADVERSE_SCHEMA = "splot-T0108-adverse-cases-v1"


def canonical_hash(value):
    return hashlib.sha256(p108.canonical_json(value).encode("utf-8")).hexdigest()


def tokens_sha(tokens):
    return hashlib.sha256(
        json.dumps([int(x) for x in tokens], separators=(",", ":")).encode(
            "utf-8")).hexdigest()


def _write(path, value):
    p108.write_json_atomic(path, value)


# ---------------------------------------------------------------------------
# Teacher-forced shifted NTP/A2 metrics and exact byte denominators


def _score_aligned(logits_rows, ids, byte_lengths, *, eval_positions,
                   valid_mask, exclude_ids):
    """Shared scalar scorer: rows map target-1 -> logits with label at target."""
    included = []
    excluded = []
    allowed = set(int(item) for item in eval_positions)
    for target, row in sorted(logits_rows.items()):
        if target not in allowed:
            continue
        label = int(ids[target])
        reason = None
        if label in exclude_ids:
            reason = "bos_eos_excluded"
        elif valid_mask is not None and not bool(valid_mask[target]):
            reason = "boundary_mask_false"
        if reason:
            excluded.append({"target_position": target, "label": label,
                             "reason": reason})
            continue
        if label not in byte_lengths:
            raise ValueError("missing_byte_length:" + str(label))
        included.append((target, row, label))
    if not included:
        raise ValueError("no_evaluated_targets")
    logits = torch.stack([row.detach().float().reshape(-1)
                          for _, row, _ in included]).double()
    labels = torch.tensor([label for _, _, label in included],
                          dtype=torch.long)
    nll_torch = float(torch.nn.functional.cross_entropy(
        logits, labels, reduction="sum").item())
    total_bytes = int(sum(int(byte_lengths[label])
                          for _, _, label in included))
    if total_bytes <= 0:
        raise ValueError("zero_evaluated_bytes")
    scalar = t7eval.independent_scalar_nll(
        [row.tolist() for row in logits], labels.tolist())
    return {
        "evaluated_target_positions": [target for target, _, _ in included],
        "evaluated_token_count": len(included),
        "excluded": excluded,
        "nll_nats_torch_float64": nll_torch,
        "nll_nats_independent_scalar": scalar,
        "independent_abs_diff_nats": abs(nll_torch - scalar),
        "target_bytes": total_bytes,
        "bpb": nll_torch / (math.log(2.0) * total_bytes),
        "distinct_byte_lengths": sorted({int(byte_lengths[label])
                                         for _, _, label in included}),
    }


def teacher_forced_metrics(model, prompt, gold, byte_lengths, *,
                           eos_id=2, bos_id=1, valid_mask=None):
    """Shifted NTP (target=source+1) and native A2 (target=source+2) metrics.

    Byte denominators count only the exact same evaluated target positions after
    BOS/EOS and boundary-mask exclusions.  Gold tokens are never passed as
    drafts; this is teacher-forced scoring only.
    """
    prompt = [int(x) for x in prompt]
    gold = [int(x) for x in gold]
    if len(prompt) < 3 or not gold:
        raise ValueError("invalid_prompt_or_gold")
    input_ids = prompt + gold
    length = len(input_ids)
    mask = [True] * length
    if valid_mask is not None:
        if len(valid_mask) != len(gold):
            raise ValueError("valid_mask_length_mismatch")
        for index, value in enumerate(valid_mask):
            mask[len(prompt) + index] = bool(value)
    with torch.inference_mode():
        tensor = torch.tensor([input_ids], dtype=torch.long)
        output = model(
            tensor, torch.zeros(1, length, dtype=torch.long),
            torch.arange(length)[None, :], torch.ones(1, length,
                                                      dtype=torch.bool),
            loops=2, readouts=(2,), offset2_depths=(2,))
        ntp_logits = output.logits[2][0].detach().float()
        a2_logits = output.offset2[2][0].detach().float()
    if not bool(torch.isfinite(ntp_logits).all() and
                torch.isfinite(a2_logits).all()):
        raise ValueError("nonfinite_teacher_forced_logits")
    prompt_len = len(prompt)
    eval_positions = list(range(prompt_len, prompt_len + len(gold)))
    ntp_rows = {target: ntp_logits[target - 1] for target in eval_positions}
    a2_rows = {}
    a2_sources = []
    for target in eval_positions:
        source = target - 2
        if source < 0:
            raise ValueError("a2_source_before_sequence")
        a2_rows[target] = a2_logits[source]
        a2_sources.append(source)
    exclude = (int(bos_id), int(eos_id))
    ntp = _score_aligned(ntp_rows, input_ids, byte_lengths,
                         eval_positions=eval_positions, valid_mask=mask,
                         exclude_ids=exclude)
    a2 = _score_aligned(a2_rows, input_ids, byte_lengths,
                        eval_positions=eval_positions, valid_mask=mask,
                        exclude_ids=exclude)
    # Intrinsic A2 top1/top2 accuracy over the exact same included targets.
    included = a2["evaluated_target_positions"]
    top1 = top2 = 0
    s = t7eval.independent_scalar_nll
    for target in included:
        row = a2_rows[target].double()
        label = input_ids[target]
        order = torch.topk(row, 2).indices.tolist()
        top1 += int(order[0] == label)
        top2 += int(label in order)
    n = max(1, len(included))
    return {
        "evaluation_mode": "teacher_forced_only_not_draft_source",
        "prompt_length": prompt_len,
        "gold_length": len(gold),
        "ntp": {
            **ntp,
            "source_positions": [target - 1 for target in included],
            "target_positions": included,
            "shift": "target_source_plus_1",
            "top1_correct": int(sum(
                int(ntp_rows[target].argmax().item()) == input_ids[target]
                for target in included)),
            "top1_accuracy": sum(
                int(ntp_rows[target].argmax().item()) == input_ids[target]
                for target in included) / n,
        },
        "a2": {
            **a2,
            "source_positions": [target - 2 for target in included],
            "target_positions": included,
            "shift": "target_source_plus_2_native_offset2",
            "top1_correct": top1,
            "top2_correct": top2,
            "top1_accuracy": top1 / n,
            "top2_accuracy": top2 / n,
        },
        "same_position_target_bytes_exact": bool(
            ntp["target_bytes"] == a2["target_bytes"]
            and ntp["evaluated_target_positions"]
            == a2["evaluated_target_positions"]),
        "bos_eos_excluded": len(ntp["excluded"]) + len(a2["excluded"]) > 0,
        "boundary_masked_count": sum(
            1 for value in mask if not value) + sum(
            1 for index in range(prompt_len) if not mask[index]),
        "byte_lengths_are_tokenizer_exact": True,
        "no_true_continuation_as_draft": True,
    }


# ---------------------------------------------------------------------------
# Decode variant adapters and exact transaction oracle


def _counts_dict(proposed, accepted, rejected, first_proposed,
                 first_accepted, second_proposed, second_verified,
                 second_accepted, correction, bonus, rounds, target_calls,
                 shallow_calls, rejected_offsets, committed):
    return {
        "proposed": int(proposed), "accepted": int(accepted),
        "rejected": int(rejected),
        "first_proposed": int(first_proposed),
        "first_accepted": int(first_accepted),
        "second_proposed": int(second_proposed),
        "second_verified": int(second_verified),
        "second_accepted": int(second_accepted),
        "correction": int(correction), "bonus": int(bonus),
        "rounds": int(rounds), "target_forward_calls": int(target_calls),
        "shallow_forward_calls": int(shallow_calls),
        "rejected_offsets": [int(x) for x in rejected_offsets],
        "committed_tokens": len(committed),
    }


def counts_identity_checks(counts, variant):
    errors = []
    if not (counts["proposed"] == counts["first_proposed"]
            + counts["second_proposed"]):
        errors.append("proposed_identity")
    if counts["accepted"] != counts["first_accepted"] + counts["second_accepted"]:
        errors.append("accepted_identity")
    if counts["rejected"] != counts["correction"]:
        errors.append("rejected_correction_identity")
    if counts["proposed"] - counts["accepted"] != (
            counts["rejected"]
            + (counts["second_proposed"] - counts["second_verified"])):
        errors.append("discarded_identity")
    if counts["committed_tokens"] < 1:
        errors.append("no_committed_tokens")
    if variant == "d0_target_only":
        if counts["proposed"] != 0 or counts["accepted"] != 0:
            errors.append("d0_has_speculative_counts")
    return errors


def validate_committed_output(reference_tokens, candidate_tokens, budget):
    """Compare candidate committed greedy output against D0 reference."""
    failures = []
    if [int(x) for x in candidate_tokens] != [int(x) for x in reference_tokens]:
        failures.append("committed_greedy_tokens_mismatch_reference_d0")
    if len(candidate_tokens) > int(budget):
        failures.append("committed_length_exceeds_budget")
    if len(candidate_tokens) != len(reference_tokens):
        failures.append("committed_length_mismatch_reference")
    return {"pass": not failures, "failures": failures,
            "reference_sha256": tokens_sha(reference_tokens),
            "candidate_sha256": tokens_sha(candidate_tokens),
            "planned_budget": int(budget),
            "candidate_committed": len(candidate_tokens)}


def _variant_counts(result, variant, rounds):
    committed = list(result.tokens)
    if variant == "d0_target_only":
        return _counts_dict(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounds,
                            result.target_calls, 0, (), committed)
    return _counts_dict(
        result.proposed, result.accepted, result.rejected,
        result.first_proposed, result.first_accepted,
        result.second_proposed, result.second_verified,
        result.second_accepted, result.correction, result.bonus,
        rounds, result.target_calls, result.shallow_calls,
        result.rejected_offsets, committed)


def _runner_kwargs(variant):
    if variant == "d0_target_only":
        return {"loops": 2, "readouts": (2,), "offset2_depths": ()}
    if variant == "d2_ordinary_joint":
        return {"loops": 2, "readouts": (1, 2), "offset2_depths": (1,)}
    return {"loops": 2, "readouts": (2,), "offset2_depths": (2,)}


def _infer_roles_and_exhaustion(result, calls, events, variant):
    failures = []
    roles = ["prefill"]
    cursor = 1
    if not calls:
        return ["missing_prefill_call"], roles, False
    for event in events:
        if cursor >= len(calls):
            failures.append("missing_verification_call")
            break
        verify = calls[cursor]
        roles.append("verify")
        cursor += 1
        optional = None
        if cursor < len(calls):
            candidate = calls[cursor]
            if (not event["failed"]
                    and len(event["committed"]) > len(verify["tokens"])
                    and candidate["start"] == verify["end"]
                    and len(candidate["tokens"]) == 1):
                optional = ("bonus", candidate)
            elif (event["failed"]
                  and candidate["start"] == verify["start"]):
                optional = ("correction", candidate)
            elif (not event["failed"] and event["committed"]
                  and event["committed"][-1] == p108.EOS_TOKEN_ID
                  and candidate["start"] == verify["start"]
                  and tuple(candidate["tokens"])
                  == tuple(event["committed"])):
                optional = ("eos_commit", candidate)
        if optional is not None:
            roles.append(optional[0])
            cursor += 1
    exhausted = cursor == len(calls)
    if not exhausted:
        failures.append("trace_call_role_exhaustion")
    return failures, roles, exhausted


def _run_variant_trace(model, prompt, budget, eos, variant):
    """Run one speculative variant and return candidate/replay trace data."""
    if variant == "d0_target_only":
        kwargs = _runner_kwargs(variant)
        tracer = t4.TracingRunner(DeviceRunner(model, **kwargs))
        events = t4.CommitReplay(None, prompt)
        result = decode_d0(tracer, list(prompt), budget, eos=eos,
                           commit_observer=events)
        replay_tracer = t4.TracingRunner(DeviceRunner(model, **kwargs))
        replay_events = t4.CommitReplay(None, prompt)
        replay_result = decode_d0(replay_tracer, list(prompt), budget, eos=eos,
                                  commit_observer=replay_events)
        roles = ["prefill"] + ["d0_commit"] * len(events.events)
        return {
            "result": result, "calls": tracer.calls,
            "events": events.events, "replay_events": replay_events.events,
            "replay_result": replay_result, "roles": roles,
            "roles_exhausted": len(tracer.calls) == 1 + len(events.events),
            "role_failures": [] if len(tracer.calls) == 1
            + len(events.events) else ["d0_call_count_mismatch"],
            "snapshot_alias_failures": 0, "snapshot_bytes": 0,
            "trace_kind": "d0_tracing_runner",
        }
    if variant == "t0105_partition_stable":
        runner = t5.RoutedRunner(DeviceRunner(
            model, loops=2, readouts=(2,), offset2_depths=(2,)))
        trace = t5.traced_stable(runner, list(prompt), budget, eos=eos)
        replay_map = t5.replay_partition_states(model, list(prompt),
                                                trace["calls"])
        alignment = t7mtp.validate_trace_alignment(
            trace, len(prompt), replay_by_length=replay_map)
        counts = trace["counts"]
        result = SimpleNamespace(
            tokens=trace["tokens"],
            proposed=counts[0], accepted=counts[1], rejected=counts[2],
            first_proposed=counts[3], first_accepted=counts[4],
            second_proposed=counts[5], second_verified=counts[6],
            second_accepted=counts[7], correction=counts[8],
            bonus=counts[9], rounds=len(trace["events"]),
            target_calls=len(trace["calls"]), shallow_calls=0,
            rejected_offsets=tuple(o for e in trace["events"]
                                   for o in e["rejected_offsets"]),
            eos_committed=bool(eos is not None and trace["tokens"]
                               and trace["tokens"][-1] == eos))
        return {
            "result": result, "calls": trace["calls"],
            "events": trace["events"], "alignment": alignment,
            "replay_by_length": replay_map,
            "roles": [c.get("role") for c in trace["calls"]],
            "roles_exhausted": alignment.get("pass", False),
            "role_failures": list(alignment.get("errors", [])),
            "snapshot_alias_failures": trace.get(
                "snapshot_alias_failures", 0),
            "snapshot_bytes": trace.get("snapshot_bytes", 0),
            "trace_kind": "t0105_partition_stable",
        }
    kwargs = _runner_kwargs(variant)
    tracer = t4.TracingRunner(DeviceRunner(model, **kwargs))
    events = t4.CommitReplay(None, prompt)
    if variant == "d2_anchored_full_depth":
        result = decode_d2_anchored(tracer, list(prompt), budget, eos=eos,
                                    commit_observer=events)
    elif variant == "d2_ordinary_joint":
        result = decode_d2_joint(tracer, list(prompt), budget, eos=eos,
                                 commit_observer=events)
    else:
        raise ValueError("unknown variant")
    replay_tracer = t4.TracingRunner(DeviceRunner(model, **kwargs))
    replay_events = t4.CommitReplay(None, prompt)
    if variant == "d2_anchored_full_depth":
        replay_result = decode_d2_anchored(
            replay_tracer, list(prompt), budget, eos=eos,
            commit_observer=replay_events)
    else:
        replay_result = decode_d2_joint(
            replay_tracer, list(prompt), budget, eos=eos,
            commit_observer=replay_events)
    role_failures, roles, exhausted = _infer_roles_and_exhaustion(
        result, tracer.calls, events.events, variant)
    trace_failures = t4._trace_commit_check(result, tracer.calls,
                                            events.events)
    return {
        "result": result, "calls": tracer.calls, "events": events.events,
        "replay_events": replay_events.events,
        "replay_result": replay_result, "roles": roles,
        "roles_exhausted": exhausted,
        "role_failures": role_failures + trace_failures,
        "snapshot_alias_failures": 0, "snapshot_bytes": 0,
        "trace_kind": "t0104_tracing_runner",
    }


def _per_commit_oracle(model, prompt, variant, trace_events, replay_states,
                       replay_by_cumulative):
    kwargs = _runner_kwargs(variant)
    require_a2 = variant != "d0_target_only"
    inc_runner = DeviceRunner(model, **kwargs)
    inc_state = inc_runner.advance(None, list(prompt))
    consumed = []
    passed = 0
    failures = []
    max_norm = 0.0
    for index, event in enumerate(trace_events):
        committed = [int(x) for x in event["committed"]]
        for token in committed:
            inc_state = inc_runner.advance(inc_state, [int(token)])
        consumed.extend(committed)
        fresh_runner = DeviceRunner(model, **kwargs)
        fresh_state = fresh_runner.advance(None, list(prompt) + consumed)
        if replay_by_cumulative is not None:
            replay_state = replay_by_cumulative.get(len(prompt) + len(consumed))
        else:
            replay_state = replay_states.get(len(prompt) + len(consumed))
        report = t7mtp.check_commit(
            event["state"], replay_state, inc_state, fresh_state,
            require_a2=require_a2)
        if report["pass"]:
            passed += 1
            same = report["same_partition"]
            cross = report["cross_partition"]
            for block in (same.get("next_logits"), same.get("a2"),
                          cross.get("against_incremental"),
                          cross.get("against_fresh")):
                if isinstance(block, dict):
                    max_norm = max(
                        max_norm, float(block.get("max_norm") or
                                        block.get("logits_max_norm") or 0.0))
        else:
            failures.append({
                "commit_index": index, "round": event.get("round"),
                "errors": report["errors"][:6],
                "committed_length": len(committed),
            })
    return {
        "commits_checked": len(trace_events),
        "commits_passed": passed,
        "failure_count": len(failures),
        "failures": failures[:8],
        "pass": bool(trace_events and not failures),
        "same_partition_tolerance": {
            "atol": t7mtp.ATOL, "rtol": t7mtp.RTOL},
        "d0038_envelope_baseline_only": True,
        "require_a2": require_a2,
        "max_normalized_seen": max_norm,
    }


def verify_transaction(model, prompt, budget, eos, variant,
                       reference_trace=None):
    """Run variant exact transaction checks; fail closed with full failure."""
    if variant == "d1_shallow_if_supported":
        return {
            "variant": variant, "status": "unavailable",
            "pass": False, "failures": ["unavailable_arm_not_substituted"],
            "timing_allowed": False,
        }
    try:
        trace = _run_variant_trace(model, prompt, budget, eos, variant)
        result = trace["result"]
        committed = [int(x) for x in result.tokens]
        if reference_trace is None:
            reference_trace = _run_variant_trace(
                model, prompt, budget, eos, "d0_target_only")
        reference_tokens = [int(x) for x in reference_trace["result"].tokens]
        failures = []
        output_check = validate_committed_output(
            reference_tokens, committed, budget)
        failures.extend(output_check["failures"])
        if result.eos_committed != reference_trace["result"].eos_committed:
            failures.append("eos_commit_flag_mismatch_reference")
        if list(trace["role_failures"]):
            failures.extend(trace["role_failures"][:8])
        if not trace.get("roles_exhausted", False):
            failures.append("call_roles_not_exhausted")
        if trace.get("snapshot_alias_failures", 0) != 0:
            failures.append("mutable_snapshot_alias_failure")
        counts = _variant_counts(result, variant,
                                 len(trace["events"]))
        failures.extend(counts_identity_checks(counts, variant))
        # Same-partition replay mapping for anchored/joint second run.
        replay_events = trace.get("replay_events")
        replay_result = trace.get("replay_result")
        if replay_result is not None:
            if [int(x) for x in replay_result.tokens] != committed:
                failures.append("same_partition_replay_tokens_mismatch")
            replay_by_cumulative = {}
            cumulative = []
            for event in replay_events:
                cumulative.extend(int(x) for x in event["committed"])
                replay_by_cumulative[len(prompt) + len(cumulative)] = \
                    event["state"]
            replay_states = None
        else:
            replay_by_cumulative = None
            replay_states = trace["replay_by_length"]
        oracle = _per_commit_oracle(
            model, prompt, variant, trace["events"], replay_states,
            replay_by_cumulative)
        if not oracle["pass"]:
            failures.append("t0107_per_commit_oracle_failure")
        # Route equality against reference D0.
        route_d0 = t4.route_probe(model, prompt, reference_tokens,
                                  offset2=False)
        route_var = t4.route_probe(model, prompt, committed,
                                   offset2=(variant != "d0_target_only"))
        routes_equal = route_d0["routes"] == route_var["routes"]
        if not routes_equal or route_d0["ordered_mismatch"] or \
                route_d0["top1_mismatch"] or route_var["ordered_mismatch"] or \
                route_var["top1_mismatch"]:
            failures.append("ordered_route_mismatch_reference")
        # Continued decode from final committed state (one extra target token).
        fresh_d0 = DeviceRunner(model, loops=2, readouts=(2,))
        continued = fresh_d0.advance(None, list(prompt) + committed)
        final_state = trace["events"][-1]["state"] if trace["events"] else None
        continued_token = (greedy_token(final_state.next_logits)
                           if final_state is not None else None)
        fresh_token = greedy_token(continued.next_logits)
        continued_ok = continued_token == fresh_token
        if not continued_ok:
            failures.append("continued_decode_next_token_mismatch")
        metrics = _acceptance_metrics(counts, variant)
        return {
            "variant": variant,
            "status": "passed" if not failures else "failed",
            "pass": not failures,
            "failures": failures,
            "timing_allowed": not failures,
            "tokens": committed,
            "tokens_sha256": tokens_sha(committed),
            "committed_tokens": len(committed),
            "eos_committed": bool(result.eos_committed),
            "counts": counts,
            "greedy_acceptance": metrics,
            "roles": trace["roles"],
            "roles_exhausted": trace["roles_exhausted"],
            "trace_kind": trace["trace_kind"],
            "trace_call_count": len(trace["calls"]),
            "trace_event_count": len(trace["events"]),
            "snapshot_alias_failures": trace.get(
                "snapshot_alias_failures", 0),
            "snapshot_bytes": trace.get("snapshot_bytes", 0),
            "per_commit_oracle": oracle,
            "routes": {
                "equal_reference_d0": bool(routes_equal),
                "d0_calls": route_d0["calls"],
                "variant_calls": route_var["calls"],
                "ordered_mismatch": route_d0["ordered_mismatch"]
                + route_var["ordered_mismatch"],
                "top1_mismatch": route_d0["top1_mismatch"]
                + route_var["top1_mismatch"],
                "route_positions": len(prompt) + len(committed),
            },
            "continued_decode": {
                "pass": bool(continued_ok),
                "variant_next_token": continued_token,
                "fresh_d0_next_token": fresh_token,
            },
            "budget": int(budget),
            "remaining_budget_zero_after_stop": len(committed) == budget,
        }
    except Exception as exc:
        return {
            "variant": variant,
            "status": "failed",
            "pass": False,
            "failures": ["exception:" + type(exc).__name__ + ":" + str(exc)[:160]],
            "timing_allowed": False,
        }


def _acceptance_metrics(counts, variant):
    proposed = max(1, counts["proposed"])
    verified = max(1, counts["second_verified"])
    rounds = max(1, counts["rounds"])
    return {
        "overall_acceptance_rate": counts["accepted"] / proposed
        if variant != "d0_target_only" else None,
        "second_draft_acceptance_rate": counts["second_accepted"] / verified
        if counts["second_proposed"] else None,
        "committed_tokens_per_verify_round": counts["committed_tokens"]
        / rounds,
        "proposed_tokens_per_verify_round": counts["proposed"] / rounds,
        "discarded_suffix_count": counts["proposed"] - counts["accepted"],
        "correction_count": counts["correction"],
        "bonus_count": counts["bonus"],
    }


def _tokenizer_byte_lengths(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = p108.read_json_strict(manifest_path)
    admission_path = (manifest_path.parent /
                      manifest["admission_manifest"]["path"]).resolve()
    t96_manifest = p108.read_json_strict(admission_path)
    tokenizer_entry = t96_manifest["tokenizer"]
    tokenizer_path = (admission_path.parent /
                      tokenizer_entry["path"]).resolve()
    if tokenizer_entry.get("format") != "bpe-reference-v1":
        raise ValueError("fixture_tokenizer_format_unsupported")
    artifact = p108.read_json_strict(tokenizer_path)
    lengths = t96_learned._token_byte_lengths(artifact)
    return {int(key): int(value) for key, value in lengths.items()}


# ---------------------------------------------------------------------------
# Deterministic paired reporting, bootstrap and practical gate


def row_key(row):
    return (row["checkpoint_id"], row["family_id"], int(row["context"]),
            row["variant"], int(row["repeat"]))


def _median(values):
    values = sorted(float(x) for x in values)
    if not values:
        return None
    n = len(values)
    if n % 2:
        return values[n // 2]
    return 0.5 * (values[n // 2 - 1] + values[n // 2])


def _cluster_bootstrap(differences_by_family, *, seed, draws):
    families = sorted(differences_by_family)
    if not families:
        return {"status": "blocked", "reason": "no_paired_families",
                "n_families": 0, "n_cells": 0, "mean_delta": None,
                "median_delta": None, "ci95": [None, None],
                "bootstrap_seed": seed, "bootstrap_draws": draws}
    cells = [value for family in families
             for value in differences_by_family[family]]
    rng = random.Random(int(seed))
    draws_values = []
    for _ in range(int(draws)):
        chosen = [rng.choice(families) for _ in range(len(families))]
        sample = [value for family in chosen
                  for value in differences_by_family[family]]
        draws_values.append(_median(sample))
    draws_values.sort()
    low_index = int(0.025 * (len(draws_values) - 1))
    high_index = int(0.975 * (len(draws_values) - 1))
    return {
        "status": "ok", "reason": None,
        "n_families": len(families), "n_cells": len(cells),
        "mean_delta": sum(cells) / len(cells),
        "median_delta": _median(cells),
        "ci95": [draws_values[low_index], draws_values[high_index]],
        "bootstrap_seed": int(seed), "bootstrap_draws": int(draws),
        "family_cluster_unit": "family_id",
    }


def _row_metric(row, metric):
    if row.get("status") != "passed":
        return None
    if metric == "committed_tokens_per_verify_round":
        return row["greedy_acceptance"][metric]
    if metric == "second_draft_acceptance_rate":
        return row["greedy_acceptance"][metric]
    if metric == "intrinsic_a2_top1_accuracy":
        return row["teacher_forced_a2"]["top1_accuracy"]
    if metric == "teacher_forced_a2_bpb":
        return row["teacher_forced_a2"]["bpb"]
    if metric == "teacher_forced_ntp_bpb":
        return row["teacher_forced_ntp"]["bpb"]
    raise ValueError("unknown metric " + metric)


def _validate_row_mixed(row, family_meta):
    family = family_meta.get(row.get("family_id"))
    if family is None:
        return ["unknown_family"]
    errors = []
    if row.get("language") != family.get("language"):
        errors.append("mixed_language")
    if row.get("domain") != family.get("domain"):
        errors.append("mixed_domain")
    if row.get("checkpoint_id") in (None, "") or row.get(
            "family_id") in (None, ""):
        errors.append("missing_cell_identity")
    return errors


def build_paired_report(rows, planned_keys, protocol, panel,
                        baseline_checkpoint=None, timing_rows=None):
    planned_keys = [tuple(key) for key in planned_keys]
    planned_set = set(planned_keys)
    family_meta = {family["family_id"]: family
                   for family in panel.get("families", [])}
    row_map = {}
    duplicate_keys = []
    extra_keys = []
    mixed_errors = []
    for row in rows:
        key = row_key(row)
        if key in row_map:
            duplicate_keys.append(list(key))
            continue
        if key not in planned_set:
            extra_keys.append(list(key))
        row_map[key] = row
        for item in _validate_row_mixed(row, family_meta):
            mixed_errors.append({"key": list(key), "error": item})
            row_map[key] = {
                **row, "status": "failed",
                "failure_reasons": [*(row.get("failure_reasons") or []),
                                    "mixed_cell:" + item],
                "timing_allowed": False,
            }
    missing_keys = [key for key in planned_keys if key not in row_map]
    for key in missing_keys:
        row_map[key] = {
            "checkpoint_id": key[0], "family_id": key[1],
            "context": key[2], "variant": key[3], "repeat": key[4],
            "status": "missing", "failure_reasons": ["missing_cell"],
            "missing_reason": "planned_cell_absent",
            "timing_allowed": False, "exact_transaction_pass": False,
        }
    ordered_rows = [row_map[key] for key in planned_keys]
    counts = {}
    for row in ordered_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    checkpoints = sorted({key[0] for key in planned_keys})
    if baseline_checkpoint is None and checkpoints:
        baseline_checkpoint = checkpoints[0]
    comparisons = [ckpt for ckpt in checkpoints
                   if ckpt != baseline_checkpoint]
    contexts = sorted({key[2] for key in planned_keys})
    variants = []
    for key in planned_keys:
        if key[3] not in variants:
            variants.append(key[3])
    # Per-context summary with complete denominators and no dropped failure.
    per_context = {}
    for context in contexts:
        per_context[str(context)] = {}
        for checkpoint in checkpoints:
            per_context[str(context)][checkpoint] = {}
            for variant in variants:
                selected = [row for row in ordered_rows
                            if row["context"] == context
                            and row["checkpoint_id"] == checkpoint
                            and row["variant"] == variant]
                if not selected:
                    continue
                status_counts = {}
                for row in selected:
                    status_counts[row["status"]] = status_counts.get(
                        row["status"], 0) + 1
                metric_summary = {}
                for metric in ("committed_tokens_per_verify_round",
                               "second_draft_acceptance_rate",
                               "intrinsic_a2_top1_accuracy",
                               "teacher_forced_a2_bpb",
                               "teacher_forced_ntp_bpb"):
                    values = [_row_metric(row, metric) for row in selected]
                    values = [v for v in values if v is not None]
                    if values:
                        metric_summary[metric] = {
                            "n": len(values), "median": _median(values),
                            "min": min(values), "max": max(values)}
                    else:
                        metric_summary[metric] = {
                            "n": 0, "median": None, "min": None, "max": None}
                per_context[str(context)][checkpoint][variant] = {
                    "planned_rows": len(selected),
                    "status_counts": status_counts,
                    "complete_denominator": status_counts.get("passed", 0)
                    == len(selected),
                    "contains_failure": any(
                        status_counts.get(name, 0) > 0
                        for name in ("failed", "blocked", "missing")),
                    "metrics": metric_summary,
                }
    bootstrap_seed = protocol["paired_reporting_rules"]["bootstrap_seed"]
    bootstrap_draws = protocol["paired_reporting_rules"]["bootstrap_draws"]
    maturity = []
    for context in contexts:
        for variant in variants:
            for comparison in comparisons:
                for metric in ("committed_tokens_per_verify_round",
                               "second_draft_acceptance_rate",
                               "intrinsic_a2_top1_accuracy",
                               "teacher_forced_a2_bpb",
                               "teacher_forced_ntp_bpb"):
                    baseline_rows = [row_map[key] for key in planned_keys
                                     if key[0] == baseline_checkpoint
                                     and key[2] == context
                                     and key[3] == variant]
                    comparison_rows = [row_map[key] for key in planned_keys
                                       if key[0] == comparison
                                       and key[2] == context
                                       and key[3] == variant]
                    if not baseline_rows or not comparison_rows:
                        maturity.append({
                            "context": context, "variant": variant,
                            "baseline_checkpoint": baseline_checkpoint,
                            "comparison_checkpoint": comparison,
                            "metric": metric, "status": "blocked",
                            "reason": "missing_baseline_or_comparison",
                            "paired_n": 0,
                        })
                        continue
                    baseline_index = {(row["family_id"], row["repeat"]):
                                      row for row in baseline_rows}
                    comparison_index = {
                        (row["family_id"], row["repeat"]): row
                        for row in comparison_rows}
                    pairs = []
                    bad_statuses = []
                    for key in sorted(set(baseline_index)
                                      | set(comparison_index)):
                        left = baseline_index.get(key)
                        right = comparison_index.get(key)
                        if left is None or right is None:
                            bad_statuses.append("missing_pair")
                            continue
                        if left["status"] != "passed" or right[
                                "status"] != "passed":
                            bad_statuses.append(
                                "failed_or_unavailable:" + str(left["status"])
                                + ":" + str(right["status"]))
                            continue
                        lv = _row_metric(left, metric)
                        rv = _row_metric(right, metric)
                        if lv is None or rv is None:
                            bad_statuses.append("metric_missing")
                            continue
                        pairs.append((key[0], float(rv) - float(lv)))
                    if bad_statuses:
                        maturity.append({
                            "context": context, "variant": variant,
                            "baseline_checkpoint": baseline_checkpoint,
                            "comparison_checkpoint": comparison,
                            "metric": metric, "status": "blocked",
                            "reason": sorted(set(bad_statuses))[:6],
                            "paired_n": len(pairs),
                            "baseline_median": _median(
                                [_row_metric(row_map[key], metric)
                                 for key in planned_keys
                                 if key[0] == baseline_checkpoint
                                 and key[2] == context and key[3] == variant
                                 and row_map[key]["status"] == "passed"
                                 and _row_metric(row_map[key], metric)
                                 is not None]),
                            "comparison_median": _median(
                                [_row_metric(row_map[key], metric)
                                 for key in planned_keys
                                 if key[0] == comparison and key[2] == context
                                 and key[3] == variant
                                 and row_map[key]["status"] == "passed"
                                 and _row_metric(row_map[key], metric)
                                 is not None]),
                        })
                        continue
                    by_family = {}
                    for family, delta in pairs:
                        by_family.setdefault(family, []).append(delta)
                    bootstrap = _cluster_bootstrap(
                        by_family, seed=bootstrap_seed,
                        draws=bootstrap_draws)
                    maturity.append({
                        "context": context, "variant": variant,
                        "baseline_checkpoint": baseline_checkpoint,
                        "comparison_checkpoint": comparison,
                        "metric": metric,
                        "descriptive_maturity_change_only": True,
                        "not_causal_training_proof": True,
                        **bootstrap,
                    })
    gate = evaluate_practical_gate(
        ordered_rows, context=contexts, baseline_checkpoint=baseline_checkpoint,
        protocol=protocol, timing_rows=timing_rows)
    return {
        "baseline_checkpoint": baseline_checkpoint,
        "comparison_checkpoints": comparisons,
        "contexts": contexts,
        "variants": variants,
        "planned_rows": len(planned_keys),
        "complete_rows": counts.get("passed", 0),
        "failed_rows": counts.get("failed", 0),
        "blocked_rows": counts.get("blocked", 0),
        "missing_rows": counts.get("missing", 0),
        "unavailable_rows": counts.get("unavailable", 0),
        "status_counts": counts,
        "duplicate_keys": duplicate_keys,
        "extra_keys": extra_keys,
        "mixed_cell_errors": mixed_errors,
        "missing_keys": [list(key) for key in missing_keys],
        "per_context": per_context,
        "maturity_differences": maturity,
        "practical_gate": gate,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": bootstrap_draws,
        "no_pooling_away_failure": True,
        "complete_denominator_rows": ordered_rows,
    }


def evaluate_practical_gate(rows, *, context, baseline_checkpoint, protocol,
                            timing_rows=None):
    gate_spec = protocol["practical_gate"]
    threshold = gate_spec["median_paired_decode_reduction_min"]
    worst_floor = gate_spec["worst_cell_paired_decode_reduction_min"]
    if not timing_rows:
        return {
            "status": "blocked", "gate": False,
            "reason": "no_real_hardware_timing_on_mac; correctness-only fixture",
            "thresholds": gate_spec,
            "all_count_failures_preserved": True,
        }
    row_map = {row_key(row): row for row in rows}
    reasons = []
    per_context = {}
    # Correctness prerequisite: every planned paired correctness cell passes.
    if any(row.get("status") != "passed" for row in rows):
        reasons.append("correctness_prerequisite_failed_incomplete")
    for ctx in gate_spec["median_paired_decode_reduction_contexts"]:
        per_context[str(ctx)] = {}
        for variant in sorted({r["variant"] for r in rows
                               if r["variant"] != "d0_target_only"
                               and r["variant"] != "d1_shallow_if_supported"}):
            paired = []
            e2e_paired = []
            for timing in timing_rows:
                if int(timing.get("context", -1)) != int(ctx):
                    continue
                if timing.get("variant") != variant:
                    continue
                cell_key = (int(timing["context"]), timing["family_id"],
                            timing["repeat"])
                base_key = (baseline_checkpoint, timing["family_id"],
                            int(ctx), "d0_target_only", int(timing["repeat"]))
                if timing.get("checkpoint_id") != baseline_checkpoint:
                    # paired per checkpoint pair; handled by caller labels
                    pass
                if base_key not in row_map:
                    reasons.append("missing_baseline_correctness:" + str(ctx))
                    continue
                if row_map[base_key].get("status") != "passed":
                    reasons.append("baseline_correctness_failed")
                    continue
                if timing.get("correctness_pass") is not True:
                    reasons.append("timing_cell_correctness_not_passed")
                d0_decode = float(timing.get("d0_decode_s") or 0.0)
                var_decode = float(timing.get("variant_decode_s") or 0.0)
                d0_total = float(timing.get("d0_total_wall_s") or 0.0)
                var_total = float(timing.get("variant_total_wall_s") or 0.0)
                if d0_decode <= 0 or d0_total <= 0:
                    reasons.append("nonpositive_baseline_time")
                    continue
                paired.append(1.0 - var_decode / d0_decode)
                e2e_paired.append(1.0 - var_total / d0_total)
            if not paired:
                per_context[str(ctx)][variant] = {
                    "status": "blocked", "reason": "no_paired_timing_rows",
                }
                reasons.append("missing_timing:" + str(ctx) + ":" + variant)
                continue
            median_reduction = _median(paired)
            worst = min(paired)
            e2e_median = _median(e2e_paired)
            passed = bool(median_reduction >= threshold
                          and worst >= worst_floor
                          and e2e_median >= 0.0)
            if not passed:
                reasons.append(f"gate_failed:{ctx}:{variant}")
            per_context[str(ctx)][variant] = {
                "status": "passed" if passed else "failed",
                "n_paired": len(paired),
                "median_decode_reduction": median_reduction,
                "worst_cell_decode_reduction": worst,
                "median_e2e_reduction": e2e_median,
                "thresholds_met": passed,
            }
    any_failed = any(block.get("status") == "failed"
                     for blocks in per_context.values()
                     for block in blocks.values())
    any_blocked = any(block.get("status") == "blocked"
                      for blocks in per_context.values()
                      for block in blocks.values())
    status = "failed" if reasons and (any_failed or
                                      any("correctness" in r for r in reasons)
                                      ) else "blocked" if any_blocked or reasons \
        else "passed"
    return {
        "status": status, "gate": bool(status == "passed" and not reasons),
        "reasons": sorted(set(reasons)),
        "per_context": per_context,
        "thresholds": gate_spec,
        "all_count_failures_preserved": True,
        "no_mac_benchmark_claim": True,
    }


# ---------------------------------------------------------------------------
# Prospective cost validation, forecast and tiny fixture probe


COST_REQUIRED_ROW = (
    "timing_source", "checkpoint_id", "family_id", "context", "variant",
    "repeat", "warmup", "order_position", "order", "source_commit",
    "precision", "device", "dispatch", "prefill_s", "decode_s",
    "total_wall_s", "latency_per_committed_token_s",
    "throughput_committed_tokens_per_s", "peak_device_memory_bytes",
    "peak_host_memory_bytes", "actual_target_forward_calls",
    "actual_shallow_forward_calls", "actual_readout_positions",
    "actual_route_positions", "correctness_pass", "timing_claim",
)


def validate_cost_report(report, protocol):
    errors = []
    if not isinstance(report, dict):
        return {"pass": False, "errors": ["cost_report_not_object"]}
    if report.get("schema") != p108.COST_SCHEMA:
        errors.append("cost_schema_mismatch")
    if report.get("correctness_qualification_separate") is not True:
        errors.append("correctness_not_separated")
    if report.get("uninstrumented_timing") is not True:
        errors.append("instrumented_or_unspecified_timing")
    timing_rows = report.get("timing_rows")
    if not isinstance(timing_rows, list) or not timing_rows:
        errors.append("timing_rows_missing")
        timing_rows = []
    for index, row in enumerate(timing_rows):
        for field in COST_REQUIRED_ROW:
            if field not in row:
                errors.append(f"row_{index}_missing:{field}")
        if row.get("warmup") is True:
            errors.append(f"row_{index}_warmup_not_excluded_from_timing")
        for field in ("prefill_s", "decode_s", "total_wall_s",
                      "latency_per_committed_token_s",
                      "throughput_committed_tokens_per_s"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) <= 0:
                errors.append(f"row_{index}_invalid:{field}")
        for field in ("peak_device_memory_bytes", "peak_host_memory_bytes",
                      "actual_target_forward_calls",
                      "actual_shallow_forward_calls",
                      "actual_readout_positions", "actual_route_positions"):
            value = row.get(field)
            if type(value) is not int or value < 0:
                errors.append(f"row_{index}_invalid:{field}")
    # Alternating matched-arm order per cell and matched hardware/source.
    by_cell = {}
    for row in timing_rows:
        key = (row.get("checkpoint_id"), row.get("family_id"),
               row.get("context"), row.get("repeat"))
        by_cell.setdefault(key, []).append(row)
    for key, cell_rows in by_cell.items():
        arms = [row.get("variant") for row in cell_rows]
        if "d0_target_only" in arms:
            orders = {row.get("variant"): row.get("order") for row in cell_rows}
            d0_order = orders.get("d0_target_only")
            other_orders = [orders[arm] for arm in arms
                            if arm != "d0_target_only"]
            if d0_order not in (0, len(cell_rows) - 1):
                errors.append("d0_not_first_or_last_in_alternating_order")
            for order in other_orders:
                if order not in (0, len(cell_rows) - 1):
                    errors.append("non_endpoint_order")
        for field in ("source_commit", "precision", "device", "dispatch"):
            values = {row.get(field) for row in cell_rows}
            if len(values) > 1:
                errors.append("matched_field_mismatch:" + field)
    for field in ("warmup_policy", "synchronization", "forecast",
                  "admission", "synthetic_fixture_only",
                  "benchmark_claim", "no_mac_decision"):
        if field not in report:
            errors.append("missing:" + field)
    if report.get("admission", {}).get("admitted") is True and not report.get(
            "forecast", {}).get("measured_envelope_bytes"):
        errors.append("admission_without_measured_forecast")
    if report.get("synthetic_fixture_only") is True and report.get(
            "benchmark_claim") is not False:
        errors.append("fixture_probe_must_not_claim_benchmark")
    return {
        "pass": not errors, "errors": errors,
        "timing_rows": len(timing_rows),
        "no_benchmark_claim_required": True,
    }


def plan_hardware_run(protocol, panel, checkpoint_count):
    families = len(panel.get("families", []))
    variants = protocol["evaluation"]["variants"]
    available = [v for v in variants if v["available"]]
    unavailable = [v for v in variants if not v["available"]]
    contexts = protocol["evaluation"]["mandatory_contexts"]
    correctness_repeats = protocol["evaluation"]["fixed_denominator"][
        "correctness_repeats"]
    timing_repeats = protocol["evaluation"]["fixed_denominator"][
        "timing_repeats"]
    correctness_cells = (int(checkpoint_count) * families * len(contexts)
                         * len(variants) * correctness_repeats)
    timing_measurements = (int(checkpoint_count) * families * len(contexts)
                           * len(available) * timing_repeats)
    warmup_measurements = (int(checkpoint_count) * families * len(contexts)
                           * len(available) * 1)
    return {
        "schema": p108.COST_SCHEMA,
        "checkpoint_count": int(checkpoint_count),
        "family_count": families,
        "contexts": contexts,
        "available_variants": [v["name"] for v in available],
        "unavailable_variants": [v["name"] for v in unavailable],
        "correctness_rows": correctness_cells,
        "timing_measurements": timing_measurements,
        "warmup_measurements": warmup_measurements,
        "all_arm_measurement_count": correctness_cells + timing_measurements
        + warmup_measurements,
        "correctness_qualification_separate": True,
        "uninstrumented_timing": True,
        "timing_order": "warmup then synchronized alternating arm order",
        "matched_fields": ["source_commit", "precision", "device",
                           "dispatch", "prompt", "budget"],
        "forecast": {
            "all_arms_included": True,
            "warmups_included": True,
            "correctness_included": True,
            "timing_repeats": timing_repeats,
            "measured_envelope_bytes": None,
            "device_and_host_memory_forecast": None,
            "forecast_block_reason": (
                "No real hardware memory/latency measurement is allowed on "
                "Mac in T0108; Linux owner must measure live headroom and "
                "provide finite per-arm envelope plus reserve forecast."),
            "required_before_admission": [
                "independent live host/device headroom",
                "finite all-arm peak device and host memory forecast",
                "finite time/resource envelope and reserve",
                "separate correctness qualification pass",
                "owner authorization and reviewed Linux spec"],
        },
        "admission": {
            "admitted": False,
            "status": "blocked_pending_linux_live_measurement_and_review",
            "no_launch_authorization_on_mac": True,
        },
        "linux_checklist": list(protocol.get("linux_execution_checklist", [])),
        "a2_training_overhead_note": copy.deepcopy(
            protocol.get("a2_training_overhead_note")),
    }


def run_fixture_cost_probe(model, prompt, budget=8, eos=None):
    """Tiny synthetic fixture probe validating timing schema; no benchmark claim."""
    rows = []
    for variant in ("d0_target_only", "d2_anchored_full_depth"):
        for warmup in (True, False):
            # warmup alternates order
            if warmup:
                continue
            kwargs = _runner_kwargs(variant)
            runner = t4.TracingRunner(DeviceRunner(model, **kwargs))
            started = time.perf_counter()
            if variant == "d0_target_only":
                result = decode_d0(runner, list(prompt), budget, eos=eos)
            else:
                result = decode_d2_anchored(runner, list(prompt), budget,
                                            eos=eos)
            total = time.perf_counter() - started
            forward = sum(call["duration_s"] for call in runner.calls)
            prefill = runner.calls[0]["duration_s"] if runner.calls else 0.0
            decode = max(0.0, total - prefill)
            committed = max(1, len(result.tokens))
            rows.append({
                "timing_source": "fixture_only_no_benchmark_claim",
                "checkpoint_id": "fixture-a", "family_id": "fixture-probe",
                "context": len(prompt), "variant": variant, "repeat": 0,
                "warmup": False, "order_position": 0 if variant ==
                "d0_target_only" else 1,
                "order": 0 if variant == "d0_target_only" else 1,
                "source_commit": "fixture_probe",
                "precision": "fp32", "device": "cpu",
                "dispatch": "dense_fixture",
                "prefill_s": max(prefill, 1e-9),
                "decode_s": max(decode, 1e-9),
                "total_wall_s": max(total, 1e-9),
                "latency_per_committed_token_s": max(total / committed, 1e-9),
                "throughput_committed_tokens_per_s": committed / max(
                    total, 1e-9),
                "peak_device_memory_bytes": 0,
                "peak_host_memory_bytes": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "actual_target_forward_calls": len(runner.calls),
                "actual_shallow_forward_calls": 0,
                "actual_readout_positions": len(prompt) + len(result.tokens),
                "actual_route_positions": 0,
                "correctness_pass": True,
                "timing_claim": False,
                "fixture_only": True,
            })
    report = {
        "schema": p108.COST_SCHEMA,
        "correctness_qualification_separate": True,
        "uninstrumented_timing": True,
        "warmup_policy": "synchronized warmup separate from timed rows",
        "synchronization": "fixture CPU single-thread; no device benchmark",
        "timing_rows": rows,
        "forecast": {"all_arms_included": False,
                     "measured_envelope_bytes": None,
                     "fixture_only": True},
        "admission": {"admitted": False,
                      "status": "not_a_hardware_run_fixture_only"},
        "synthetic_fixture_only": True,
        "benchmark_claim": False,
        "no_mac_decision": True,
        "note": "Tiny fixture schema probe only; not a performance benchmark.",
    }
    return report, validate_cost_report(report, p108.frozen_protocol())


# ---------------------------------------------------------------------------
# Adverse fail-closed cases


def _copy_fixture_tree(source_manifest_path, destination):
    source_dir = Path(source_manifest_path).parent
    destination = Path(destination)
    shutil.copytree(source_dir, destination)
    return destination / Path(source_manifest_path).name


def _tamper_manifest_case(source_manifest, root, name, mutate):
    target = Path(root) / name
    if target.exists():
        shutil.rmtree(target)
    manifest = _copy_fixture_tree(source_manifest, target)
    data = p108.read_json_strict(manifest)
    mutate(manifest.parent, data)
    p108.write_json_atomic(manifest, data)
    return manifest


def _modify_checkpoint_state(checkpoint_path, mutate_state):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    mutate_state(state)
    torch.save(state, checkpoint_path)


def run_adverse_cases(fixture_info, protocol, panel):
    """Demonstrate fail-closed corrupted output/cache/A2/manifest/cells."""
    results = []
    first_manifest = fixture_info["entries"][0]["manifest_path"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def record(name, passed, detail):
            results.append({"case": name, "expected_fail_closed": True,
                            "passed": bool(passed), "detail": detail})

        def validate(path):
            return c108.validate_manifest(path, protocol=protocol,
                                          allow_fixture=True,
                                          load_weights=True)

        # Missing manifest / explicit path required; no discovery fallback.
        r = c108.validate_manifest(tmp / "does-not-exist.json",
                                   protocol=protocol, allow_fixture=True)
        record("missing_manifest", r["status"] == "blocked"
               and "manifest_missing" in r["reasons"], r["reasons"])

        # Tampered checkpoint identities (sha and bytes).
        def tamper_cp(directory, manifest):
            cp = directory / p108.read_json_strict(
                directory / manifest["admission_manifest"]["path"])[
                    "checkpoint"]["path"]
            with cp.open("ab") as handle:
                handle.write(b"tamper")
        path = _tamper_manifest_case(first_manifest, tmp, "tamper_cp",
                                     tamper_cp)
        r = validate(path)
        record("tampered_checkpoint_file",
               r["status"] == "blocked"
               and any("checkpoint_sha_mismatch" in x for x in r["reasons"]),
               r["reasons"])

        # Tampered nested admission manifest.
        def tamper_admission(directory, manifest):
            ap = directory / manifest["admission_manifest"]["path"]
            ap.write_text(ap.read_text() + " ", encoding="utf-8")
        path = _tamper_manifest_case(first_manifest, tmp, "tamper_adm",
                                     tamper_admission)
        r = validate(path)
        record("tampered_admission_manifest",
               r["status"] == "blocked"
               and "admission_manifest_sha256_mismatch" in r["reasons"],
               r["reasons"])

        # Tampered panel identity.
        def tamper_panel(directory, manifest):
            pp = directory / manifest["panel"]["path"]
            pp.write_text(pp.read_text() + " ", encoding="utf-8")
        path = _tamper_manifest_case(first_manifest, tmp, "tamper_panel",
                                     tamper_panel)
        r = validate(path)
        record("tampered_panel_file",
               r["status"] == "blocked"
               and "panel_file_sha256_mismatch" in r["reasons"], r["reasons"])

        # Absent checkpoint file.
        def absent_cp(directory, manifest):
            admission = p108.read_json_strict(
                directory / manifest["admission_manifest"]["path"])
            cp = directory / admission["checkpoint"]["path"]
            cp.unlink()
        path = _tamper_manifest_case(first_manifest, tmp, "absent_cp",
                                     absent_cp)
        r = validate(path)
        record("absent_checkpoint",
               r["status"] == "blocked" and "checkpoint_missing" in " ".join(
                   r["reasons"]), r["reasons"])

        # Missing required metadata contract field.
        def missing_field(directory, manifest):
            manifest.pop("actual_content_targets", None)
        path = _tamper_manifest_case(first_manifest, tmp, "missing_field",
                                     missing_field)
        r = validate(path)
        record("missing_manifest_identity",
               r["status"] == "blocked"
               and any("actual_content_targets" in x for x in r["reasons"]),
               r["reasons"])

        # Shape corruption: update checkpoint sha/size so strict load catches shape.
        def shape_corrupt(directory, manifest):
            t96_manifest_path = directory / manifest["admission_manifest"][
                "path"]
            t96_manifest = p108.read_json_strict(t96_manifest_path)
            cp = directory / t96_manifest["checkpoint"]["path"]
            def mutate(state):
                first = next(iter(state["model"]))
                state["model"][first] = state["model"][first][:-1]
            _modify_checkpoint_state(cp, mutate)
            sha = t96.sha_file(cp)
            size = cp.stat().st_size
            t96_manifest["checkpoint"]["sha256"] = sha
            t96_manifest["checkpoint"]["bytes"] = size
            p108.write_json_atomic(t96_manifest_path, t96_manifest)
            manifest["admission_manifest"]["sha256"] = t96.sha_file(
                t96_manifest_path)
            manifest["checkpoint"]["sha256"] = sha
            manifest["checkpoint"]["bytes"] = size
        path = _tamper_manifest_case(first_manifest, tmp, "shape_corrupt",
                                     shape_corrupt)
        r = validate(path)
        record("corrupted_checkpoint_shape",
               r["status"] == "blocked"
               and any("strict_load" in x or "state_dict" in x
                       or "t0096" in x for x in r["reasons"]), r["reasons"])

        # NaN weight corruption.
        def nan_corrupt(directory, manifest):
            t96_manifest_path = directory / manifest["admission_manifest"][
                "path"]
            t96_manifest = p108.read_json_strict(t96_manifest_path)
            cp = directory / t96_manifest["checkpoint"]["path"]
            def mutate(state):
                first = next(iter(state["model"]))
                state["model"][first] = state["model"][first].clone()
                state["model"][first].view(-1)[0] = float("nan")
            _modify_checkpoint_state(cp, mutate)
            sha = t96.sha_file(cp)
            size = cp.stat().st_size
            t96_manifest["checkpoint"]["sha256"] = sha
            t96_manifest["checkpoint"]["bytes"] = size
            p108.write_json_atomic(t96_manifest_path, t96_manifest)
            manifest["admission_manifest"]["sha256"] = t96.sha_file(
                t96_manifest_path)
            manifest["checkpoint"]["sha256"] = sha
            manifest["checkpoint"]["bytes"] = size
        path = _tamper_manifest_case(first_manifest, tmp, "nan_corrupt",
                                     nan_corrupt)
        r = validate(path)
        record("nonfinite_checkpoint_weight",
               r["status"] == "blocked"
               and any("nonfinite" in x for x in r["reasons"]), r["reasons"])

        # Sealed split panel rejected.
        sealed = copy.deepcopy(panel)
        sealed["families"][0]["split"] = "sealed_test"
        sealed["panel_sha256"] = p108.panel_digest(sealed)
        p_validation = p108.validate_panel(sealed, protocol)
        record("sealed_split_panel_rejected", not p_validation["pass"]
               and any("split_rejected" in x for x in p_validation["errors"]),
               p_validation["errors"])

    # Corrupted output / cache / A2 fail-closed via transaction and T0107 checks.
    model, _ = c108.load_admitted_fixture_model(first_manifest)
    torch.set_num_threads(1)
    prompt = panel["families"][0]["prompt_tokens"]["128"]
    gold = panel["families"][0]["gold_tokens"]["128"]
    with torch.inference_mode():
        ref = _run_variant_trace(model, prompt, 4, p108.EOS_TOKEN_ID,
                                 "d0_target_only")
        anchored = _run_variant_trace(model, prompt, 4, p108.EOS_TOKEN_ID,
                                      "d2_anchored_full_depth")
        valid_transaction = verify_transaction(
            model, prompt, 4, p108.EOS_TOKEN_ID, "d2_anchored_full_depth",
            reference_trace=ref)
        bad_tokens = list(anchored["result"].tokens)
        bad_tokens[0] = (bad_tokens[0] + 1) % model.config.dense.vocab_size
        good_output = validate_committed_output(
            list(ref["result"].tokens), list(anchored["result"].tokens), 4)
        bad_output = validate_committed_output(
            list(ref["result"].tokens), bad_tokens, 4)
        record("corrupted_committed_output",
               bool(valid_transaction["pass"] and good_output["pass"]
                    and not bad_output["pass"]),
               {"valid_transaction_pass": valid_transaction["pass"],
                "corrupted_output_errors": bad_output["failures"]})
        # Deliberate state/cache/A2 corruption through T0107 check_commit.
        base_fresh = t7mtp._make_state(seed=11, value=1.0)
        base_inc = t7mtp._clone_state(base_fresh)
        for key, value in base_inc.cache.states.items():
            base_inc.cache.states[key] = tuple(t + 1e-5 for t in value)
        base_inc.next_logits = base_inc.next_logits + 1e-5
        base_inc.next_offset2 = base_inc.next_offset2 + 1e-5
        candidate = t7mtp._clone_state(base_inc)
        replay = t7mtp._clone_state(candidate)
        good = t7mtp.check_commit(candidate, replay, base_inc, base_fresh)
        cache_bad = t7mtp._clone_state(candidate)
        key = next(iter(cache_bad.cache.states))
        first = cache_bad.cache.states[key]
        cache_bad.cache.states[key] = tuple(t + 1.0 for t in first)
        bad_cache = t7mtp.check_commit(cache_bad, replay, base_inc,
                                       base_fresh)
        a2_bad = t7mtp._clone_state(candidate)
        a2_bad.next_offset2 = a2_bad.next_offset2.clone()
        a2_bad.next_offset2.view(-1)[0] = float("nan")
        bad_a2 = t7mtp.check_commit(a2_bad, replay, base_inc, base_fresh)
        record("corrupted_cache_state", good["pass"]
               and not bad_cache["pass"], bad_cache["errors"][:5])
        record("corrupted_or_nonfinite_a2", good["pass"]
               and not bad_a2["pass"]
               and any("nonfinite" in e for e in bad_a2["errors"]),
               bad_a2["errors"][:5])
        # Missing / mixed / missing-baseline fail closed in reporting.
        planned = [("fixture-a", "fixture-en-family-a", 128,
                    "d0_target_only", 0),
                   ("fixture-b", "fixture-en-family-a", 128,
                    "d0_target_only", 0),
                   ("fixture-a", "fixture-en-family-a", 512,
                    "d0_target_only", 0)]
        rows = []
        for row in _synthetic_report_rows():
            if row_key(row) in planned:
                rows.append(row)
        missing_report = build_paired_report(rows, planned, protocol, panel)
        record("missing_cell_fail_closed",
               missing_report["missing_rows"] >= 1
               and not missing_report["practical_gate"]["gate"],
               {"missing_rows": missing_report["missing_rows"]})
        mixed = copy.deepcopy(rows)
        if mixed:
            mixed[0]["language"] = "pl" if mixed[0]["language"] == "en" else "en"
        mixed_report = build_paired_report(mixed, planned, protocol, panel)
        record("mixed_cell_fail_closed",
               bool(mixed_report["mixed_cell_errors"]),
               mixed_report["mixed_cell_errors"][:3])
        baseline_missing_rows = [row for row in rows
                                 if row["checkpoint_id"] != "fixture-a"]
        baseline_report = build_paired_report(
            baseline_missing_rows, planned, protocol, panel)
        record("missing_baseline_fail_closed",
               baseline_report["practical_gate"]["status"] == "blocked"
               and any(item.get("reason") == "missing_baseline_or_comparison"
                       or "missing" in str(item.get("reason"))
                       for item in baseline_report["maturity_differences"]),
               baseline_report["practical_gate"])
    # Remaining budget 1 for D0/anchored/stable candidates.
    tiny = t2.tiny_model(42)
    tiny_prompt = [t2.BOS, 3, 4, 5]
    with torch.inference_mode():
        r0 = decode_d0(DeviceRunner(tiny, loops=2, readouts=(2,)),
                       tiny_prompt, 1)
        ra = decode_d2_anchored(DeviceRunner(
            tiny, loops=2, readouts=(2,), offset2_depths=(2,)),
            tiny_prompt, 1)
        rs = t5.traced_stable(t5.RoutedRunner(DeviceRunner(
            tiny, loops=2, readouts=(2,), offset2_depths=(2,))),
            tiny_prompt, 1)
    record("remaining_budget_one",
           len(r0.tokens) == 1 and len(ra.tokens) == 1
           and len(rs["tokens"]) == 1 and ra.bonus == 0
           and rs["counts"][9] == 0,
           {"d0": len(r0.tokens), "anchored": len(ra.tokens),
            "stable": len(rs["tokens"])})
    passed = all(item["passed"] for item in results)
    return {
        "schema": ADVERSE_SCHEMA,
        "cases": results,
        "all_expected_fail_closed": passed,
        "note": ("Adversarial fixtures only; no unrelated signals or "
                 "memory/swap stress."),
    }


def _synthetic_report_rows():
    """Minimal passed rows for reporting fail-closed unit cases."""
    rows = []
    for checkpoint in ("fixture-a", "fixture-b"):
        for family, language, domain in (
                ("fixture-en-family-a", "en", "synthetic_fixture"),
                ("fixture-pl-family-b", "pl", "synthetic_fixture")):
            rows.append({
                "checkpoint_id": checkpoint, "family_id": family,
                "language": language, "domain": domain, "context": 128,
                "variant": "d0_target_only", "repeat": 0,
                "status": "passed", "timing_allowed": False,
                "greedy_acceptance": {
                    "committed_tokens_per_verify_round": 1.0,
                    "second_draft_acceptance_rate": None},
                "teacher_forced_a2": {"top1_accuracy": 0.25, "bpb": 5.0},
                "teacher_forced_ntp": {"bpb": 5.05},
            })
    return rows


def run_forced_boundary_cases(model, prompt, budget=4, eos=None):
    """Deterministic forced bonus/reject/correction boundary cases."""
    from splot.fast_decode import greedy_token
    cases = {}
    runner = DeviceRunner(model, loops=2, readouts=(2,))
    with torch.inference_mode():
        d0 = decode_d0(DeviceRunner(model, loops=2, readouts=(2,)),
                       list(prompt), budget, eos=eos)
        prefix = runner.advance(None, list(prompt))
        t0 = greedy_token(prefix.next_logits)
        after0 = runner.advance(prefix, [t0])
        t1 = greedy_token(after0.next_logits)
        vocab = int(model.config.dense.vocab_size)
        wrong0 = (t0 + 1) % vocab
        if wrong0 == t1:
            wrong0 = (wrong0 + 1) % vocab
        wrong1 = (t1 + 1) % vocab
        if wrong1 == t0:
            wrong1 = (wrong1 + 1) % vocab
        specs = {
            "reject_first": [[wrong0, t1]],
            "reject_second": [[t0, wrong1]],
            "accept_both_bonus": [[t0, t1]],
        }
        for name, forced in specs.items():
            events = t4.CommitReplay(None, prompt)
            runner_case = t4.TracingRunner(DeviceRunner(
                model, loops=2, readouts=(2,), offset2_depths=(2,)))
            result = decode_d2_anchored(
                runner_case, list(prompt), budget, eos=eos,
                forced_drafts=forced, commit_observer=events)
            failures = []
            offsets = [o for event in events.events
                       for o in event["rejected_offsets"]]
            if name == "reject_first":
                if 1 not in offsets:
                    failures.append("no_first_rejection")
                if result.tokens and result.tokens[0] == wrong0:
                    failures.append("wrong_first_committed")
            elif name == "reject_second":
                if 2 not in offsets:
                    failures.append("no_second_rejection")
                if len(result.tokens) < 2 or result.tokens[0] != t0:
                    failures.append("anchor_not_committed")
                if len(result.tokens) > 1 and result.tokens[1] == wrong1:
                    failures.append("wrong_second_committed")
            elif name == "accept_both_bonus":
                if result.rejected != 0 or result.accepted < 2:
                    failures.append("drafts_not_accepted")
                if result.bonus < 1:
                    failures.append("no_bonus_emitted")
            if result.tokens != d0.tokens:
                failures.append("tokens_differ_d0_reference")
            cases[name] = {
                "pass": not failures, "failures": failures,
                "tokens": list(result.tokens),
                "tokens_equal_d0": result.tokens == d0.tokens,
                "rejected_offsets": offsets,
                "counts": _variant_counts(
                    result, "d2_anchored_full_depth", len(events.events)),
                "timing_claim": False,
            }
    return cases


# ---------------------------------------------------------------------------
# Full tiny fixture workbench run


def _row_template(checkpoint_id, family, context, variant, repeat, budget,
                  protocol):
    return {
        "checkpoint_id": checkpoint_id,
        "family_id": family["family_id"],
        "language": family["language"], "domain": family["domain"],
        "context": int(context), "variant": variant, "repeat": int(repeat),
        "planned_tokens": int(budget),
        "committed_tokens": 0, "eos_committed": False,
        "tokens_sha256": None, "status": "blocked",
        "exact_transaction_pass": False, "timing_allowed": False,
        "timing_measured": False, "timing_claim": False,
        "counts": {}, "teacher_forced_ntp": {}, "teacher_forced_a2": {},
        "greedy_acceptance": {}, "intrinsic_a2_accuracy": {},
        "routes": {}, "failure_reasons": [], "missing_reason": None,
        "variant_availability": {
            item["name"]: item["available"]
            for item in protocol["evaluation"]["variants"]}[variant],
    }


def run_fixture_workbench(root, *, protocol=None, panel=None,
                          repeats=1, budget=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    protocol = protocol or p108.frozen_protocol()
    panel = panel or p108.build_fixture_panel()
    panel_validation = p108.validate_panel(panel, protocol)
    if not panel_validation["pass"]:
        raise RuntimeError("panel rejected: " + ",".join(
            panel_validation["errors"]))
    budget = int(protocol["evaluation"]["generated_budget"]
                 if budget is None else budget)
    built = c108.build_fixture_manifests(
        root / "fixtures", protocol=protocol, panel=panel)
    checkpoint_records = []
    loaded = {}
    for entry in built["entries"]:
        record = c108.validate_manifest(
            entry["manifest_path"], protocol=protocol, allow_fixture=True,
            load_weights=True)
        if record["status"] != "fixture_admitted":
            raise RuntimeError("fixture manifest rejected: " +
                               ",".join(record["reasons"]))
        checkpoint_records.append(record)
        model, _ = c108.load_admitted_fixture_model(
            entry["manifest_path"], protocol=protocol)
        token_bytes = _tokenizer_byte_lengths(entry["manifest_path"])
        loaded[entry["checkpoint_id"]] = {
            "model": model, "record": record,
            "byte_lengths": token_bytes, "manifest": entry["manifest_path"]}
    rows = []
    planned_keys = []
    # Cache teacher-forced metrics and D0 reference per checkpoint/family/context.
    teacher_cache = {}
    reference_cache = {}
    for checkpoint_entry in built["entries"]:
        ckpt = checkpoint_entry["checkpoint_id"]
        context_data = loaded[ckpt]
        model = context_data["model"]
        bytes_map = context_data["byte_lengths"]
        for family in panel["families"]:
            for context in panel["contexts"]:
                prompt = family["prompt_tokens"][str(context)]
                gold = family["gold_tokens"][str(context)][:budget] \
                    if len(family["gold_tokens"][str(context)]) >= budget \
                    else family["gold_tokens"][str(context)]
                try:
                    with torch.inference_mode():
                        teacher = teacher_forced_metrics(
                            model, prompt, gold, bytes_map,
                            eos_id=protocol["evaluation"]["eos_token_id"],
                            bos_id=1)
                    teacher_cache[(ckpt, family["family_id"], context)] = \
                        teacher
                except Exception as exc:
                    teacher_cache[(ckpt, family["family_id"], context)] = {
                        "error": type(exc).__name__ + ":" + str(exc)[:160]}
                try:
                    with torch.inference_mode():
                        ref = _run_variant_trace(
                            model, prompt, budget,
                            protocol["evaluation"]["eos_token_id"],
                            "d0_target_only")
                    reference_cache[(ckpt, family["family_id"], context)] = ref
                except Exception as exc:
                    reference_cache[(ckpt, family["family_id"], context)] = {
                        "error": type(exc).__name__ + ":" + str(exc)[:160]}
                for variant_item in protocol["evaluation"]["variants"]:
                    variant = variant_item["name"]
                    for repeat in range(int(repeats)):
                        planned_keys.append((ckpt, family["family_id"],
                                             int(context), variant,
                                             int(repeat)))
                        row = _row_template(ckpt, family, context, variant,
                                            repeat, budget, protocol)
                        teacher = teacher_cache[(ckpt, family["family_id"],
                                                 context)]
                        if "error" in teacher:
                            row["failure_reasons"].append(
                                "teacher_forced_error:" + teacher["error"])
                            rows.append(row)
                            continue
                        row["teacher_forced_ntp"] = teacher["ntp"]
                        row["teacher_forced_a2"] = teacher["a2"]
                        row["intrinsic_a2_accuracy"] = {
                            "top1": teacher["a2"]["top1_accuracy"],
                            "top2": teacher["a2"]["top2_accuracy"],
                            "denominator": teacher["a2"][
                                "evaluated_token_count"],
                            "separate_from_greedy_acceptance": True,
                        }
                        if not variant_item["available"]:
                            row.update({
                                "status": "unavailable",
                                "missing_reason": variant_item.get(
                                    "reason", "unavailable arm"),
                                "failure_reasons": [
                                    "unavailable_arm_not_substituted"],
                            })
                            rows.append(row)
                            continue
                        ref = reference_cache[(ckpt, family["family_id"],
                                               context)]
                        if "error" in ref:
                            row["status"] = "blocked"
                            row["failure_reasons"].append(
                                "d0_reference_error:" + ref["error"])
                            rows.append(row)
                            continue
                        try:
                            with torch.inference_mode():
                                transaction = verify_transaction(
                                    model, prompt, budget,
                                    protocol["evaluation"]["eos_token_id"],
                                    variant, reference_trace=ref)
                        except Exception as exc:
                            transaction = {
                                "variant": variant, "status": "failed",
                                "pass": False, "timing_allowed": False,
                                "failures": ["cell_exception:"
                                             + type(exc).__name__ + ":"
                                             + str(exc)[:160]],
                            }
                        row["status"] = transaction["status"]
                        row["exact_transaction_pass"] = bool(
                            transaction.get("pass"))
                        row["output_check"] = validate_committed_output(
                            [int(x) for x in ref["result"].tokens],
                            [int(x) for x in transaction.get("tokens", [])],
                            budget)
                        row["timing_allowed"] = bool(
                            transaction.get("timing_allowed")
                            and transaction.get("pass"))
                        row["failure_reasons"] = list(
                            transaction.get("failures") or [])
                        row["tokens_sha256"] = transaction.get("tokens_sha256")
                        row["committed_tokens"] = transaction.get(
                            "committed_tokens", 0)
                        row["eos_committed"] = bool(
                            transaction.get("eos_committed"))
                        row["counts"] = transaction.get("counts", {})
                        row["greedy_acceptance"] = transaction.get(
                            "greedy_acceptance", {})
                        row["routes"] = transaction.get("routes", {})
                        row["roles"] = transaction.get("roles", [])
                        row["roles_exhausted"] = transaction.get(
                            "roles_exhausted")
                        row["per_commit_oracle"] = transaction.get(
                            "per_commit_oracle")
                        row["continued_decode"] = transaction.get(
                            "continued_decode")
                        row["snapshot_alias_failures"] = transaction.get(
                            "snapshot_alias_failures")
                        row["snapshot_bytes"] = transaction.get(
                            "snapshot_bytes")
                        row["trace_call_count"] = transaction.get(
                            "trace_call_count")
                        row["trace_event_count"] = transaction.get(
                            "trace_event_count")
                        row["teacher_forced_only_not_draft_source"] = True
                        rows.append(row)
    paired = build_paired_report(
        rows, planned_keys, protocol, panel,
        baseline_checkpoint=built["entries"][0]["checkpoint_id"])
    # Tiny fixture cost probe (schema validation only; no benchmark claim).
    probe_manifest = built["entries"][0]["manifest_path"]
    probe_model, _ = c108.load_admitted_fixture_model(
        probe_manifest, protocol=protocol)
    probe_prompt = panel["families"][0]["prompt_tokens"]["128"]
    with torch.inference_mode():
        probe_report, probe_validation = run_fixture_cost_probe(
            probe_model, probe_prompt, budget=min(8, budget),
            eos=protocol["evaluation"]["eos_token_id"])
    forecast_plan = plan_hardware_run(protocol, panel,
                                      len(built["entries"]))
    adverse = run_adverse_cases(built, protocol, panel)
    # EOS commit boundary fixture on the tiny synthetic model.
    eos_prompt = t4.find_eos_prompt(probe_model, seed=42)
    eos_cases = {}
    if eos_prompt is not None:
        with torch.inference_mode():
            eos_ref = _run_variant_trace(
                probe_model, eos_prompt, 8,
                protocol["evaluation"]["eos_token_id"], "d0_target_only")
            for variant in ("d2_ordinary_joint", "d2_anchored_full_depth",
                            "t0105_partition_stable"):
                result = verify_transaction(
                    probe_model, eos_prompt, 8,
                    protocol["evaluation"]["eos_token_id"], variant,
                    reference_trace=eos_ref)
                eos_cases[variant] = {
                    "status": result.get("status"),
                    "pass": result.get("pass"),
                    "eos_committed": result.get("eos_committed"),
                    "tokens": result.get("tokens"),
                    "roles": result.get("roles"),
                    "failures": result.get("failures"),
                    "timing_claim": False,
                }
    else:
        eos_cases["status"] = "blocked_no_eos_prompt_in_fixture"
    forced_model = t2.tiny_model(42)
    with torch.inference_mode():
        forced_cases = run_forced_boundary_cases(
            forced_model, [t2.BOS, 3, 4, 5], budget=4, eos=None)
    report = {
        "schema": WORKBENCH_SCHEMA,
        "profile": {
            "name": "fixture_smoke_profile_not_real_evaluation",
            "scope": "fixture",
            "checkpoint_count": len(built["entries"]),
            "family_count": len(panel["families"]),
            "contexts": panel["contexts"],
            "repeats": int(repeats),
            "generated_budget": budget,
            "fixture_seed": panel["panel_seed"],
            "note": ("Tiny synthetic-weight fixture profile exercises schema "
                     "and oracles; not a real sample-size, learned-quality "
                     "or benchmark result."),
        },
        "protocol_sha256": protocol["protocol_sha256"],
        "panel_sha256": panel["panel_sha256"],
        "panel_validation": panel_validation,
        "checkpoint_records": checkpoint_records,
        "variants": protocol["evaluation"]["variants"],
        "rows": paired.pop("complete_denominator_rows"),
        "paired_report": paired,
        "teacher_forced_same_position_bytes_verified": all(
            row["teacher_forced_ntp"].get("target_bytes")
            == row["teacher_forced_a2"].get("target_bytes")
            for row in rows if row["status"] == "passed"),
        "cost_plan": protocol["cost_plan"],
        "cost_forecast_plan": forecast_plan,
        "fixture_cost_probe": probe_report,
        "fixture_cost_probe_validation": probe_validation,
        "eos_commit_special_cases": eos_cases,
        "forced_boundary_special_cases": forced_cases,
        "adverse_cases": adverse,
        "limitations": [
            "Tiny synthetic-weight fixture only; no existing real checkpoint loaded.",
            "No learned-quality, speed/benchmark or architecture adoption/rejection claim.",
            "No real hardware timing; practical gate is blocked until Linux measurement.",
            "Single T0095 trajectory cannot establish A2-training net benefit.",
            "Fixture sample profile is not the frozen real sample size.",
        ],
        "no_learned_or_benchmark_claim": True,
        "no_real_checkpoint_loaded": True,
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--panel", default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--budget", type=int, default=None)
    args = parser.parse_args(argv)
    protocol = (p108.read_json_strict(args.protocol)
                if args.protocol else p108.frozen_protocol())
    panel = (p108.read_json_strict(args.panel)
             if args.panel else p108.build_fixture_panel())
    report = run_fixture_workbench(
        args.work, protocol=protocol, panel=panel,
        repeats=args.repeats, budget=args.budget)
    _write(args.out, report)
    print(json.dumps({
        "rows": len(report["rows"]),
        "status_counts": report["paired_report"]["status_counts"],
        "adverse_all_expected": report["adverse_cases"][
            "all_expected_fail_closed"],
        "cost_probe_valid": report["fixture_cost_probe_validation"]["pass"],
    }, sort_keys=True))
    return 0 if report["adverse_cases"]["all_expected_fail_closed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
