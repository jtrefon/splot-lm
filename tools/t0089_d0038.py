"""T0089 attempt-002 D0038 transaction/envelope and dispatch qualification.

Runs the T0082 I0 6M/12M/24M checkpoints on authored synthetic bilingual
prompts.  Correctness and prospective D0038 checks run before any timing:
same-partition transaction equivalence at unchanged atol/rtol, cross-partition
drift against an independent same-partition control, exact greedy/D0/D2/B1
tokens, per-round continuation/rejection/EOS/budget/future checks, and real
selected top-k order/set checks.  Timings are descriptive and separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common
import t0089_prompts
import t0050_pretraining as t50
import t0066_mtp_common as mtp
from experiment import parameter_digest
from splot.fast_decode import (DevicePrefix, DeviceRunner, decode_d0,
                               decode_d2_device, decode_d2_joint, greedy_token)
from splot.recurrent import RecurrentCache
from splot.speculative import ModelRunner, generate
from speculation_trace import run_d0

ATOL, RTOL = 1e-4, 1e-5
PAD, BOS, EOS = 0, 1, 2


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    common.write_json(path, value)


def sha_tokens(tokens):
    return hashlib.sha256(
        json.dumps(list(tokens), separators=(",", ":")).encode()).hexdigest()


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


def key_stats(left, right):
    joint = dict(left.states)
    fresh = dict(right.states)
    result = {}
    for key in sorted(fresh, key=str):
        ok, maximum, normalized = tree_stats(joint[key], fresh[key])
        result[str(key)] = {"pass": ok, "max_abs": maximum,
                            "max_norm": normalized}
    return result


def target_prefix_from_joint(joint):
    cache = joint.cache
    states = tuple((key, value) for key, value in cache.states
                   if key[0] in ("P", "C") or (key[0] == "Q" and key[1] == 2))
    prefix = RecurrentCache(cache.owner, cache.rows, 2, (2,), states,
                            cache.algorithm)
    return DevicePrefix(joint.length, prefix, joint.next_logits, joint.logits,
                        readouts=(2,), offset2_depth=None)


class Replay:
    def __init__(self, model, prompt, separate=False):
        self.joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                                  offset2_depths=(1,))
        self.target = DeviceRunner(model, loops=2, readouts=(2,))
        self.shallow = DeviceRunner(model, loops=1, readouts=(1,),
                                    offset2_depths=(1,))
        self.j = self.joint.advance(None, list(prompt))
        self.t = self.target.advance(None, list(prompt))
        self.s = self.shallow.advance(None, list(prompt))
        self.separate = separate
        self.max_cache = 0.0
        self.max_logits = 0.0
        self.rounds = 0
        self.failures = []

    def __call__(self, *, round, committed, state, shallow_state=None,
                 failed=False, rejected_offsets=()):
        self.rounds += 1
        self.j = self.joint.advance(self.j, committed)
        self.t = self.target.advance(self.t, committed)
        self.s = self.shallow.advance(self.s, committed)
        if not self.separate:
            ok, maximum, normalized = tree_stats(state.cache.states,
                                                 self.j.cache.states)
            if not ok:
                self.failures.append(f"round {round} joint cache")
            self.max_cache = max(self.max_cache, maximum or 0.0)
            for left, right, name in (
                    (state.next_logits, self.j.next_logits, "target"),
                    (state.next_logits1, self.j.next_logits1, "r1"),
                    (state.next_offset2, self.j.next_offset2, "off2")):
                ok, maximum, normalized = tree_stats(left, right)
                if not ok:
                    self.failures.append(f"round {round} joint {name} logits")
                self.max_logits = max(self.max_logits, maximum or 0.0)
            return
        ok, maximum, normalized = tree_stats(state.cache.states,
                                             self.t.cache.states)
        if not ok:
            self.failures.append(f"round {round} target cache")
        self.max_cache = max(self.max_cache, maximum or 0.0)
        ok, maximum, normalized = tree_stats(state.next_logits,
                                             self.t.next_logits)
        if not ok:
            self.failures.append(f"round {round} target logits")
        self.max_logits = max(self.max_logits, maximum or 0.0)
        if shallow_state is not None:
            ok, maximum, normalized = tree_stats(shallow_state.cache.states,
                                                 self.s.cache.states)
            if not ok:
                self.failures.append(f"round {round} shallow cache")
            self.max_cache = max(self.max_cache, maximum or 0.0)
            ok, maximum, normalized = tree_stats(
                shallow_state.next_logits1, self.s.next_logits1)
            if not ok:
                self.failures.append(f"round {round} shallow NTP logits")
            self.max_logits = max(self.max_logits, maximum or 0.0)
            ok, maximum, normalized = tree_stats(
                shallow_state.next_offset2, self.s.next_offset2)
            if not ok:
                self.failures.append(f"round {round} shallow offset2 logits")
            self.max_logits = max(self.max_logits, maximum or 0.0)


def route_check(out):
    ordered_mismatch = 0
    top1_mismatch = 0
    calls = 0
    for _, route in out.routing:
        selected = route.selected.detach()
        expected = route.probabilities.detach().topk(
            selected.shape[-1], dim=-1).indices
        if not torch.equal(selected, expected):
            ordered_mismatch += 1
        if not torch.equal(selected[:, 0],
                           route.probabilities.detach().argmax(-1)):
            top1_mismatch += 1
        calls += 1
    return {"calls": calls, "ordered_mismatch": ordered_mismatch,
            "top1_mismatch": top1_mismatch}


def run_case(model, prompt, generate_tokens, device):
    target = DeviceRunner(model, loops=2, readouts=(2,))
    joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                         offset2_depths=(1,))
    shallow = DeviceRunner(model, loops=1, readouts=(1,),
                           offset2_depths=(1,))
    ref_target = ModelRunner(model, 2)
    ref_shallow = ModelRunner(model, 1, offset2=True)

    replay_joint = Replay(model, prompt, separate=False)
    d2_joint = decode_d2_joint(joint, prompt, generate_tokens,
                               commit_observer=replay_joint)
    replay_separate = Replay(model, prompt, separate=True)
    d2_separate = decode_d2_device(
        target, shallow, prompt, generate_tokens,
        commit_observer=replay_separate)
    d0 = decode_d0(target, prompt, generate_tokens)
    ref0 = run_d0(ref_target, prompt, generate_tokens, greedy=True)
    refd2 = generate(ref_target, ref_shallow, prompt, generate_tokens,
                     strategy="D2", draft_length=2, greedy=True,
                     rng=torch.Generator().manual_seed(42))
    tokens_ok = (d2_joint.tokens == d0.tokens == d2_separate.tokens
                 == tuple(ref0.tokens) == tuple(refd2.tokens))

    # Same-partition transaction equivalence at unchanged tolerance.
    fresh_target = target.advance(None, prompt + list(d0.tokens))
    fresh_shallow = shallow.advance(None, prompt + list(d0.tokens))
    joint_q2 = key_stats(d2_joint.prefix.cache, fresh_target.cache)
    joint_q1 = key_stats(d2_joint.prefix.cache, fresh_shallow.cache)
    separate_target = key_stats(d2_separate.prefix.cache, fresh_target.cache)
    separate_shallow = key_stats(d2_separate.shallow_prefix.cache,
                                 fresh_shallow.cache)
    one_shot_bad = [key for key, row in joint_q2.items() if not row["pass"]]

    # Prospective D0038 cross-partition gate: joint drift must stay inside the
    # independently measured same-partition separate-control envelope.
    details = {}
    gate = True
    for key, row in joint_q2.items():
        control = max(1.0, separate_target.get(key, {"max_norm": 0.0})["max_norm"])
        passed = row["max_norm"] <= control
        details["q2|" + key] = {"joint": row["max_norm"], "control": control,
                                "pass": passed}
        gate = gate and passed
    for key, row in joint_q1.items():
        control = max(1.0, separate_shallow.get(key, {"max_norm": 0.0})["max_norm"])
        passed = row["max_norm"] <= control
        details["q1|" + key] = {"joint": row["max_norm"], "control": control,
                                "pass": passed}
        gate = gate and passed

    # Continued future from the joint prefix versus a fresh prefill.
    continued = decode_d0(target, prompt, generate_tokens,
                          prefix=target_prefix_from_joint(d2_joint.prefix))
    fresh_continuation = decode_d0(target, prompt, generate_tokens,
                                   prefix=fresh_target)
    future_ok = continued.tokens == fresh_continuation.tokens
    future_stats = key_stats(
        continued.prefix.cache,
        target.advance(None, prompt + list(d0.tokens)
                       + list(continued.tokens)).cache)

    # Forced rejection at positions 1 and 2.
    if len(d0.tokens) >= 2:
        wrong1 = (d0.tokens[0] + 1) % model.config.dense.vocab_size
        wrong2 = (d0.tokens[1] + 1) % model.config.dense.vocab_size
        first = decode_d2_joint(joint, prompt, 2,
                                forced_drafts=[[wrong1, d0.tokens[1]]])
        second = decode_d2_joint(joint, prompt, 2,
                                 forced_drafts=[[d0.tokens[0], wrong2]])
        forced_ok = (first.tokens == d0.tokens[:2]
                     and second.tokens == d0.tokens[:2]
                     and bool(first.rejected_offsets)
                     and first.rejected_offsets[0] == 1
                     and bool(second.rejected_offsets)
                     and second.rejected_offsets[0] == 2)
    else:
        forced_ok = True

    # EOS and budget edges.
    eos_d = decode_d0(target, prompt, 3, eos=d0.tokens[0])
    eos_j = decode_d2_joint(joint, prompt, 3, eos=d0.tokens[0])
    eos_ok = (eos_d.tokens == (d0.tokens[0],)
              and eos_j.tokens == (d0.tokens[0],)
              and eos_d.prefix.length == len(prompt) + 1
              and eos_j.prefix.length == len(prompt) + 1)
    budget_ok = all(
        decode_d0(target, prompt, budget, eos=EOS).tokens
        == decode_d2_joint(joint, prompt, budget, eos=EOS).tokens
        for budget in (0, 1, 2, 3))

    # Real selected top-k order/sets on a direct forward.
    x = torch.tensor([prompt], dtype=torch.long, device=device)
    doc = torch.zeros_like(x)
    pos = torch.arange(len(prompt), device=device)[None, :]
    valid = torch.ones_like(x, dtype=torch.bool)
    with torch.inference_mode():
        out = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                    offset2_depths=(1, 2))
    routes = route_check(out)
    route_ok = (routes["ordered_mismatch"] == 0
                and routes["top1_mismatch"] == 0)

    # B1 selected dispatch: reference/b1 tokens, cache, logits and routes.
    model.disable_sparse_fast_decode()
    reference, reference_stats = run_b1(model, target, prompt, generate_tokens,
                                        sparse=False)
    model.enable_sparse_fast_decode()
    model.reset_sparse_fast_decode_stats()
    fast, fast_stats = run_b1(model, target, prompt, generate_tokens,
                              sparse=True)
    doc_ok = doc_boundary_check(model, prompt, device)
    step_ok, step_stats = b1_step_check(model, joint, prompt, d0.tokens[0])
    b1_ok = (reference["tokens"] == fast["tokens"]
             and tree_stats(reference["next_logits"], fast["next_logits"])[0]
             and tree_stats(reference["cache"].states,
                            fast["cache"].states)[0]
             and reference["cache"].rows == fast["cache"].rows
             and reference["cache"].loops == fast["cache"].loops
             and reference["cache"].readouts == fast["cache"].readouts
             and reference["cache"].algorithm == fast["cache"].algorithm
             and step_ok)
    model.disable_sparse_fast_decode()

    failures = ([] if tokens_ok else ["tokens"])
    failures += replay_joint.failures + replay_separate.failures
    if not gate:
        failures.append("d0038_cross_partition")
    if not future_ok:
        failures.append("future")
    if not forced_ok:
        failures.append("forced")
    if not eos_ok:
        failures.append("eos")
    if not budget_ok:
        failures.append("budget")
    if not route_ok:
        failures.append("topk_order")
    if not b1_ok:
        failures.append("b1")
    if not doc_ok:
        failures.append("document_boundary")
    return {
        "tokens_ok": tokens_ok,
        "d0_tokens": list(d0.tokens),
        "d2_joint_tokens": list(d2_joint.tokens),
        "d2_separate_tokens": list(d2_separate.tokens),
        "output_sha256": sha_tokens(d0.tokens),
        "committed": len(d0.tokens),
        "accepted": d2_joint.accepted,
        "rejected": d2_joint.rejected,
        "proposed": d2_joint.proposed,
        "transaction_joint_cache_max": replay_joint.max_cache,
        "transaction_joint_logit_max": replay_joint.max_logits,
        "transaction_separate_cache_max": replay_separate.max_cache,
        "transaction_separate_logit_max": replay_separate.max_logits,
        "transaction_failures": failures[:16],
        "one_shot_bad_keys": one_shot_bad,
        "d0038_gate": gate,
        "d0038_details": details,
        "future_ok": future_ok,
        "future_stats": future_stats,
        "forced_ok": forced_ok,
        "eos_ok": eos_ok,
        "budget_ok": budget_ok,
        "routes": routes,
        "route_ok": route_ok,
        "doc_ok": doc_ok,
        "b1_ok": b1_ok,
        "b1_reference_stats": reference_stats,
        "b1_fast_stats": fast_stats,
        "b1_step_stats": step_stats,
        "failures": failures,
        "passed": not failures,
    }


def doc_boundary_check(model, prompt, device):
    if len(prompt) < 128:
        return True
    x = torch.tensor([prompt[:64] + prompt[64:128]], dtype=torch.long,
                     device=device)
    doc = torch.tensor([[0] * 64 + [1] * 64], dtype=torch.long,
                       device=device)
    pos = torch.tensor([list(range(64)) + list(range(64))], dtype=torch.long,
                       device=device)
    valid = torch.ones_like(x, dtype=torch.bool)
    model.disable_sparse_fast_decode()
    with torch.inference_mode():
        reference = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                          offset2_depths=(1, 2))
    model.enable_sparse_fast_decode()
    with torch.inference_mode():
        fast = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                     offset2_depths=(1, 2))
    model.disable_sparse_fast_decode()
    return (tree_stats(reference.logits[2], fast.logits[2])[0]
            and route_equal(reference.routing, fast.routing))


def b1_step_check(model, joint, prompt, token):
    prefix = joint.advance(None, prompt)
    x = torch.tensor([[token]], dtype=torch.long, device=prefix.next_logits.device)
    doc = torch.zeros_like(x)
    pos = torch.tensor([[prefix.length]], device=x.device)
    valid = torch.ones_like(x, dtype=torch.bool)
    model.disable_sparse_fast_decode()
    with torch.inference_mode():
        reference = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                          offset2_depths=(1, 2), cache=prefix.cache,
                          use_cache=True)
    model.enable_sparse_fast_decode()
    model.reset_sparse_fast_decode_stats()
    with torch.inference_mode():
        fast = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                     offset2_depths=(1, 2), cache=prefix.cache,
                     use_cache=True)
    stats = model.sparse_fast_decode_stats()
    model.disable_sparse_fast_decode()
    ok = (route_equal(reference.routing, fast.routing)
          and tree_stats(reference.logits[2], fast.logits[2])[0]
          and tree_stats(reference.cache.states, fast.cache.states)[0])
    return ok, stats


def route_equal(left, right):
    if len(left) != len(right):
        return False
    for (left_key, left_route), (right_key, right_route) in zip(left, right):
        if left_key != right_key:
            return False
        if not torch.equal(left_route.selected, right_route.selected):
            return False
        if not torch.allclose(left_route.probabilities,
                              right_route.probabilities,
                              atol=1e-6, rtol=1e-6):
            return False
        if not torch.allclose(left_route.weights, right_route.weights,
                              atol=1e-6, rtol=1e-6):
            return False
    return True


def run_b1(model, target, prompt, generate_tokens, sparse):
    state = target.advance(None, prompt)
    tokens = []
    with torch.inference_mode():
        for index in range(generate_tokens):
            token = greedy_token(state.next_logits)
            tokens.append(token)
            state = target.advance(state, [token])
            if token == EOS:
                break
        x = torch.tensor([prompt], dtype=torch.long,
                         device=state.next_logits.device)
        doc = torch.zeros_like(x)
        pos = torch.arange(len(prompt), device=x.device)[None, :]
        valid = torch.ones_like(x, dtype=torch.bool)
        out = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                    offset2_depths=(1, 2))
    return {
        "tokens": tuple(tokens),
        "next_logits": state.next_logits,
        "cache": state.cache,
        "routing": out.routing,
    }, model.sparse_fast_decode_stats()


def timed(fn, device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    value = fn()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return value, time.perf_counter() - started


def run_timing(model, tokenizer_path, checkpoint, device, repeats, generate_tokens,
               prompt_limit=None, stage=None):
    target = DeviceRunner(model, loops=2, readouts=(2,))
    joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                         offset2_depths=(1,))
    shallow = DeviceRunner(model, loops=1, readouts=(1,),
                           offset2_depths=(1,))
    runs = []
    prompts = []
    entries = t0089_prompts.PROMPTS[:prompt_limit] if prompt_limit else \
        t0089_prompts.PROMPTS
    for entry in entries:
        prompts.append((entry["id"], entry["language"],
                        t0089_prompts.token_ids(tokenizer_path, entry["id"])))
    systems = ("d0_reference", "d0_b1", "d2_joint", "d2_separate")
    for prompt_id, language, tokens in prompts:
        for context in (128, 512):
            prompt = tokens[:context]
            for system in systems:
                for _ in range(2):
                    run_system(model, target, joint, shallow, system, prompt,
                               generate_tokens)
            for repeat in range(repeats):
                order = systems if repeat % 2 == 0 else tuple(reversed(systems))
                for system in order:
                    value, seconds = timed(
                        lambda: run_system(model, target, joint, shallow,
                                           system, prompt, generate_tokens),
                        device)
                    runs.append({
                        "prompt_id": prompt_id,
                        "language": language,
                        "context": context,
                        "repeat": repeat,
                        "system": system,
                        "committed": len(value),
                        "seconds": seconds,
                        "output_sha256": sha_tokens(value),
                    })
                    if stage is not None:
                        mtp.write_atomic(stage, {
                            "updated_monotonic": time.monotonic(),
                            "phase": "timing", "checkpoint": checkpoint,
                            "prompt_id": prompt_id, "context": context,
                            "system": system, "repeat": repeat,
                            "runs": len(runs)})
    pairs = []
    for prompt_id, language, tokens in prompts:
        for context in (128, 512):
            for system in systems:
                values = [row["seconds"] for row in runs
                          if row["prompt_id"] == prompt_id
                          and row["context"] == context
                          and row["system"] == system]
                if values:
                    pairs.append({
                        "prompt_id": prompt_id,
                        "language": language,
                        "context": context,
                        "system": system,
                        "median_seconds": statistics.median(values),
                        "min_seconds": min(values),
                        "max_seconds": max(values),
                    })
    return {"runs": runs, "pairs": pairs}


def run_system(model, target, joint, shallow, system, prompt, generate_tokens):
    if system == "d0_reference":
        model.disable_sparse_fast_decode()
        result = decode_d0(target, prompt, generate_tokens, eos=EOS)
    elif system == "d0_b1":
        model.enable_sparse_fast_decode()
        result = decode_d0(target, prompt, generate_tokens, eos=EOS)
        model.disable_sparse_fast_decode()
    elif system == "d2_joint":
        result = decode_d2_joint(joint, prompt, generate_tokens, eos=EOS)
    elif system == "d2_separate":
        result = decode_d2_device(target, shallow, prompt, generate_tokens,
                                  eos=EOS)
    else:
        raise ValueError(system)
    return result.tokens


def summarize_timing(timing):
    by = {}
    for context in (128, 512):
        by[str(context)] = {}
        for system in ("d0_reference", "d0_b1", "d2_joint", "d2_separate"):
            values = [row["median_seconds"] for row in timing["pairs"]
                      if row["context"] == context and row["system"] == system]
            by[str(context)][system] = {
                "median_seconds": statistics.median(values) if values else None,
                "p95_seconds": (statistics.quantiles(values, n=20)[18]
                                if len(values) >= 2 else
                                (values[0] if values else None)),
                "cases": len(values),
            }
    baselines = {}
    for context in (128, 512):
        base = by[str(context)]["d0_reference"]["median_seconds"]
        baselines[str(context)] = {
            system: (1 - value["median_seconds"] / base
                     if base and value["median_seconds"] else None)
            for system, value in by[str(context)].items()
        }
    return {"by_context": by, "relative_to_d0_reference": baselines}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--prompt-manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only-label", default=None)
    parser.add_argument("--prompt-limit", type=int, default=None)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()
    frozen = load(args.prompt_manifest)
    built = t0089_prompts.build(args.tokenizer)
    if frozen["prompts"] != built["prompts"]:
        raise RuntimeError("synthetic prompt digest mismatch")
    if frozen["tokenizer_sha256"] != built["tokenizer_sha256"]:
        raise RuntimeError("tokenizer digest mismatch")
    entries = load(args.checkpoints)
    if args.only_label:
        entries = [row for row in entries if row["label"] == args.only_label]
    if args.device == "cuda":
        t50.configure_cuda()
    summary = {
        "schema": "splot-t0089-d0038-v1",
        "prompt_manifest_sha256": common.sha256_file(args.prompt_manifest),
        "tokenizer_sha256": common.sha256_file(args.tokenizer),
        "generate_tokens": args.generate,
        "repeats": args.repeats,
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "checkpoints": {},
        "test_blocks_read": False,
    }
    for entry in entries:
        label = entry["label"]
        config = load(entry["config"])
        state = torch.load(entry["path"], map_location="cpu", weights_only=True)
        if common.sha256_file(entry["path"]) != entry["expected_sha256"]:
            raise RuntimeError(f"{label} checkpoint hash mismatch")
        t50.seed_all(config["training"]["seed"])
        model, family, _ = t50.build_model(config, args.device)
        if family != "splot":
            raise RuntimeError("SPLOT model required")
        model.load_state_dict(state["model"])
        model.eval()
        identity = state.get("identity", {})
        if identity.get("config_sha256") != common.sha256_bytes(
                common.canonical(config)):
            raise RuntimeError(f"{label} config identity mismatch")
        if identity.get("manifest_sha256") != entry["manifest_sha256"]:
            raise RuntimeError(f"{label} manifest identity mismatch")
        cases = []
        prompt_entries = (t0089_prompts.PROMPTS[:args.prompt_limit]
                          if args.prompt_limit else t0089_prompts.PROMPTS)
        for prompt_entry in prompt_entries:
            tokens = t0089_prompts.token_ids(args.tokenizer, prompt_entry["id"])
            for context in (128, 512):
                if len(tokens) < context:
                    raise RuntimeError(f"prompt {prompt_entry['id']} too short")
                case = run_case(model, tokens[:context], args.generate,
                                args.device)
                case.update({"prompt_id": prompt_entry["id"],
                             "language": prompt_entry["language"],
                             "context": context})
                cases.append(case)
                if args.stage is not None:
                    mtp.write_atomic(args.stage, {
                        "updated_monotonic": time.monotonic(),
                        "phase": "correctness", "checkpoint": label,
                        "cases": len(cases), "total": 16})
        correctness = {
            "cases": cases,
            "failures": sum(1 for case in cases if not case["passed"]),
            "d0038_gate_failures": sum(1 for case in cases
                                        if not case["d0038_gate"]),
            "route_failures": sum(1 for case in cases if not case["route_ok"]),
            "b1_failures": sum(1 for case in cases if not case["b1_ok"]),
            "transaction_max_cache": max(case["transaction_joint_cache_max"]
                                         for case in cases),
            "transaction_max_logit": max(case["transaction_joint_logit_max"]
                                         for case in cases),
        }
        timing = run_timing(model, args.tokenizer, label, args.device,
                            args.repeats, args.generate, args.prompt_limit,
                            stage=args.stage)
        record = {
            "label": label,
            "checkpoint_sha256": common.sha256_file(entry["path"]),
            "checkpoint_bytes": Path(entry["path"]).stat().st_size,
            "model_digest": parameter_digest(model),
            "model_parameters": sum(parameter.numel()
                                    for parameter in model.parameters()),
            "identity": {
                "config_match": True,
                "manifest_match": True,
                "objective": identity.get("objective"),
            },
            "correctness": correctness,
            "timing": timing,
            "timing_summary": summarize_timing(timing),
            "peak_allocated_bytes": (int(torch.cuda.max_memory_allocated(args.device))
                                     if args.device == "cuda" else None),
            "peak_reserved_bytes": (int(torch.cuda.max_memory_reserved(args.device))
                                    if args.device == "cuda" else None),
            "passed": correctness["failures"] == 0,
            "test_blocks_read": False,
        }
        summary["checkpoints"][label] = record
        write(out / f"stage-a-{label}.json", record)
        print(json.dumps({
            "label": label,
            "failures": correctness["failures"],
            "d0038_gate_failures": correctness["d0038_gate_failures"],
            "transaction_max_cache": correctness["transaction_max_cache"],
            "transaction_max_logit": correctness["transaction_max_logit"],
        }, indent=2), flush=True)
    summary["passed"] = all(row["passed"] for row in summary["checkpoints"].values())
    write(out / "stage-a-summary.json", summary)
    print(json.dumps({"passed": summary["passed"],
                      "checkpoints": sorted(summary["checkpoints"])}, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
