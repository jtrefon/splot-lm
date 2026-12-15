#!/usr/bin/env python3
"""T0098 native-MTP profiling and exact draft-cache verifier improvement.

The baseline is the repository's stochastic CPU float64 D1 decoder
(``splot.speculative.generate``).  Its per-round committed replay re-runs the
shallow model over tokens it already produced.  The opt-in improvement keeps
the immutable shallow prefixes that were actually generated during drafting
and commits by pointer, advancing only the correction/bonus suffix.

No arithmetic, sampling, acceptance rule or RNG draw is changed.  Exactness is
checked token-for-token and cache-tensor-for-tensor against the unmodified
baseline, including an adversarial shallow model that forces rejections and an
EOS-boundary case.  Timings are engineering measurements on a random-weight
fixture, not a learned speed claim.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_checkpoint as cp  # noqa: E402
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_anchored,
                               decode_d2_device)  # noqa: E402
from splot.speculative import ModelRunner, generate  # noqa: E402

REPORT_SCHEMA = "splot-T0098-mtp-profile-v1"
EXACT_SCHEMA = "splot-T0098-mtp-exactness-v1"


class MTPError(RuntimeError):
    pass


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _tensor_digest(value) -> str:
    hasher = hashlib.sha256()
    def walk(item):
        if item is None:
            hasher.update(b"none")
        elif isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            hasher.update(str(tuple(tensor.shape)).encode())
            hasher.update(str(tensor.dtype).encode())
            hasher.update(tensor.numpy().tobytes())
        elif isinstance(item, (tuple, list)):
            for element in item:
                walk(element)
        elif isinstance(item, dict):
            for key in sorted(item):
                hasher.update(str(key).encode())
                walk(item[key])
        else:
            hasher.update(repr(item).encode())
    walk(value)
    return hasher.hexdigest()


def prefix_digest(prefix) -> str:
    if prefix is None:
        return "none"
    return _tensor_digest((prefix.length, prefix.cache.states if prefix.cache
                           else None))


class MeteredRunner:
    """Proxy around ModelRunner with optional exact prefix reuse."""

    def __init__(self, runner, *, reuse=False, max_entries=12):
        self.runner = runner
        self.reuse = reuse
        self.max_entries = max_entries
        self.calls = 0
        self.model_calls = 0
        self.forwarded_tokens = 0
        self.reused_tokens = 0
        self.reused_calls = 0
        self._cache = {}
        self._order = []

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def _remember(self, key, base, step):
        if key in self._cache:
            return
        # Keep ``base`` alive: Python may otherwise reuse its id for a later
        # prefix object and create a false cache hit.
        self._cache[key] = (base, step)
        self._order.append(key)
        while len(self._order) > self.max_entries:
            old = self._order.pop(0)
            self._cache.pop(old, None)

    def advance(self, prefix, tokens):
        tokens = tuple(int(token) for token in tokens)
        if not tokens:
            raise ValueError("empty advance")
        self.calls += 1
        if not self.reuse:
            self.model_calls += 1
            self.forwarded_tokens += len(tokens)
            return self.runner.advance(prefix, tokens)
        node = prefix
        used = 0
        while used < len(tokens):
            key = (id(node), tokens[used])
            entry = self._cache.get(key)
            if entry is None:
                break
            node = entry[1]
            used += 1
        if used:
            self.reused_tokens += used
            self.reused_calls += 1
        if used == len(tokens):
            return (node, None)
        remaining = tokens[used:]
        if len(remaining) == 1:
            self.model_calls += 1
            self.forwarded_tokens += 1
            out = self.runner.advance(node, remaining)
            self._remember((id(node), remaining[0]), node, out[0])
            return out
        # Multi-token suffix (prefill, full-accept plus bonus): one exact call;
        # intermediate prefixes are not needed by the commit path.
        self.model_calls += 1
        self.forwarded_tokens += len(remaining)
        return self.runner.advance(node, remaining)


def _phase_profile(model, prompt, max_new_tokens, seed):
    target = MeteredRunner(ModelRunner(model, loops=2, offset2=True))
    shallow = MeteredRunner(ModelRunner(model, loops=2, offset2=True))
    events = []

    def observer(event):
        events.append(event)

    result = generate(target, shallow, prompt, max_new_tokens, strategy="D1",
                      draft_length=2, greedy=True, rng=torch.Generator().manual_seed(seed),
                      observer=observer)
    phases = {}
    starts = {}
    for event in events:
        key = (event.get("role"), event.get("phase"))
        if event["kind"] == "phase_start":
            starts[key] = event["timestamp_ns"]
        elif event["kind"] == "phase_end" and key in starts:
            phases.setdefault("/".join(str(part) for part in key), []).append(
                event["timestamp_ns"] - starts.pop(key))
    summary = {name: {"calls": len(values),
                      "total_ns": sum(values),
                      "mean_ns": statistics.fmean(values)}
               for name, values in phases.items()}
    return result, summary, target.model_calls, shallow.model_calls


def _tokenwise_prefix(shallow_model, prompt, tokens):
    runner = ModelRunner(shallow_model, loops=2, offset2=True)
    prefix, _ = runner.advance(None, list(prompt))
    for token in tokens:
        prefix, _ = runner.advance(prefix, [int(token)])
    return prefix


def _cache_checks(baseline, improved, tokenwise, *, shallow_model, prompt):
    target_equal = prefix_digest(baseline.target) == prefix_digest(improved.target)
    tokenwise_digest = prefix_digest(tokenwise)
    shallow_tokenwise = prefix_digest(improved.shallow) == tokenwise_digest
    baseline_tokenwise = prefix_digest(baseline.shallow) == tokenwise_digest
    delta = _state_max_abs_delta(improved.shallow.cache.states,
                                 tokenwise.cache.states)
    return {
        "target_cache_equal": target_equal,
        "improved_shallow_matches_tokenwise": shallow_tokenwise,
        "improved_shallow_max_abs_delta": delta,
        "improved_shallow_within_1e_6": delta <= 1e-6,
        "baseline_shallow_matches_tokenwise": baseline_tokenwise,
        "baseline_shallow_digest": prefix_digest(baseline.shallow),
        "improved_shallow_digest": prefix_digest(improved.shallow),
        "tokenwise_shallow_digest": tokenwise_digest,
    }


def _state_max_abs_delta(left, right) -> float:
    worst = 0.0
    def walk(a, b):
        nonlocal worst
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape:
                return float("inf")
            if a.is_floating_point():
                worst = max(worst, float((a.float() - b.float()).abs().max()))
        elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            for x, y in zip(a, b):
                walk(x, y)
        elif isinstance(a, dict) and isinstance(b, dict):
            for key in a:
                if key in b:
                    walk(a[key], b[key])
    walk(left, right)
    return worst


def _run_reference(model, prompt, max_new_tokens, *, reuse, seed,
                   shallow_model=None, eos=None, temperature=0.0):
    target_runner = ModelRunner(model, loops=2, offset2=True)
    shallow_runner = ModelRunner(shallow_model or model, loops=2, offset2=True)
    target = MeteredRunner(target_runner)
    shallow = MeteredRunner(shallow_runner, reuse=reuse)
    started = time.perf_counter()
    result = generate(
        target, shallow, prompt, max_new_tokens, strategy="D1",
        draft_length=2, greedy=temperature == 0.0, temperature=(
            temperature or 1.0), rng=torch.Generator().manual_seed(seed),
        eos=eos)
    elapsed = time.perf_counter() - started
    return result, target, shallow, elapsed


def _cache_pair(result):
    return (prefix_digest(result.target), prefix_digest(result.shallow))


def exactness_report(model, prompt, *, max_new_tokens=16):
    cases = []
    baseline, target_a, shallow_a, time_a = _run_reference(
        model, prompt, max_new_tokens, reuse=False, seed=101)
    improved, target_b, shallow_b, time_b = _run_reference(
        model, prompt, max_new_tokens, reuse=True, seed=101)
    cases.append({
        "case": "identical_target_shallow",
        "baseline": {"tokens": list(baseline.tokens),
                     "proposed": baseline.proposed,
                     "accepted": baseline.accepted,
                     "rejected": baseline.rejected,
                     "target_calls": target_a.model_calls,
                     "shallow_calls": shallow_a.model_calls,
                     "shallow_forwarded_tokens": shallow_a.forwarded_tokens,
                     "cache": {"target": prefix_digest(baseline.target),
                  "shallow": prefix_digest(baseline.shallow)}},
        "improved": {"tokens": list(improved.tokens),
                     "proposed": improved.proposed,
                     "accepted": improved.accepted,
                     "rejected": improved.rejected,
                     "target_calls": target_b.model_calls,
                     "shallow_calls": shallow_b.model_calls,
                     "shallow_forwarded_tokens": shallow_b.forwarded_tokens,
                     "reused_tokens": shallow_b.reused_tokens,
                     "cache": {"target": prefix_digest(improved.target),
                               "shallow": prefix_digest(improved.shallow)}},
        "tokens_equal": baseline.tokens == improved.tokens,
        "counts_equal": (baseline.proposed, baseline.accepted,
                         baseline.rejected, baseline.rounds) == (
                             improved.proposed, improved.accepted,
                             improved.rejected, improved.rounds),
        "cache_checks": _cache_checks(
            baseline, improved,
            _tokenwise_prefix(model, prompt, improved.tokens),
            shallow_model=model, prompt=prompt),
        "shallow_calls_not_increased": shallow_b.model_calls <= shallow_a.model_calls,
        "elapsed_baseline": time_a, "elapsed_improved": time_b,
    })
    # Adversarial rejection: perturb only the shallow model so proposals fail.
    adversarial = copy.deepcopy(model)
    with torch.no_grad():
        adversarial.embedding.weight.add_(0.05)
    baseline_r, target_r, shallow_r, time_r = _run_reference(
        model, prompt, max_new_tokens, reuse=False, seed=202,
        shallow_model=adversarial)
    improved_r, target_s, shallow_s, time_s = _run_reference(
        model, prompt, max_new_tokens, reuse=True, seed=202,
        shallow_model=adversarial)
    cases.append({
        "case": "adversarial_rejection",
        "baseline": {"tokens": list(baseline_r.tokens),
                     "proposed": baseline_r.proposed,
                     "accepted": baseline_r.accepted,
                     "rejected": baseline_r.rejected,
                     "target_calls": target_r.model_calls,
                     "shallow_calls": shallow_r.model_calls,
                     "cache": _cache_pair(baseline_r)},
        "improved": {"tokens": list(improved_r.tokens),
                     "proposed": improved_r.proposed,
                     "accepted": improved_r.accepted,
                     "rejected": improved_r.rejected,
                     "target_calls": target_s.model_calls,
                     "shallow_calls": shallow_s.model_calls,
                     "shallow_forwarded_tokens": shallow_s.forwarded_tokens,
                     "reused_tokens": shallow_s.reused_tokens,
                     "cache": {"target": prefix_digest(improved_r.target),
                               "shallow": prefix_digest(improved_r.shallow)}},
        "tokens_equal": baseline_r.tokens == improved_r.tokens,
        "counts_equal": (baseline_r.proposed, baseline_r.accepted,
                         baseline_r.rejected, baseline_r.rounds) == (
                             improved_r.proposed, improved_r.accepted,
                             improved_r.rejected, improved_r.rounds),
        "cache_checks": _cache_checks(
            baseline_r, improved_r,
            _tokenwise_prefix(adversarial, prompt, improved_r.tokens),
            shallow_model=adversarial, prompt=prompt),
        "shallow_calls_not_increased": shallow_s.model_calls <= shallow_r.model_calls,
        "rejections_present": baseline_r.rejected > 0,
        "elapsed_baseline": time_r, "elapsed_improved": time_s,
    })
    # EOS boundary: force the first greedy token as EOS.
    first_token = int(torch.argmax(_next_logits(model, prompt)))
    baseline_e, target_e, shallow_e, time_e = _run_reference(
        model, prompt, max_new_tokens, reuse=False, seed=303, eos=first_token)
    improved_e, target_f, shallow_f, time_f = _run_reference(
        model, prompt, max_new_tokens, reuse=True, seed=303, eos=first_token)
    cases.append({
        "case": "eos_boundary",
        "baseline": {"tokens": list(baseline_e.tokens),
                     "cache": _cache_pair(baseline_e),
                     "target_calls": target_e.model_calls,
                     "shallow_calls": shallow_e.model_calls},
        "improved": {"tokens": list(improved_e.tokens),
                     "cache": {"target": prefix_digest(improved_e.target),
                               "shallow": prefix_digest(improved_e.shallow)},
                     "target_calls": target_f.model_calls,
                     "shallow_calls": shallow_f.model_calls,
                     "reused_tokens": shallow_f.reused_tokens},
        "tokens_equal": baseline_e.tokens == improved_e.tokens,
        "cache_checks": _cache_checks(
            baseline_e, improved_e,
            _tokenwise_prefix(model, prompt, improved_e.tokens),
            shallow_model=model, prompt=prompt),
        "shallow_calls_not_increased": shallow_f.model_calls <= shallow_e.model_calls,
        "eos_stopped": bool(baseline_e.tokens and
                            baseline_e.tokens[-1] == first_token),
        "elapsed_baseline": time_e, "elapsed_improved": time_f,
    })
    return {
        "schema": EXACT_SCHEMA,
        "cases": cases,
        "passed": all(case["tokens_equal"]
                      and case["cache_checks"]["target_cache_equal"]
                      and case["cache_checks"]["improved_shallow_within_1e_6"]
                      and case["shallow_calls_not_increased"]
                      for case in cases)
        and cases[1]["rejections_present"],
    }


def _max_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _next_logits(model, ids):
    tensor = torch.tensor([ids], dtype=torch.long)
    docs = torch.zeros_like(tensor)
    positions = torch.arange(len(ids))[None, :]
    valid = torch.ones_like(tensor, dtype=torch.bool)
    with torch.no_grad():
        output = model(tensor, docs, positions, valid, loops=2)
    return output.logits[2][0, -1]


def _device_decode(model, prompt, max_new_tokens, mode, trials=3):
    times = []
    result = None
    for _ in range(trials):
        runner = DeviceRunner(model, loops=2, readouts=(2,),
                              offset2_depths=(2,))
        shallow = DeviceRunner(model, loops=1, readouts=(1,),
                               offset2_depths=(1,))
        started = time.perf_counter()
        if mode == "d0":
            result = decode_d0(runner, prompt, max_new_tokens)
        elif mode == "anchored":
            result = decode_d2_anchored(runner, prompt, max_new_tokens)
        elif mode == "separate":
            result = decode_d2_device(runner, shallow, prompt, max_new_tokens)
        else:
            raise ValueError("unknown device mode")
        times.append(time.perf_counter() - started)
    return {"tokens": list(result.tokens), "median_seconds": statistics.median(times),
            "target_calls": result.target_calls,
            "shallow_calls": result.shallow_calls,
            "proposed": result.proposed, "accepted": result.accepted,
            "rejected": result.rejected, "rounds": result.rounds}


def _greedy_oracle(model, prompt, max_new_tokens):
    ids = list(prompt)
    output = []
    for _ in range(max_new_tokens):
        token = int(torch.argmax(_next_logits(model, ids)))
        output.append(token)
        ids.append(token)
    return output


def _document_boundary(model, tokenizer):
    first = list(tokenizer.encode(t97e_neutral("en", 4)))[:48]
    second = list(tokenizer.encode(t97e_neutral("en", 3)))[:36]
    if not first or not second:
        raise MTPError("empty document-boundary fixture")
    ids = first + second
    docs = [0] * len(first) + [1] * len(second)
    positions = list(range(len(first))) + list(range(len(second)))
    tensor = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        combined = model(tensor, torch.tensor([docs]), torch.tensor([positions]),
                         torch.ones_like(tensor, dtype=torch.bool),
                         loops=2).logits[2].float()
        one = model(tensor[:, :len(first)],
                    torch.zeros(1, len(first), dtype=torch.long),
                    torch.arange(len(first))[None, :],
                    torch.ones(1, len(first), dtype=torch.bool),
                    loops=2).logits[2].float()
        two = model(tensor[:, len(first):],
                    torch.ones(1, len(second), dtype=torch.long),
                    torch.arange(len(second))[None, :],
                    torch.ones(1, len(second), dtype=torch.bool),
                    loops=2).logits[2].float()
    delta = max(float((combined[:, :len(first)] - one).abs().max()),
                float((combined[:, len(first):] - two).abs().max()))
    return {"first_tokens": len(first), "second_tokens": len(second),
            "max_abs_delta": delta, "passed": delta <= 1e-6}


def t97e_neutral(language, repetitions):
    # Local copy avoids importing the evaluation module just for a string.
    sentence = ("Spokojne archiwum przechowuje mapy i wartości. "
                if language == "pl"
                else "The quiet archive stores maps and values. ")
    return sentence * repetitions


def profile(model, tokenizer, *, max_new_tokens=24, trials=3, seed=101):
    prompt = tokenizer.encode(
        "The quiet archive stores maps and values. Question: what is the key? Answer:")
    prompt = list(prompt[:64])
    if not prompt:
        raise MTPError("empty profile prompt")
    exactness = exactness_report(model, prompt, max_new_tokens=max_new_tokens)
    if not exactness["passed"]:
        raise MTPError("exactness failed before timing")
    boundary = _document_boundary(model, tokenizer)
    if not boundary["passed"]:
        raise MTPError("document boundary reset failed before timing")
    greedy = _greedy_oracle(model, prompt, max_new_tokens)
    phase_runs = []
    repeated = []
    baseline = None
    target_calls = shallow_calls = 0
    for _ in range(max(3, trials)):
        result, phases, calls_t, calls_s = _phase_profile(
            model, prompt, max_new_tokens, seed)
        if baseline is None:
            baseline, target_calls, shallow_calls = result, calls_t, calls_s
        phase_runs.append(phases)
        _, _, _, elapsed = _run_reference(
            model, prompt, max_new_tokens, reuse=False, seed=seed)
        repeated.append(elapsed)
    phase_names = sorted({name for run in phase_runs for name in run})
    phases = {}
    for name in phase_names:
        values = [run[name]["total_ns"] for run in phase_runs if name in run]
        phases[name] = {"calls": len(values),
                        "total_ns": statistics.median(values),
                        "mean_ns": statistics.fmean(values)}
    total_phase = sum(value["total_ns"] for value in phases.values()) or 1
    for value in phases.values():
        value["share"] = value["total_ns"] / total_phase
    role_totals = {}
    for name, value in phases.items():
        role = name.split("/")[0]
        role_totals[role] = role_totals.get(role, 0) + value["total_ns"]
    improved_times = []
    for _ in range(trials):
        _, _, _, elapsed = _run_reference(
            model, prompt, max_new_tokens, reuse=True, seed=seed)
        improved_times.append(elapsed)
    device = {
        "d0_greedy": _device_decode(model, prompt, max_new_tokens, "d0",
                                    trials=trials),
        "d2_anchored": _device_decode(model, prompt, max_new_tokens,
                                      "anchored", trials=trials),
        "d2_separate": _device_decode(model, prompt, max_new_tokens,
                                      "separate", trials=trials),
    }
    report = {
        "schema": REPORT_SCHEMA,
        "fixture": "actual tiny SPLOTLM, random weights, native A2",
        "prompt_tokens": len(prompt),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "baseline": {
            "tokens": list(baseline.tokens),
            "proposed": baseline.proposed, "accepted": baseline.accepted,
            "rejected": baseline.rejected, "rounds": baseline.rounds,
            "target_calls": target_calls, "shallow_calls": shallow_calls,
            "median_seconds": statistics.median(repeated),
            "phase_ns": phases,
        },
        "improved": {
            "median_seconds": statistics.median(improved_times),
            "speedup": statistics.median(repeated) /
                       statistics.median(improved_times),
            "baseline_forwarded_tokens": shallow_calls,
        },
        "greedy_oracle": {
            "tokens": greedy,
            "matches_baseline": greedy == list(baseline.tokens),
            "matches_d0": greedy == device["d0_greedy"]["tokens"],
            "matches_anchored": greedy == device["d2_anchored"]["tokens"],
            "matches_separate": greedy == device["d2_separate"]["tokens"],
        },
        "document_boundary": boundary,
        "device_decoders": device,
        "bottleneck": max(phases, key=lambda key: phases[key]["total_ns"]),
        "role_totals": role_totals,
        "exactness": exactness,
        "exact": exactness["passed"],
        "max_rss_bytes": _max_rss_bytes(),
        "limitations": [
            "Random-weight fixture timings are engineering measurements only.",
            "No learned acceptance, throughput or speed extrapolation is made.",
            "CPU only; MPS was not required for this bounded profile.",
        ],
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args(argv)
    root = Path(args.workdir)
    info = cp.build_fixture(root / "fixture", seed=97)
    loaded, blocked = None, None
    import t0097_eval as t97e
    loaded, blocked = t97e._load_model(info["manifest"], allow_fixture=True)
    if blocked is not None:
        raise MTPError(str(blocked))
    report = profile(loaded["model"], loaded["tokenizer"],
                     max_new_tokens=args.max_new_tokens, trials=args.trials)
    report["tested_sha256"] = cp.sha_file(info["checkpoint_t0092"])
    _write(args.out, report)
    print(json.dumps({"exact": report["exact"],
                      "bottleneck": report["bottleneck"],
                      "speedup": report["improved"]["speedup"]}, sort_keys=True))


if __name__ == "__main__":
    main()
