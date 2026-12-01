"""CPU-only MTP benchmark orchestration and synthetic oracle (T0063).

No torch, model, tokenizer or inference is loaded.  The real D0/D1/D2 interfaces
are the reviewed ``splot.speculative`` Target/Shallow runners and ``generate``
contract; this module prepares a pinned future benchmark and validates its
observations.  The oracle is a small deterministic table model for correctness,
cache rollback and accounting tests, not a quality or throughput result.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

HEX = set("0123456789abcdef")
SYSTEMS = ("D0", "D1", "D2")


class MTPPlanError(ValueError):
    pass


def _hash(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - HEX:
        raise MTPPlanError(f"{name} must be a 64-character hex digest")


@dataclass(frozen=True)
class BenchmarkPlan:
    task_id: str
    checkpoint_sha256: str
    tokenizer_sha256: str
    manifest_sha256: str
    panel_id: str
    panel_domains: int
    systems: tuple = SYSTEMS
    contexts: tuple = (128, 512)
    repetitions: int = 3
    warmup: int = 1
    committed_tokens: int = 32
    greedy: bool = True
    prompt_hashes: tuple = ()
    seed: int = 42
    max_wall_s: float = 1800.0
    no_test_split: bool = True

    def validate(self) -> None:
        if not self.task_id.startswith("T"):
            raise MTPPlanError("task id missing")
        for name in ("checkpoint_sha256", "tokenizer_sha256", "manifest_sha256"):
            _hash(getattr(self, name), name)
        if not self.panel_id or int(self.panel_domains) < 8:
            raise MTPPlanError("eligible held panel with >=8 domains required")
        if tuple(self.systems) != SYSTEMS:
            raise MTPPlanError("systems must be exactly D0, D1, D2")
        if not self.contexts or any(c not in (128, 512) for c in self.contexts):
            raise MTPPlanError("contexts must be 128 and/or 512")
        if int(self.repetitions) < 3 or int(self.warmup) < 1:
            raise MTPPlanError("at least 3 paired repetitions and one warmup required")
        if not (1 <= int(self.committed_tokens) <= 256):
            raise MTPPlanError("committed token budget invalid")
        if not self.prompt_hashes or any(len(h) != 64 for h in self.prompt_hashes):
            raise MTPPlanError("prompt hashes required; no prompt text")
        if not (0 < float(self.max_wall_s) <= 3600):
            raise MTPPlanError("wall budget invalid")
        if not self.no_test_split:
            raise MTPPlanError("test split access is forbidden")


def build_run_template(plan: BenchmarkPlan) -> list:
    """Shell-free template pinned to the reviewed checkpoint and held panel."""
    plan.validate()
    return ["python", "tools/run_mtp_benchmark.py",
            "--task", plan.task_id,
            "--checkpoint-sha256", plan.checkpoint_sha256,
            "--tokenizer-sha256", plan.tokenizer_sha256,
            "--manifest-sha256", plan.manifest_sha256,
            "--panel", plan.panel_id,
            "--systems", ",".join(plan.systems),
            "--contexts", ",".join(str(c) for c in plan.contexts),
            "--repetitions", str(plan.repetitions),
            "--warmup", str(plan.warmup),
            "--committed-tokens", str(plan.committed_tokens),
            "--seed", str(plan.seed),
            "--wall-s", str(plan.max_wall_s)]


def validate_observation(obs: dict) -> None:
    required = ("system", "context", "repetition", "proposed", "verified",
                "accepted", "rejected", "unexamined", "correction", "bonus",
                "committed", "prompt_bytes", "output_bytes", "prefill_s",
                "decode_s", "target_calls", "shallow_calls")
    missing = [k for k in required if k not in obs]
    if missing:
        raise MTPPlanError("missing observation fields: " + ",".join(missing))
    if obs["system"] not in SYSTEMS:
        raise MTPPlanError("unknown system")
    if obs["context"] not in (128, 512):
        raise MTPPlanError("context not approved")
    for key in ("proposed", "verified", "accepted", "rejected", "unexamined",
                "correction", "bonus", "committed", "prompt_bytes", "output_bytes",
                "target_calls", "shallow_calls"):
        if not isinstance(obs[key], int) or obs[key] < 0:
            raise MTPPlanError(f"{key} must be a nonnegative integer")
    if obs["system"] == "D0":
        if any(obs[k] for k in ("proposed", "verified", "rejected", "unexamined",
                                "correction", "bonus")):
            raise MTPPlanError("D0 must not report speculative work")
        if obs["accepted"] != obs["committed"]:
            raise MTPPlanError("D0 accepted/committed mismatch")
    else:
        if obs["accepted"] > obs["verified"] or obs["verified"] != obs["accepted"] + obs["rejected"]:
            raise MTPPlanError("accept/reject accounting invalid")
        if obs["proposed"] != obs["verified"] + obs["unexamined"]:
            raise MTPPlanError("proposed/verified/unexamined accounting invalid")
        if obs["committed"] != obs["accepted"] + obs["correction"] + obs["bonus"]:
            raise MTPPlanError("committed token accounting invalid")
    if obs["correction"] > obs["rejected"]:
        raise MTPPlanError("more corrections than rejections")
    for key in ("prefill_s", "decode_s"):
        value = obs[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise MTPPlanError(f"{key} must be finite and nonnegative")
    if obs["committed"] and obs["decode_s"] <= 0:
        raise MTPPlanError("positive committed tokens require positive decode time")
    if obs["committed"] == 0 and obs["decode_s"] != 0:
        raise MTPPlanError("zero output must have zero decode time")
    if obs["prompt_bytes"] <= 0:
        raise MTPPlanError("prompt bytes must be positive")
    if obs["output_bytes"] < 0:
        raise MTPPlanError("output bytes invalid")


def acceptance(obs: dict) -> float | None:
    if not obs["verified"]:
        return None
    return obs["accepted"] / obs["verified"]


def tokens_per_second(obs: dict) -> float | None:
    if not obs["committed"] or obs["decode_s"] <= 0:
        return None
    return obs["committed"] / obs["decode_s"]


def run_plan(plan: BenchmarkPlan, runner) -> dict:
    """Rotate systems across paired repetitions and validate every observation."""
    plan.validate()
    observations = []
    for context in plan.contexts:
        for repetition in range(plan.repetitions + plan.warmup):
            order = plan.systems[repetition % len(plan.systems):] + \
                plan.systems[:repetition % len(plan.systems)]
            for system in order:
                obs = runner(system, context, repetition)
                obs = dict(obs)
                obs.setdefault("context", context)
                obs.setdefault("repetition", repetition)
                validate_observation(obs)
                if repetition >= plan.warmup:
                    observations.append(obs)
    return {"schema": "splot.mtp.benchmark.v1", "plan": asdict(plan),
            "observations": observations,
            "summary": summarize(observations)}


def summarize(observations: list) -> dict:
    by_system = {}
    for obs in observations:
        item = by_system.setdefault(obs["system"], {"runs": 0, "committed": 0,
                                                    "decode_s": 0.0,
                                                    "accepted": 0, "verified": 0})
        item["runs"] += 1
        item["committed"] += obs["committed"]
        item["decode_s"] += obs["decode_s"]
        item["accepted"] += obs["accepted"]
        item["verified"] += obs["verified"]
    result = {}
    for system, item in by_system.items():
        result[system] = {
            "runs": item["runs"],
            "committed_tokens": item["committed"],
            "decode_s": item["decode_s"],
            "tokens_per_decode_second": (item["committed"] / item["decode_s"]
                                          if item["decode_s"] > 0 else None),
            "acceptance_per_verified": (item["accepted"] / item["verified"]
                                        if item["verified"] else None),
        }
    return result


# ---------------------------------------------------------------------------
# Synthetic deterministic oracle.  Vocabulary is intentionally tiny; the table
# is a fixed toy transition function, not a language model.


class TableModel:
    def __init__(self, name, table):
        self.name = name
        self.table = table
        self.prefix = []
        self.calls = 0

    def distribution(self, prefix):
        self.calls += 1
        return self.table.get(prefix[-1], (0.55, 0.25, 0.15, 0.05))

    def advance(self, prefix, tokens):
        for token in tokens:
            self.calls += 1
            prefix.append(int(token))
        return list(prefix)


class Cache:
    def __init__(self):
        self.tokens = []
        self.rollbacks = 0
        self.commits = 0

    def commit(self, tokens):
        self.tokens.extend(int(t) for t in tokens)
        self.commits += 1

    def rollback_to(self, length):
        if length < len(self.tokens):
            del self.tokens[length:]
            self.rollbacks += 1

    def length(self):
        return len(self.tokens)


def _greedy(dist):
    return max(range(len(dist)), key=lambda i: (dist[i], -i))


def synthetic_run(strategy, prompt, max_new_tokens, draft_length=2, clock=None,
                  context=128, repetition=0):
    """Exact greedy D0/D1/D2 oracle with cache rollback accounting."""
    if strategy not in SYSTEMS or max_new_tokens < 0:
        raise MTPPlanError("invalid synthetic strategy/budget")
    clock = clock or (lambda: 0.0)
    target = TableModel("target", {
        1: (0.10, 0.60, 0.20, 0.10),
        2: (0.20, 0.60, 0.10, 0.10),
        3: (0.05, 0.10, 0.15, 0.70),
    })
    shallow = TableModel("shallow", {
        1: (0.10, 0.60, 0.20, 0.10),
        2: (0.45, 0.35, 0.10, 0.10),  # disagreement: drafts token 0
        3: (0.05, 0.10, 0.15, 0.70),
    })
    tcache, scache = list(prompt), list(prompt)
    t0 = clock()
    prefill_s = max(clock() - t0, 0.001)
    proposed = verified = accepted = rejected = unexamined = 0
    correction = bonus = 0
    target_calls = 1
    shallow_calls = 0
    target_rollbacks = shallow_rollbacks = 0
    rounds = 0
    decode_start = clock()
    while len(tcache) - len(prompt) < max_new_tokens:
        rounds += 1
        remaining = max_new_tokens - (len(tcache) - len(prompt))
        committed_before = len(tcache)
        if strategy == "D0":
            target_calls += 1
            tcache.append(_greedy(target.distribution(tcache)))
            continue
        if strategy == "D1":
            scratch = list(scache)
            draft = []
            for _ in range(min(draft_length, remaining)):
                shallow_calls += 1
                token = _greedy(shallow.distribution(scratch))
                draft.append(token)
                scratch.append(token)
        else:
            shallow_calls += 1
            first = _greedy(shallow.distribution(scache))
            shallow_calls += 1
            second = _greedy(shallow.distribution(scache + [first]))
            draft = [first, second][:remaining]
        proposed += len(draft)
        for index, token in enumerate(draft):
            target_calls += 1
            verified += 1
            expected = _greedy(target.distribution(tcache))
            if token == expected:
                accepted += 1
                tcache.append(token)
                scache.append(token)
                continue
            rejected += 1
            unexamined += len(draft) - index - 1
            correction += 1
            tcache = tcache[:committed_before]
            target_rollbacks += 1
            scache = scache[:committed_before]
            shallow_rollbacks += 1
            replacement = _greedy(target.distribution(tcache))
            tcache.append(replacement)
            scache.append(replacement)
            break
        else:
            if len(tcache) - len(prompt) < max_new_tokens:
                target_calls += 1
                bonus += 1
                replacement = _greedy(target.distribution(tcache))
                tcache.append(replacement)
                scache.append(replacement)
        if len(tcache) <= committed_before:
            raise RuntimeError("no committed progress")
        if scache != tcache:
            raise RuntimeError("cache identity mismatch")
    output = tcache[len(prompt):]
    if strategy == "D0":
        accepted = len(output)
    obs = {"system": strategy, "context": context, "repetition": repetition,
           "proposed": proposed, "verified": verified,
           "accepted": accepted, "rejected": rejected,
           "unexamined": unexamined, "correction": correction, "bonus": bonus,
           "committed": len(output), "prompt_bytes": len(prompt) * 2,
           "output_bytes": len(output) * 2, "prefill_s": prefill_s,
           "decode_s": (max(clock() - decode_start, 0.001) if output else 0.0),
           "target_calls": target_calls, "shallow_calls": shallow_calls,
           "rounds": rounds, "target_cache_length": len(tcache),
           "shallow_cache_length": len(scache),
           "target_cache_rollbacks": target_rollbacks,
           "shallow_cache_rollbacks": shallow_rollbacks,
           "tokens": tuple(output)}
    validate_observation(obs)
    return obs

def dummy_benchmark_plan(**kw):
    values = dict(task_id="T0063", checkpoint_sha256="a" * 64,
                  tokenizer_sha256="b" * 64, manifest_sha256="c" * 64,
                  panel_id="heldout-9", panel_domains=9,
                  prompt_hashes=("d" * 64, "e" * 64), max_wall_s=60.0)
    values.update(kw)
    return BenchmarkPlan(**values)


if __name__ == "__main__":
    plan = dummy_benchmark_plan()
    print(json.dumps({"template": build_run_template(plan),
                      "oracle": {s: synthetic_run(s, [1, 2, 3], 8) for s in SYSTEMS}},
                     indent=2, sort_keys=True))
