"""T0065 CPU-only native-MTP benchmark input/observation CLI.

No torch import. The real backend is the reviewed ``src/splot/speculative.py``
D0/D1/D2 ``advance``/``generate`` interface; this module validates the pinned
stream/prompt plan and observations and can execute the T0063 table oracle as a
mock backend. Prompts and outputs are represented by SHA-256 only, never text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from t0063_mtp import (SYSTEMS, MTPPlanError, acceptance, summarize,
                       tokens_per_second, validate_observation)


class MTPInputError(ValueError):
    pass


def _hash(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - set("0123456789abcdef"):
        raise MTPInputError(f"{name} must be a 64-character hex digest")


def token_digest(tokens) -> str:
    payload = json.dumps([int(t) for t in tokens], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_input(data: dict) -> None:
    if data.get("schema") != "splot.mtp.benchmark-input.v1":
        raise MTPInputError("input schema mismatch")
    for key in ("task_id", "checkpoint_sha256", "tokenizer_sha256",
                "manifest_sha256", "stream_id", "backend", "checkpoint_state"):
        if not data.get(key):
            raise MTPInputError(f"missing {key}")
    _hash(data["checkpoint_sha256"], "checkpoint_sha256")
    _hash(data["tokenizer_sha256"], "tokenizer_sha256")
    _hash(data["manifest_sha256"], "manifest_sha256")
    if int(data.get("panel_domains", 0)) < 8:
        raise MTPInputError("eligible panel requires >=8 domains")
    if data["backend"] not in ("mock", "trained_checkpoint"):
        raise MTPInputError("backend must be mock or trained_checkpoint")
    if data["checkpoint_state"] not in ("untrained_A0", "trained_A2"):
        raise MTPInputError("checkpoint_state must be untrained_A0 or trained_A2")
    if data["checkpoint_state"] == "trained_A2" and data["backend"] != "trained_checkpoint":
        raise MTPInputError("trained_A2 requires trained_checkpoint backend")
    if tuple(data.get("systems", ())) != SYSTEMS:
        raise MTPInputError("systems must be D0, D1, D2")
    for context in data.get("contexts", ()):
        if context not in (128, 512):
            raise MTPInputError("context not approved")
    if not data.get("contexts") or int(data.get("repetitions", 0)) < 3:
        raise MTPInputError("contexts and >=3 repetitions required")
    prompts = data.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise MTPInputError("prompt hashes required")
    for prompt in prompts:
        if not isinstance(prompt, dict):
            raise MTPInputError("prompt entry invalid")
        if set(prompt) - {"prompt_sha256", "prompt_bytes", "context",
                          "expected_output_sha256"}:
            raise MTPInputError("prompt entry contains unpinned fields")
        _hash(prompt.get("prompt_sha256"), "prompt_sha256")
        _hash(prompt.get("expected_output_sha256"), "expected_output_sha256")
        if int(prompt.get("prompt_bytes", 0)) <= 0:
            raise MTPInputError("prompt_bytes must be positive")
        if int(prompt.get("context", 0)) not in data["contexts"]:
            raise MTPInputError("prompt context not in plan")
    if any(k in data for k in ("prompt", "text", "raw_text")):
        raise MTPInputError("raw prompt text is forbidden")


def make_plan(data: dict):
    from t0063_mtp import BenchmarkPlan
    return BenchmarkPlan(
        task_id=data["task_id"],
        checkpoint_sha256=data["checkpoint_sha256"],
        tokenizer_sha256=data["tokenizer_sha256"],
        manifest_sha256=data["manifest_sha256"],
        panel_id=data.get("panel_id", "heldout"),
        panel_domains=int(data["panel_domains"]),
        systems=tuple(data["systems"]),
        contexts=tuple(data["contexts"]),
        repetitions=int(data["repetitions"]),
        warmup=int(data.get("warmup", 1)),
        committed_tokens=int(data.get("committed_tokens", 32)),
        greedy=bool(data.get("greedy", True)),
        prompt_hashes=tuple(p["prompt_sha256"] for p in data["prompts"]),
        seed=int(data.get("seed", 42)),
        max_wall_s=float(data.get("max_wall_s", 600.0)),
        no_test_split=bool(data.get("no_test_split", True)))


def validate_pinned_observation(obs: dict, data: dict) -> None:
    validate_observation(obs)
    for key in ("prompt_sha256", "output_token_sha256", "backend",
                "checkpoint_state", "claim_scope"):
        if key not in obs:
            raise MTPInputError(f"observation missing {key}")
    _hash(obs["prompt_sha256"], "prompt_sha256")
    _hash(obs["output_token_sha256"], "output_token_sha256")
    prompts = {p["prompt_sha256"]: p for p in data["prompts"]}
    if obs["prompt_sha256"] not in prompts:
        raise MTPInputError("observation prompt hash not in pinned plan")
    expected = prompts[obs["prompt_sha256"]]
    if obs["output_token_sha256"] != expected["expected_output_sha256"]:
        raise MTPInputError("output token digest mismatch")
    if obs["prompt_bytes"] != expected["prompt_bytes"]:
        raise MTPInputError("prompt byte count mismatch")
    if obs["backend"] != data["backend"] or obs["checkpoint_state"] != data["checkpoint_state"]:
        raise MTPInputError("observation backend/checkpoint state mismatch")
    if data["checkpoint_state"] == "untrained_A0":
        if obs["claim_scope"] != "synthetic_untrained":
            raise MTPInputError("untrained A0 must not claim trained acceptance")
    elif obs["claim_scope"] != "trained_checkpoint":
        raise MTPInputError("trained A2 claim scope mismatch")
    for key in ("prefill_s", "decode_s"):
        if not isinstance(obs[key], (int, float)) or not math.isfinite(obs[key]) or obs[key] < 0:
            raise MTPInputError(f"{key} must be finite and nonnegative")


def mock_observations(data: dict) -> list:
    """Run the T0063 table oracle and bind each output to the pinned digest."""
    from t0063_mtp import synthetic_run
    out = []
    for prompt in data["prompts"]:
        for context in data["contexts"]:
            for repetition in range(int(data["repetitions"])):
                for system in data["systems"]:
                    obs = synthetic_run(system, [1, 2, 3], 12,
                                        context=context, repetition=repetition)
                    obs["prompt_sha256"] = prompt["prompt_sha256"]
                    obs["prompt_bytes"] = prompt["prompt_bytes"]
                    obs["output_token_sha256"] = token_digest(obs.pop("tokens"))
                    obs["backend"] = data["backend"]
                    obs["checkpoint_state"] = data["checkpoint_state"]
                    obs["claim_scope"] = ("synthetic_untrained"
                                          if data["checkpoint_state"] == "untrained_A0"
                                          else "trained_checkpoint")
                    validate_pinned_observation(obs, data)
                    out.append(obs)
    return out


def run(data: dict) -> dict:
    validate_input(data)
    make_plan(data).validate()
    observations = mock_observations(data)
    return {"schema": "splot.mtp.benchmark-observations.v1",
            "task_id": data["task_id"], "stream_id": data["stream_id"],
            "observations": observations,
            "summary": summarize(observations),
            "backend": data["backend"],
            "checkpoint_state": data["checkpoint_state"],
            "claim_scope": ("synthetic_untrained"
                            if data["checkpoint_state"] == "untrained_A0"
                            else "trained_checkpoint")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text())
    result = run(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "observations": len(result["observations"]),
                      "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
