"""T0084 read-only SPLOT checkpoint/tokenizer adapter.

The adapter qualifies the executable capability path rather than claiming a
learned capability result:

* it loads the actual SPLOT model class and checkpoint-state format;
* it validates config/checkpoint/tokenizer/prompt/split identities;
* it builds explicit document/position masks and scores each declared answer
  candidate on the full context with a boundary token and EOS;
* multi-token candidates are scored by the arithmetic mean of their token
  log-probabilities including EOS, with a deterministic choice-ID tie break;
* an independent direct-logits oracle and a tiny actual-SPLOT CPU fixture are
  exercised by the tests.

If no compatible trained local checkpoint is available, the CLI reports the
adapter qualification and never pretends that random-weight plumbing is a
learned capability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

import bpe_reference as bpe
from t0084_capability import (BOUNDARY_ID, EOS_ID, MAX_CASES,
                              MAX_SEQUENCE_TOKENS, ReferenceTokenizer,
                              build_prompt, canonical_bytes, canonical_json,
                              load_cases, normalize_answer, sha256_bytes)

ADAPTER_SCHEMA = "splot-t0084-adapter-report-v2"
PREDICTION_SCHEMA = "splot-t0084-prediction-v2"
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class AdapterError(ValueError):
    pass


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise AdapterError(detail)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _identity_hash(value: Any) -> str:
    return _sha256_bytes(canonical_bytes(value))


def _tensor_digest(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_model(config: dict):
    from splot import DenseConfig, RecurrentConfig, SPLOTLM
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    model = SPLOTLM(recurrence,
                    expert_intermediate=config.get("expert_intermediate"))
    return model, dense, recurrence


def _validate_masks(input_ids: torch.Tensor, document_ids: torch.Tensor,
                    position_ids: torch.Tensor, valid: torch.Tensor) -> None:
    _require(input_ids.ndim == 2 and input_ids.numel() > 0,
             "input ids must be a nonempty [B,T] tensor")
    _require(input_ids.dtype == torch.long, "input ids must be int64")
    for name, tensor in (("document_ids", document_ids),
                         ("position_ids", position_ids)):
        _require(tensor.shape == input_ids.shape and tensor.dtype == torch.long,
                 f"{name} must match input ids")
    _require(valid.shape == input_ids.shape and valid.dtype == torch.bool,
             "valid mask must match input ids")
    for row in range(input_ids.shape[0]):
        previous_document = None
        expected_position = 0
        for index in range(input_ids.shape[1]):
            if not bool(valid[row, index]):
                _require(int(document_ids[row, index]) == -1
                         and int(position_ids[row, index]) == 0,
                         "padding requires document -1 and position 0")
                continue
            document = int(document_ids[row, index])
            position = int(position_ids[row, index])
            _require(document >= 0, "valid token requires a document ID")
            if document != previous_document:
                expected_position = 0
            _require(position == expected_position,
                     "positions must advance within a document and reset on "
                     "change")
            expected_position += 1
            previous_document = document


class CheckpointAdapter:
    """Read-only SPLOT adapter with explicit identity and candidate scoring."""

    def __init__(self, model, tokenizer: ReferenceTokenizer, *,
                 checkpoint_sha256: str, config_sha256: str,
                 source_commit: str, split: str, model_id: str,
                 loops: int, device: str = "cpu",
                 checkpoint_kind: str = "random_weight_fixture",
                 checkpoint_bytes: int | None = None):
        _require(bool(re.match(r"^[0-9a-f]{64}$", checkpoint_sha256)),
                 "invalid checkpoint hash")
        _require(bool(re.match(r"^[0-9a-f]{64}$", config_sha256)),
                 "invalid config hash")
        _require(bool(HEX40.fullmatch(source_commit)),
                 "source commit must be a 40-character lowercase SHA")
        _require(split in ("dev", "held"),
                 "only dev/held synthetic splits are permitted")
        _require(type(loops) is int and 1 <= loops <= 4,
                 "loops must be 1..4")
        _require(device == "cpu", "this qualification adapter uses CPU only")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.checkpoint_sha256 = checkpoint_sha256
        self.config_sha256 = config_sha256
        self.source_commit = source_commit
        self.split = split
        self.model_id = model_id
        self.loops = loops
        self.device = device
        self.checkpoint_kind = checkpoint_kind
        self.checkpoint_bytes = checkpoint_bytes
        self.parameter_count = sum(parameter.numel()
                                   for parameter in self.model.parameters())
        self.parameter_digest = _tensor_digest(self.model.state_dict())

    @classmethod
    def from_files(cls, *, checkpoint: str | Path, config: str | Path,
                   tokenizer: str | Path, source_commit: str,
                   split: str, model_id: str,
                   loops: int | None = None, device: str = "cpu",
                   expected_checkpoint_sha256: str | None = None,
                   expected_config_sha256: str | None = None,
                   expected_tokenizer_sha256: str | None = None
                   ) -> "CheckpointAdapter":
        checkpoint_path = Path(checkpoint)
        config_path = Path(config)
        tokenizer_path = Path(tokenizer)
        for path in (checkpoint_path, config_path, tokenizer_path):
            _require(path.is_file() and not path.is_symlink(),
                     f"regular non-symlink input required: {path}")
        checkpoint_bytes = checkpoint_path.stat().st_size
        _require(checkpoint_bytes > 0, "checkpoint is empty")
        checkpoint_sha = _sha256_bytes(checkpoint_path.read_bytes())
        config_raw = config_path.read_bytes()
        config_sha = _sha256_bytes(config_raw)
        if expected_checkpoint_sha256 is not None:
            _require(checkpoint_sha == expected_checkpoint_sha256,
                     "checkpoint SHA-256 mismatch")
        if expected_config_sha256 is not None:
            _require(config_sha == expected_config_sha256,
                     "config SHA-256 mismatch")
        try:
            tokenizer_obj = ReferenceTokenizer.from_path(
                tokenizer_path, expected_tokenizer_sha256)
        except (bpe.BpeError, ValueError) as exc:
            raise AdapterError(f"tokenizer qualification failed: {exc}") from exc
        config = json.loads(config_raw.decode("utf-8"))
        payload = torch.load(checkpoint_path, map_location="cpu",
                             weights_only=True)
        _require(isinstance(payload, dict) and "model" in payload,
                 "checkpoint must contain a model state dict")
        state = payload["model"]
        _require(isinstance(state, dict) and state,
                 "checkpoint model state is empty")
        identity = payload.get("identity") or {}
        if identity:
            _require(isinstance(identity, dict), "checkpoint identity invalid")
            if "config_sha256" in identity:
                _require(identity["config_sha256"] == config_sha,
                         "checkpoint config identity mismatch")
            if "commit" in identity:
                _require(identity["commit"] == source_commit,
                         "checkpoint source commit mismatch")
            binding = identity.get("tokenizer_binding")
            if isinstance(binding, dict) and "artifact_sha256" in binding:
                _require(binding["artifact_sha256"] == tokenizer_obj.sha256,
                         "checkpoint tokenizer binding mismatch")
        model, dense, recurrence = _build_model(config)
        _require(dense.vocab_size == tokenizer_obj.vocab_size,
                 "model/tokenizer vocabulary mismatch")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise AdapterError(
                f"checkpoint state does not match the SPLOT config: {exc}"
            ) from exc
        _validate_masks(
            torch.zeros((1, 1), dtype=torch.long),
            torch.zeros((1, 1), dtype=torch.long),
            torch.zeros((1, 1), dtype=torch.long),
            torch.ones((1, 1), dtype=torch.bool))
        loops = (recurrence.default_loops if loops is None else loops)
        _require(1 <= loops <= recurrence.max_loops,
                 "loops exceed the checkpoint recurrence maximum")
        kind = ("trained" if identity.get("commit") or
                identity.get("training_steps_completed") else
                "random_weight_fixture")
        return cls(model, tokenizer_obj, checkpoint_sha256=checkpoint_sha,
                   config_sha256=config_sha, source_commit=source_commit,
                   split=split, model_id=model_id, loops=loops,
                   device=device, checkpoint_kind=kind,
                   checkpoint_bytes=checkpoint_bytes)

    def _candidate_sequence(self, prompt: dict, candidate_text: str) -> dict:
        prompt_ids = prompt["input_ids"]
        prompt_documents = prompt["document_ids"]
        prompt_positions = prompt["position_ids"]
        _require(len(prompt_ids) == len(prompt_documents)
                 == len(prompt_positions),
                 "prompt mask length mismatch")
        _require(len(prompt_ids) <= MAX_SEQUENCE_TOKENS,
                 "prompt exceeds sequence cap")
        candidate_ids = self.tokenizer.encode(candidate_text)
        _require(candidate_ids, "candidate tokenized to empty")
        question_rows = [row for row in prompt["segments"]
                         if row["role"] == "question"]
        _require(len(question_rows) == 1,
                 "prompt must contain exactly one question segment")
        candidate_document = int(question_rows[0]["document_index"])
        last_document = int(prompt_documents[-1])
        last_position = int(prompt_positions[-1])
        input_ids = list(prompt_ids) + [BOUNDARY_ID]
        document_ids = list(prompt_documents) + [candidate_document]
        if candidate_document != last_document:
            position = 0
        else:
            position = last_position + 1
        position_ids = list(prompt_positions) + [position]
        for token in candidate_ids:
            input_ids.append(token)
            document_ids.append(candidate_document)
            position_ids.append(position + 1)
            position += 1
        targets = list(candidate_ids) + [EOS_ID]
        target_positions = list(range(len(prompt_ids),
                                      len(prompt_ids) + len(targets)))
        _require(target_positions[-1] < len(input_ids),
                 "candidate target position exceeds input")
        _require(len(input_ids) <= MAX_SEQUENCE_TOKENS,
                 "candidate sequence exceeds the maximum token count")
        return {
            "input_ids": input_ids,
            "document_ids": document_ids,
            "position_ids": position_ids,
            "targets": targets,
            "target_positions": target_positions,
            "candidate_ids": candidate_ids,
            "boundary_position": len(prompt_ids),
            "prompt_sha256": prompt["prompt_sha256"],
            "candidate_sha256": _identity_hash({
                "candidate_text": candidate_text,
                "candidate_ids": candidate_ids,
                "eos_token_id": EOS_ID,
            }),
        }

    def _forward_logits(self, input_ids: Sequence[int],
                        document_ids: Sequence[int],
                        position_ids: Sequence[int]) -> torch.Tensor:
        _require(len(input_ids) == len(document_ids) == len(position_ids),
                 "model input mask length mismatch")
        _require(len(input_ids) <= MAX_SEQUENCE_TOKENS,
                 "model input exceeds sequence cap")
        inputs = (
            torch.tensor([input_ids], dtype=torch.long, device=self.device),
            torch.tensor([document_ids], dtype=torch.long, device=self.device),
            torch.tensor([position_ids], dtype=torch.long, device=self.device),
            torch.ones((1, len(input_ids)), dtype=torch.bool,
                       device=self.device),
        )
        _validate_masks(*inputs)
        with torch.no_grad():
            output = self.model(*inputs, loops=self.loops)
            logits = output.logits[self.loops]
        _require(logits.shape == (1, len(input_ids),
                                  self.tokenizer.vocab_size),
                 "unexpected SPLOT logits shape")
        _require(bool(torch.isfinite(logits).all()),
                 "SPLOT produced non-finite logits")
        return logits

    def score_token_candidate(self, prompt: dict, candidate_text: str) -> dict:
        sequence = self._candidate_sequence(prompt, candidate_text)
        logits = self._forward_logits(sequence["input_ids"],
                                      sequence["document_ids"],
                                      sequence["position_ids"])
        log_probs = torch.log_softmax(logits.float(), dim=-1)[0]
        positions = torch.tensor(sequence["target_positions"],
                                 dtype=torch.long)
        targets = torch.tensor(sequence["targets"], dtype=torch.long)
        token_log_probs = log_probs.index_select(0, positions).gather(
            1, targets[:, None]).flatten()
        _require(bool(torch.isfinite(token_log_probs).all()),
                 "candidate log-probabilities are non-finite")
        values = [float(value) for value in token_log_probs.tolist()]
        content_values = values[:-1]
        eos_value = values[-1]
        return {
            "candidate_sha256": sequence["candidate_sha256"],
            "candidate_token_count": len(sequence["candidate_ids"]),
            "target_count_including_eos": len(sequence["targets"]),
            "candidate_ids": sequence["candidate_ids"],
            "target_ids": sequence["targets"],
            "boundary_position": sequence["boundary_position"],
            "prompt_sha256": prompt["prompt_sha256"],
            "content_sum_logprob": math.fsum(content_values),
            "eos_logprob": eos_value,
            "sum_logprob": math.fsum(values),
            "mean_logprob": math.fsum(values) / len(values),
            "normalization": "mean over candidate tokens plus EOS",
            "eos_included": True,
        }

    def score_case(self, case: dict) -> dict:
        _require(case["split"] == self.split,
                 "case split does not match adapter split")
        prompt = build_prompt(case, self.tokenizer, include_choices=True)
        scores = {}
        for choice in case["choices"]:
            scores[choice["choice_id"]] = self.score_token_candidate(
                prompt, choice["text"])
        _require({row["prompt_sha256"] for row in scores.values()}
                 == {prompt["prompt_sha256"]},
                 "choice prompts are not identical")
        best = min(sorted(scores),
                   key=lambda choice_id: (-scores[choice_id]["mean_logprob"],
                                          choice_id))
        free_prompt = build_prompt(case, self.tokenizer, include_choices=False)
        free = self.greedy_generate(free_prompt, max_new_tokens=8)
        return {
            "schema": PREDICTION_SCHEMA,
            "case_id": case["case_id"],
            "choice_id": best,
            "candidate_logprobs": {
                choice_id: scores[choice_id]["mean_logprob"]
                for choice_id in scores
            },
            "candidate_scores": scores,
            "prompt_sha256": prompt["prompt_sha256"],
            "free_prompt_sha256": free_prompt["prompt_sha256"],
            "free_generation": free,
            "token_distance": {
                "method": case["tokenization"]["method"],
                "tokens": case["tokenization"]
                ["support_to_query_distance_tokens"],
                "bucket": case["tokenization"]["distance_bucket"],
                "tokenizer_sha256": self.tokenizer.sha256,
                "character_proxy_used": False,
                "truncated": False,
            },
        }

    def greedy_generate(self, prompt: dict, max_new_tokens: int = 8) -> dict:
        _require(1 <= max_new_tokens <= 32, "invalid max_new_tokens")
        input_ids = list(prompt["input_ids"]) + [BOUNDARY_ID]
        document_ids = list(prompt["document_ids"]) + [
            int(prompt["segments"][-1]["document_index"])]
        position_ids = list(prompt["position_ids"]) + [
            int(prompt["position_ids"][-1]) + 1]
        generated = []
        for _ in range(max_new_tokens):
            logits = self._forward_logits(input_ids, document_ids, position_ids)
            next_logits = logits[0, -1].clone()
            # Diagnostic generation must not emit reserved/control IDs other
            # than EOS; the reference encoder never produces them from text.
            next_logits[:EOS_ID] = float("-inf")
            next_logits[EOS_ID + 1:bpe.BYTE_OFFSET] = float("-inf")
            token = int(torch.argmax(next_logits).item())
            if token == EOS_ID:
                break
            generated.append(token)
            input_ids.append(token)
            document_ids.append(document_ids[-1])
            position_ids.append(position_ids[-1] + 1)
            _require(len(input_ids) <= MAX_SEQUENCE_TOKENS,
                     "greedy generation exceeds sequence cap")
        try:
            text = self.tokenizer.decode(generated)
        except bpe.BpeError:
            text = None
        return {
            "mode": "greedy",
            "max_new_tokens": max_new_tokens,
            "token_ids": generated,
            "text": text,
            "eos_emitted": len(generated) < max_new_tokens,
            "prompt_sha256": prompt["prompt_sha256"],
        }

    def run_cases(self, cases: Sequence[dict], *, split: str) -> dict:
        _require(split in ("dev", "held"), "only dev/held split permitted")
        selected = [case for case in cases if case["split"] == split]
        _require(0 < len(selected) <= MAX_CASES, "case count out of range")
        _require(all(case["split"] != "test" for case in cases),
                 "test split is sealed")
        start = time.perf_counter()
        predictions = []
        for case in selected:
            _require(case["tokenization"]["tokenizer_sha256"]
                     == self.tokenizer.sha256,
                     "case tokenizer does not match the adapter tokenizer")
            predictions.append(self.score_case(case))
        elapsed = time.perf_counter() - start
        by_id = {case["case_id"]: case for case in selected}
        correct = sum(1 for prediction in predictions
                      if prediction["choice_id"]
                      == by_id[prediction["case_id"]]["answer_choice_id"])
        controls = self.prove_controls(selected)
        return {
            "schema": ADAPTER_SCHEMA,
            "mode": "executable_adapter_qualification",
            "model": {
                "model_id": self.model_id,
                "checkpoint_sha256": self.checkpoint_sha256,
                "checkpoint_bytes": self.checkpoint_bytes,
                "checkpoint_kind": self.checkpoint_kind,
                "config_sha256": self.config_sha256,
                "source_commit": self.source_commit,
                "tokenizer_sha256": self.tokenizer.sha256,
                "parameter_count": self.parameter_count,
                "parameter_digest": self.parameter_digest,
                "loops": self.loops,
                "device": self.device,
            },
            "split": split,
            "case_count": len(selected),
            "prediction_count": len(predictions),
            "coverage": len(predictions) / len(selected),
            "correct": correct,
            "accuracy": correct / len(predictions),
            "capability_claim": False,
            "learned_capability_claim": False,
            "note": ("Random-weight plumbing is not learned capability. A "
                     "trained checkpoint result is reported only if a "
                     "compatible checkpoint was actually loaded."),
            "predictions": predictions,
            "paired_controls": controls,
            "cost": {
                "elapsed_seconds": elapsed,
                "seconds_per_case": elapsed / len(selected),
                "max_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "max_rss_units": ("bytes" if platform.system() == "Darwin"
                                  else "kilobytes"),
                "device": self.device,
                "precision": "fp32",
            },
            "limitations": [
                "The adapter is read-only and does not train or modify a "
                "checkpoint.",
                "No natural-context or contamination claim is made.",
                "A random-weight fixture proves executable plumbing only, not "
                "learned capability.",
                "The fixture tokenizer is a reference byte-BPE, not a "
                "production tokenizer.",
            ],
        }

    def prove_controls(self, cases: Sequence[dict]) -> dict:
        by_pair: dict[str, list[dict]] = {}
        for case in cases:
            by_pair.setdefault(case["pair_id"], []).append(case)
        reset = None
        counterfactual = None
        for pair in by_pair.values():
            roles = {case["pair_role"]: case for case in pair}
            if "reset" in roles and "control" in roles:
                reset = (roles["reset"], roles["control"])
            if "factual" in roles and "counterfactual" in roles:
                counterfactual = (roles["factual"], roles["counterfactual"])
        report: dict[str, Any] = {
            "reset_control": None,
            "counterfactual": None,
            "causality": None,
            "distance_monotonicity": [],
        }
        if reset is not None:
            reset_case, control_case = reset
            reset_prompt = build_prompt(reset_case, self.tokenizer, True)
            control_prompt = build_prompt(control_case, self.tokenizer, True)
            reset_logits = self._forward_logits(
                reset_prompt["input_ids"], reset_prompt["document_ids"],
                reset_prompt["position_ids"])
            control_logits = self._forward_logits(
                control_prompt["input_ids"], control_prompt["document_ids"],
                control_prompt["position_ids"])
            same_ids = reset_prompt["input_ids"] == control_prompt["input_ids"]
            different_documents = (reset_prompt["document_ids"]
                                   != control_prompt["document_ids"])
            max_diff = float((reset_logits - control_logits).abs().max().item())
            report["reset_control"] = {
                "reset_case": reset_case["case_id"],
                "control_case": control_case["case_id"],
                "same_input_token_ids": same_ids,
                "different_document_ids": different_documents,
                "max_logit_difference": max_diff,
                "observed_document_ids": {
                    "reset": reset_prompt["document_ids"],
                    "control": control_prompt["document_ids"],
                },
                "note": ("Reset/control uses actual document IDs and position "
                         "resets; it is not a metadata-only label."),
            }
        if counterfactual is not None:
            factual, counter = counterfactual
            factual_prompt = build_prompt(factual, self.tokenizer, True)
            counter_prompt = build_prompt(counter, self.tokenizer, True)
            report["counterfactual"] = {
                "factual_case": factual["case_id"],
                "counterfactual_case": counter["case_id"],
                "prompt_hashes_differ":
                    factual_prompt["prompt_sha256"]
                    != counter_prompt["prompt_sha256"],
                "answers_differ": factual["answer_text"]
                != counter["answer_text"],
                "same_choice_set": ({choice["text"]
                                     for choice in factual["choices"]}
                                    == {choice["text"]
                                        for choice in counter["choices"]}),
            }
        if cases:
            case = cases[0]
            prompt = build_prompt(case, self.tokenizer, True)
            choice = case["choices"][0]
            sequence = self._candidate_sequence(prompt, choice["text"])
            full_logits = self._forward_logits(sequence["input_ids"],
                                               sequence["document_ids"],
                                               sequence["position_ids"])
            prefix_logits = self._forward_logits(prompt["input_ids"],
                                                 prompt["document_ids"],
                                                 prompt["position_ids"])
            prefix_diff = float((full_logits[0, :len(prompt["input_ids"])]
                                 - prefix_logits[0]).abs().max().item())
            altered_ids = list(sequence["input_ids"])
            altered_ids[-1] = (int(altered_ids[-1]) + 1) % 320
            if altered_ids[-1] < 8:
                altered_ids[-1] = 8
            altered_logits = self._forward_logits(
                altered_ids, sequence["document_ids"],
                sequence["position_ids"])
            future_diff = float(
                (full_logits[0, :len(prompt["input_ids"])]
                 - altered_logits[0, :len(prompt["input_ids"])]).abs().max()
                .item())
            report["causality"] = {
                "case_id": case["case_id"],
                "prefix_token_count": len(prompt["input_ids"]),
                "prompt_only_max_difference": prefix_diff,
                "future_token_modified": True,
                "max_prefix_logit_difference": future_diff,
                "causal_prefix_unchanged": future_diff <= 1e-5,
                "note": ("Changing a token after the boundary cannot change "
                         "logits for positions before the boundary. The "
                         "prompt-only difference is diagnostic of finite-"
                         "sequence arithmetic, not future leakage."),
            }
        for pair in by_pair.values():
            roles = {case["pair_role"]: case for case in pair}
            if "near" in roles and "far" in roles:
                near = roles["near"]["tokenization"]
                far = roles["far"]["tokenization"]
                report["distance_monotonicity"].append({
                    "pair_id": roles["near"]["pair_id"],
                    "near_tokens": near["support_to_query_distance_tokens"],
                    "far_tokens": far["support_to_query_distance_tokens"],
                    "monotonic": (near["support_to_query_distance_tokens"]
                                  < far["support_to_query_distance_tokens"]),
                    "near_bucket": near["distance_bucket"],
                    "far_bucket": far["distance_bucket"],
                })
            if "distractor" in roles and "matched_neutral_value" in roles:
                left = roles["distractor"]["tokenization"]
                right = roles["matched_neutral_value"]["tokenization"]
                report["distance_monotonicity"].append({
                    "pair_id": roles["distractor"]["pair_id"],
                    "near_tokens": left["support_to_query_distance_tokens"],
                    "far_tokens": right["support_to_query_distance_tokens"],
                    "monotonic": (left["support_to_query_distance_tokens"]
                                  == right["support_to_query_distance_tokens"]),
                    "near_bucket": left["distance_bucket"],
                    "far_bucket": right["distance_bucket"],
                    "matched": True,
                })
        return report


def independent_oracle(adapter: CheckpointAdapter, case: dict,
                       choice: dict) -> dict:
    """Direct logits/log-softmax oracle independent of adapter ranking."""
    prompt = build_prompt(case, adapter.tokenizer, include_choices=True)
    sequence = adapter._candidate_sequence(prompt, choice["text"])
    inputs = (
        torch.tensor([sequence["input_ids"]], dtype=torch.long),
        torch.tensor([sequence["document_ids"]], dtype=torch.long),
        torch.tensor([sequence["position_ids"]], dtype=torch.long),
        torch.ones((1, len(sequence["input_ids"])), dtype=torch.bool),
    )
    with torch.no_grad():
        output = adapter.model(*inputs, loops=adapter.loops)
        logits = output.logits[adapter.loops][0].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    values = []
    for position, target in zip(sequence["target_positions"],
                                 sequence["targets"]):
        values.append(float(log_probs[position, target].item()))
    return {
        "choice_id": choice["choice_id"],
        "sum_logprob": math.fsum(values),
        "mean_logprob": math.fsum(values) / len(values),
        "token_count": len(values),
        "values": values,
    }


def load_fixture_cases(cases_path: str | Path,
                       tokenizer: ReferenceTokenizer) -> list[dict]:
    return load_cases(cases_path, tokenizer)


def _write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     ensure_ascii=False, allow_nan=False)
                          + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score")
    score.add_argument("--checkpoint", required=True)
    score.add_argument("--config", required=True)
    score.add_argument("--tokenizer", required=True)
    score.add_argument("--cases", required=True)
    score.add_argument("--split", choices=("dev", "held"), required=True)
    score.add_argument("--source-commit", required=True)
    score.add_argument("--model-id", required=True)
    score.add_argument("--loops", type=int)
    score.add_argument("--out", required=True)
    score.add_argument("--expected-checkpoint-sha256")
    score.add_argument("--expected-config-sha256")
    score.add_argument("--expected-tokenizer-sha256")
    args = parser.parse_args(argv)
    if args.command != "score":
        return 2
    tokenizer = ReferenceTokenizer.from_path(
        args.tokenizer, args.expected_tokenizer_sha256)
    cases = load_cases(args.cases, tokenizer)
    adapter = CheckpointAdapter.from_files(
        checkpoint=args.checkpoint, config=args.config,
        tokenizer=args.tokenizer, source_commit=args.source_commit,
        split=args.split, model_id=args.model_id, loops=args.loops,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        expected_config_sha256=args.expected_config_sha256,
        expected_tokenizer_sha256=args.expected_tokenizer_sha256)
    report = adapter.run_cases(cases, split=args.split)
    _write_json(args.out, report)
    print(json.dumps({
        "model": report["model"],
        "split": report["split"],
        "coverage": report["coverage"],
        "accuracy": report["accuracy"],
        "capability_claim": report["capability_claim"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
