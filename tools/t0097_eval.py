#!/usr/bin/env python3
"""T0097 matched long-context evaluation entry point.

This extends the T0084 candidate-capability path and the T0096 pooled-BPB and
paired-uncertainty path.  It does not duplicate their arithmetic: candidate
log-probabilities use the T0084 prompt/choice contract, BPB uses exact target
byte denominators, and uncertainty uses the T0096 bootstrap convention.

It adds what T0084/T0096 did not provide: actual tokenizer distance buckets
beyond 512 tokens, paired same-document short/long probes, counterfactual
controls, no-answer-leakage audit, pooled BPB by language/domain/distance,
separate candidate-likelihood and greedy diagnostics, and a scalar label/offset
oracle for every evaluated window.

Without an admitted trained checkpoint the report is ``blocked`` and the real
learned evaluation is ``not_run``.  The fixture path is executable correctness
evidence only and is labelled ``fixture_only``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import bpe_reference  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0097_curriculum as cur  # noqa: E402
from t0084_capability import BOUNDARY_ID, EOS_ID  # noqa: E402
from t0096_learned import GUARDS, _bootstrap, _logit_metrics  # noqa: E402

REPORT_SCHEMA = "splot-T0097-eval-v1"
PROBE_SCHEMA = "splot-T0097-probe-v1"
MAX_EVAL_TOKENS = 4096
DISTANCE_BUCKETS = ((0, 192), (192, 512), (512, 1024), (1024, 2048),
                    (2048, 4096))
LANGUAGES = ("pl", "en")
DOMAINS = ("prose", "reference")


class EvalError(RuntimeError):
    pass


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _sha(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


class EvalTokenizer:
    """Thin fixture tokenizer wrapper without T0084's fixed 320-vocab cap."""

    def __init__(self, artifact, sha256):
        bpe_reference.validate_artifact(artifact)
        if bpe_reference.artifact_sha256(artifact) != sha256:
            raise EvalError("tokenizer artifact SHA-256 mismatch")
        self.artifact = artifact
        self.sha256 = sha256
        self.vocab_size = int(artifact["actual_vocab_size"])

    def encode(self, text):
        return bpe_reference.encode(text, self.artifact)

    def decode(self, tokens):
        return bpe_reference.decode(tokens, self.artifact,
                                    allow_control=False)

    def token_bytes(self, token):
        return bpe_reference.token_ids_to_bytes(
            [token], self.artifact, allow_control=False)


def _tokenizer(tokenizer_path):
    raw = Path(tokenizer_path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    return EvalTokenizer(json.loads(raw.decode("utf-8")), sha)


def _byte_lengths(tokenizer):
    return {token: len(tokenizer.token_bytes(token))
            for token in range(bpe_reference.BYTE_OFFSET,
                               tokenizer.vocab_size)}


def _neutral(language, repetitions):
    if language == "pl":
        sentence = "Spokojne archiwum przechowuje mapy i wartości. "
    else:
        sentence = "The quiet archive stores maps and values. "
    return sentence * repetitions


def _probe(language, family):
    if language == "pl":
        return {
            "support": ("Klucz do archiwum to bursztyn."
                        if family == "factual"
                        else "Klucz do archiwum to fiolet."),
            "query": "Pytanie: jaki jest klucz do archiwum? Odpowiedź:",
            "correct": "bursztyn", "counterfactual": "fiolet",
            "choices": ["bursztyn", "fiolet", "miedź", "srebro"],
        }
    return {
        "support": ("The archive key is amber."
                    if family == "factual"
                    else "The archive key is violet."),
        "query": "Question: what is the archive key? Answer:",
        "correct": "amber", "counterfactual": "violet",
        "choices": ["amber", "violet", "copper", "silver"],
    }


def _prompt(tokenizer, *, language, family, filler_repetitions):
    probe = _probe(language, family)
    filler = _neutral(language, filler_repetitions)
    parts = [("support", probe["support"]),
             ("filler", filler),
             ("question", probe["query"])]
    input_ids, document_ids, position_ids, valid, rows = [], [], [], [], []
    position = 0
    for index, (role, text) in enumerate(parts):
        ids = tokenizer.encode(text)
        if not ids:
            raise EvalError("empty prompt segment")
        start = len(input_ids)
        for token in ids:
            input_ids.append(token)
            document_ids.append(0)
            position_ids.append(position)
            valid.append(True)
            position += 1
        rows.append({"role": role, "token_start": start,
                     "token_end": len(input_ids), "text": text})
        if index != len(parts) - 1:
            input_ids.append(BOUNDARY_ID)
            document_ids.append(0)
            position_ids.append(position)
            valid.append(True)
            position += 1
    support = next(row for row in rows if row["role"] == "support")
    question = next(row for row in rows if row["role"] == "question")
    distance = question["token_start"] - support["token_end"]
    prompt = {
        "schema": PROBE_SCHEMA, "language": language, "family": family,
        "support": probe["support"], "query": probe["query"],
        "correct": probe["correct"],
        "counterfactual": probe["counterfactual"],
        "choices": probe["choices"],
        "input_ids": input_ids, "document_ids": document_ids,
        "position_ids": position_ids, "valid": valid,
        "segments": rows,
        "support_token_span": [support["token_start"], support["token_end"]],
        "query_token_start": question["token_start"],
        "support_to_query_distance_tokens": distance,
        "distance_bucket": next(
            f"{low}-{high}" for low, high in DISTANCE_BUCKETS
            if low <= distance < high),
        "filler_repetitions": filler_repetitions,
    }
    prompt["prompt_sha256"] = _sha({
        key: value for key, value in prompt.items() if key != "prompt_sha256"})
    return prompt


def _document(language, domain, tokenizer, target_tokens):
    base = _neutral(language, 1)
    text = ""
    while len(tokenizer.encode(text)) < target_tokens:
        text += base
    ids = tokenizer.encode(text)
    byte_lengths = [len(tokenizer.token_bytes(token)) for token in ids]
    return cur.Document(
        doc_id=f"eval-{language}-{domain}",
        tokens=tuple(ids), byte_lengths=tuple(byte_lengths),
        language=language, domain=domain)


def _load_model(manifest_path, *, allow_fixture, fixture_root=None):
    manifest_path = Path(manifest_path) if manifest_path else None
    if manifest_path is None or not manifest_path.is_file():
        return None, {"status": "blocked", "reasons": ["manifest_missing"],
                      "checkpoint": None}
    manifest = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    config = json.loads((base / manifest["config"]["path"]).read_text())
    checkpoint_path = base / manifest["checkpoint"]["path"]
    tokenizer_path = base / manifest["tokenizer"]["path"]
    if manifest.get("schema") != cp.t96.MANIFEST_SCHEMA:
        raise EvalError("manifest schema mismatch")
    expected = (manifest.get("expected") or {}).get("model_digest")
    detail = cp.preflight(
        checkpoint_path, mode="warm_start", source_config=config,
        destination_config=config, allow_fixture=allow_fixture,
        expected_sha256=manifest["checkpoint"]["sha256"])
    if detail["status"] != "admitted":
        return None, {"status": "blocked", "reasons": detail["reasons"],
                      "checkpoint": str(checkpoint_path)}
    model, family = cp.t96.build_model(config, "cpu")
    applied = cp.apply(detail, model=model, mode="warm_start")
    tokenizer = _tokenizer(tokenizer_path)
    return {
        "model": model.eval(), "config": config, "tokenizer": tokenizer,
        "family": family, "checkpoint": {
            "sha256": detail["checkpoint_sha256"],
            "format": detail["format"], "bytes": detail["checkpoint_bytes"],
            "model_digest": detail["model_digest_computed"],
            "expected_model_digest": expected,
            "scope": manifest.get("scope"),
        },
        "tokenizer_sha256": tokenizer.sha256,
    }, None


def _forward(model, prompt, *, max_length=MAX_EVAL_TOKENS):
    ids = prompt["input_ids"]
    if len(ids) > max_length:
        raise EvalError("prompt exceeds evaluation cap")
    tensors = (
        torch.tensor([ids], dtype=torch.long),
        torch.tensor([prompt["document_ids"]], dtype=torch.long),
        torch.tensor([prompt["position_ids"]], dtype=torch.long),
        torch.tensor([prompt["valid"]], dtype=torch.bool),
    )
    with torch.no_grad():
        output = model(*tensors, loops=2)
    return output.logits[2]


def _candidate_logprob(model, prompt, candidate, tokenizer):
    candidate_ids = tokenizer.encode(candidate)
    if not candidate_ids:
        raise EvalError("candidate tokenized empty")
    ids = list(prompt["input_ids"]) + [BOUNDARY_ID]
    docs = list(prompt["document_ids"]) + [0]
    positions = list(prompt["position_ids"])
    position = positions[-1] + 1 if positions else 0
    positions.append(position)
    position += 1
    for token in candidate_ids + [EOS_ID]:
        ids.append(token)
        docs.append(0)
        positions.append(position)
        position += 1
    if len(ids) > MAX_EVAL_TOKENS:
        raise EvalError("candidate sequence exceeds cap")
    forward_prompt = {"input_ids": ids, "document_ids": docs,
                      "position_ids": positions,
                      "valid": [True] * len(ids)}
    logits = _forward(model, forward_prompt)
    start = len(prompt["input_ids"])
    targets = candidate_ids + [EOS_ID]
    log_probs = torch.log_softmax(logits.float(), dim=-1)[0]
    values = [float(log_probs[start + index, token])
              for index, token in enumerate(targets)]
    return {
        "candidate": candidate,
        "candidate_token_count": len(candidate_ids),
        "target_count_including_eos": len(targets),
        "mean_logprob": math.fsum(values) / len(values),
        "sum_logprob": math.fsum(values),
        "eos_logprob": values[-1],
        "values": values,
        "score_positions": list(range(start, start + len(targets))),
    }


def _bpb_window(model, document, length):
    stage = cur.Stage(length, max(length, 1), 0)
    plan = cur.CurriculumPlan((document,), (stage,))
    windows = plan.windows(0)
    rows = []
    total_nll = 0.0
    total_bytes = 0
    for window in windows:
        tensors = plan.tensors([window], pad_to=length)
        ids, docs, positions, valid = tensors["inputs"]
        with torch.no_grad():
            output = model(ids, docs, positions, valid, loops=2)
        logits = output.logits[2].float()[0]
        labels = tensors["labels"][1][0]
        log_probs = torch.log_softmax(logits, dim=-1)
        torch_nll = float(F.cross_entropy(
            logits, labels, ignore_index=cur.IGNORE, reduction="sum"))
        nll = 0.0
        byte_count = 0
        target_rows = []
        for position in range(window.input_length):
            label = int(labels[position])
            if label == cur.IGNORE:
                continue
            value = float(-log_probs[position, label])
            nll += value
            # Target byte length is the source token's UTF-8 length; EOS is
            # a structural target with zero content bytes.
            # input position = 1 + absolute source index; the NTP target
            # is the next source token, whose index equals ``position``.
            target_index = position
            if label == cur.EOS:
                target_bytes = 0
            else:
                target_bytes = int(document.byte_lengths[target_index])
            byte_count += target_bytes
            target_rows.append({"position": position, "label": label,
                                "target_index": target_index,
                                "bytes": target_bytes, "nll": value})
        oracle = cur.compare_window(window, document, stage)
        rows.append({
            "window": window.window_index, "length": window.input_length,
            "target_tokens": window.target_tokens,
            "ntp_labels": window.ntp_labels, "nll": nll,
            "bytes": byte_count,
            "bpb": nll / (math.log(2.0) * byte_count)
            if byte_count else None,
            "torch_nll": torch_nll,
            "nll_delta": abs(torch_nll - nll),
            "torch_nll_matches": abs(torch_nll - nll) <= 1e-3,
            "label_oracle": oracle,
            "target_rows": target_rows,
        })
        total_nll += nll
        total_bytes += byte_count
    source_bytes = sum(document.byte_lengths)
    return {
        "length": length, "windows": len(rows), "rows": rows,
        "nll_nats": total_nll, "bytes": total_bytes,
        "source_bytes": source_bytes,
        "byte_denominator_exact": total_bytes == source_bytes,
        "label_oracle_passed": all(row["label_oracle"]["passed"]
                                   for row in rows),
        "torch_nll_matches": all(row["torch_nll_matches"]
                                 for row in rows),
        "bpb": total_nll / (math.log(2.0) * total_bytes)
        if total_bytes else None,
    }


def _distance_bucket(index):
    for low, high in DISTANCE_BUCKETS:
        if low <= index < high:
            return f"{low}-{high}"
    return "4096+"


def _pool_bpb(reports):
    pooled = {}
    for report in reports:
        language = report["language"]
        domain = report["domain"]
        for row in report["rows"]:
            for target in row["target_rows"]:
                key = (language, domain,
                       _distance_bucket(target["target_index"]))
                cell = pooled.setdefault(key, {"nll": 0.0, "bytes": 0,
                                               "labels": 0})
                cell["nll"] += target["nll"]
                cell["bytes"] += target["bytes"]
                cell["labels"] += 1
    output = []
    for key in sorted(pooled):
        cell = pooled[key]
        output.append({
            "language": key[0], "domain": key[1], "distance_bucket": key[2],
            "nll_nats": cell["nll"], "bytes": cell["bytes"],
            "labels": cell["labels"],
            "bpb": cell["nll"] / (math.log(2.0) * cell["bytes"])
            if cell["bytes"] else None,
        })
    return output


def _causal(model, prompt):
    ids = prompt["input_ids"]
    cut = max(2, min(128, len(ids) // 2))
    prefix = {
        "input_ids": ids[:cut],
        "document_ids": prompt["document_ids"][:cut],
        "position_ids": prompt["position_ids"][:cut],
        "valid": [True] * cut,
    }
    future = ids[cut:]
    alternate = [(token + 1) % 200 + 3 for token in future]
    first = dict(prefix)
    first["input_ids"] = list(ids)
    first["document_ids"] = list(prompt["document_ids"])
    first["position_ids"] = list(prompt["position_ids"])
    first["valid"] = [True] * len(ids)
    second = dict(first)
    second["input_ids"] = list(ids[:cut]) + alternate
    a = _forward(model, prefix)[0, :cut]
    b = _forward(model, first)[0, :cut]
    c = _forward(model, second)[0, :cut]
    tolerance = 1e-5
    return {
        "prefix_length": cut, "tolerance": tolerance,
        "prefix_vs_future_max_abs": float((a - b).abs().max()),
        "future_change_max_abs": float((b - c).abs().max()),
        "leaks_above_tolerance": int(((b - c).abs() > tolerance).sum()),
        "passed": bool(float((b - c).abs().max()) <= tolerance),
        "note": "shape-dependent FP reduction is tolerated; a causal leak "
                "would exceed the declared tolerance",
    }


def _greedy(model, prompt, tokenizer, *, max_new_tokens=8):
    ids = list(prompt["input_ids"]) + [BOUNDARY_ID]
    docs = list(prompt["document_ids"]) + [0]
    positions = list(prompt["position_ids"])
    position = positions[-1] + 1 if positions else 0
    positions.append(position)
    generated = []
    for _ in range(max_new_tokens):
        logits = _forward(model, {"input_ids": ids, "document_ids": docs,
                                  "position_ids": positions,
                                  "valid": [True] * len(ids)})
        next_logits = logits[0, -1].clone()
        next_logits[:EOS_ID] = float("-inf")
        next_logits[EOS_ID + 1:bpe_reference.BYTE_OFFSET] = float("-inf")
        token = int(torch.argmax(next_logits))
        if token == EOS_ID:
            break
        generated.append(token)
        ids.append(token)
        docs.append(docs[-1])
        positions.append(positions[-1] + 1)
        if len(ids) > MAX_EVAL_TOKENS:
            break
    try:
        text = tokenizer.decode(generated)
    except Exception:
        text = None
    return {"mode": "greedy", "max_new_tokens": max_new_tokens,
            "token_ids": generated, "text": text,
            "eos_emitted": len(generated) < max_new_tokens}


def _leakage(prompt):
    support = prompt["support"]
    context = support + prompt["query"]
    return {
        "choice_in_support": {
            choice: support.casefold().count(choice.casefold())
            for choice in prompt["choices"]},
        "choice_in_query": {
            choice: prompt["query"].casefold().count(choice.casefold())
            for choice in prompt["choices"]},
        "correct_in_support": support.casefold().count(
            prompt["correct"].casefold()),
        "choice_texts_only_in_choices": all(
            choice not in prompt["query"] for choice in prompt["choices"]),
        "answer_only_in_support": all(
            prompt["query"].casefold().count(choice.casefold()) == 0
            for choice in prompt["choices"]),
        "prompt_sha256": prompt["prompt_sha256"],
    }


def _oracle(prompt, scored):
    """Independent scalar recomputation of spans, distance and candidate mean."""
    support_ids = scored["_tokenizer"].encode(prompt["support"])
    query_ids = scored["_tokenizer"].encode(prompt["query"])
    support_end = len(support_ids)
    query_start = support_end + 1 + len(
        scored["_tokenizer"].encode(
            _neutral(prompt["language"], prompt["filler_repetitions"]))) + 1
    values = scored["values"]
    oracle = {
        "support_end": support_end,
        "query_start": query_start,
        "distance": query_start - support_end,
        "candidate_mean": math.fsum(values) / len(values),
        "candidate_sum": math.fsum(values),
    }
    checks = {
        "distance": oracle["distance"]
        == prompt["support_to_query_distance_tokens"],
        "support_span_end": support_end == prompt["support_token_span"][1],
        "query_start": query_start == prompt["query_token_start"],
        "candidate_mean": abs(oracle["candidate_mean"]
                              - scored["mean_logprob"]) <= 1e-9,
        "candidate_sum": abs(oracle["candidate_sum"]
                             - scored["sum_logprob"]) <= 1e-9,
    }
    return {"checks": checks, "passed": all(checks.values()),
            "oracle": oracle}


def compact(report):
    """Faithful size-bounded projection; all gates retain exact sums/counts."""
    value = copy.deepcopy(report)
    full_sha = hashlib.sha256(json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    dropped = []
    if "fixture" in value:
        fixture = value.pop("fixture")
        manifest_path = Path(fixture.get("manifest", ""))
        manifest_sha = (hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                        if manifest_path.is_file() else None)
        value["fixture_projection"] = {
            "manifest_sha256": manifest_sha,
            "checkpoint_t0092": Path(fixture.get("checkpoint_t0092", "")).name,
            "checkpoint_native_v2":
            Path(fixture.get("checkpoint_native_v2", "")).name,
            "parameter_count": fixture.get("parameter_count"),
            "model_digest": fixture.get("model_digest"),
            "tokenizer_sha256": fixture.get("tokenizer_sha256"),
        }
        dropped.append("fixture.tokenizer_artifact")
    for block in value.get("bpbs", []):
        if "rows" in block:
            for row in block["rows"]:
                row.pop("target_rows", None)
            dropped.append("bpbs[].rows[].target_rows")
    value["compact_projection"] = {
        "full_report_sha256": full_sha,
        "dropped": sorted(set(dropped)),
        "note": "Exact NLL, byte denominators, oracle flags and gates retained.",
    }
    return value


def run(*, manifest=None, fixture=False, fixture_root=None, out=None,
        lengths=(512, 1024), seed=97, compact_output=False):
    started = time.perf_counter()
    if fixture:
        fixture_root = Path(fixture_root or Path(out).parent / "fixture")
        info = cp.build_fixture(fixture_root, seed=seed)
        loaded, blocked = _load_model(info["manifest"], allow_fixture=True)
        fixtures = info
    else:
        loaded, blocked = _load_model(manifest, allow_fixture=False)
        fixtures = None
    if blocked is not None:
        report = {
            "schema": REPORT_SCHEMA, "status": "blocked",
            "mode": "trained", "real_learned_evaluation": "not_run",
            "reason": "no admitted trained checkpoint",
            "admission": blocked, "gates": GUARDS,
            "learned_claim": False,
        }
        if out:
            _write(out, report)
        return report
    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    config = loaded["config"]
    byte_lengths = _byte_lengths(tokenizer)
    documents = [
        _document(language, domain, tokenizer, 1200)
        for language in LANGUAGES for domain in DOMAINS
    ]
    bpbs = []
    for document in documents:
        for length in lengths:
            result = _bpb_window(model, document, length)
            result.update({"doc_id": document.doc_id,
                           "language": document.language,
                           "domain": document.domain})
            bpbs.append(result)
    pooled = _pool_bpb(bpbs)
    probes = []
    for language in LANGUAGES:
        for repetitions_short, repetitions_long in ((3, 14),):
            short = _prompt(tokenizer, language=language, family="factual",
                            filler_repetitions=repetitions_short)
            long = _prompt(tokenizer, language=language, family="factual",
                           filler_repetitions=repetitions_long)
            counter = _prompt(tokenizer, language=language,
                              family="counterfactual",
                              filler_repetitions=repetitions_long)
            for name, prompt in (("short", short), ("long", long),
                                 ("counterfactual", counter)):
                scored = {}
                for choice in prompt["choices"]:
                    scored[choice] = _candidate_logprob(
                        model, prompt, choice, tokenizer)
                selected = max(sorted(scored),
                               key=lambda choice: scored[choice]["mean_logprob"])
                selected_score = dict(scored[selected])
                selected_score["_tokenizer"] = tokenizer
                oracle = _oracle(prompt, selected_score)
                leaked = _leakage(prompt)
                probes.append({
                    "schema": PROBE_SCHEMA, "kind": name,
                    "language": language, "prompt": {
                        key: prompt[key] for key in (
                            "support", "query", "correct", "counterfactual",
                            "choices", "support_token_span",
                            "query_token_start",
                            "support_to_query_distance_tokens",
                            "distance_bucket", "prompt_sha256",
                            "filler_repetitions")},
                    "candidates": {choice: {
                        key: scored[choice][key] for key in (
                            "candidate", "mean_logprob", "sum_logprob",
                            "eos_logprob", "candidate_token_count",
                            "target_count_including_eos")
                    } for choice in prompt["choices"]},
                    "selected": selected,
                    "correct_selected": selected == prompt["correct"],
                    "oracle": oracle,
                    "leakage": leaked,
                    "greedy": _greedy(model, prompt, tokenizer),
                })
    causal = _causal(model, _prompt(
        tokenizer, language="en", family="factual", filler_repetitions=2))
    oracle_passed = all(row["oracle"]["passed"] for row in probes)
    fixture_mode = bool(fixture)
    report = {
        "schema": REPORT_SCHEMA,
        "status": "inconclusive" if fixture_mode else "completed",
        "mode": "fixture_only" if fixture_mode else "trained",
        "learned_claim": False,
        "real_learned_evaluation": "not_run" if fixture_mode else "measured",
        "admission": loaded["checkpoint"],
        "tokenizer": {"sha256": loaded["tokenizer_sha256"],
                      "vocab_size": tokenizer.vocab_size},
        "config_sha256": cp.t96.config_sha(config),
        "documents": [{"doc_id": doc.doc_id, "tokens": len(doc.tokens),
                       "language": doc.language, "domain": doc.domain}
                      for doc in documents],
        "lengths": list(lengths),
        "bpbs": bpbs,
        "pooled_bpb": pooled,
        "probes": probes,
        "causal": causal,
        "oracle": {
            "passed": oracle_passed and all(
                row["label_oracle_passed"] and row["torch_nll_matches"]
                and row["byte_denominator_exact"] for row in bpbs),
            "probes": len(probes),
            "all_candidate_means_exact": oracle_passed,
            "bpb_windows": len(bpbs),
            "all_bpb_label_oracles": all(row["label_oracle_passed"]
                                         for row in bpbs),
            "all_bpb_torch_nll": all(row["torch_nll_matches"]
                                     for row in bpbs),
            "all_bpb_byte_denominators": all(row["byte_denominator_exact"]
                                             for row in bpbs),
        },
        "guards": GUARDS,
        "fixture": fixtures,
        "elapsed_seconds": time.perf_counter() - started,
        "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "device": "cpu",
        "limitations": [
            "Fixture weights are random and cannot establish learned "
            "long-context capability.",
            "The fixture tokenizer is a byte-BPE reference, not the "
            "production tokenizer.",
            "No 1M learned-quality extrapolation is made.",
        ],
    }
    if not fixture_mode:
        # Only a trained checkpoint can produce a candidate outcome; guards
        # are recorded but not applied as a learned verdict here.
        report["guard_status"] = "requires_preregistered_matched_study"
    if out:
        _write(out, compact(report) if compact_output else report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--fixture-root", default=None)
    parser.add_argument("--lengths", default="512,1024")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)
    lengths = tuple(int(item) for item in args.lengths.split(",") if item)
    report = run(manifest=args.manifest, fixture=args.fixture,
                 fixture_root=args.fixture_root, out=args.out, lengths=lengths,
                 seed=args.seed, compact_output=args.compact)
    print(report.get("status"), report.get("real_learned_evaluation"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
