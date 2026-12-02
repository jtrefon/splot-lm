#!/usr/bin/env python3
"""T0083 deterministic capability-probe fixtures and scoring contract.

This is a design/fixture tool for future larger-data architecture comparisons.
It does not load a model, tokenizer, corpus or test split. All cases are small
synthetic, hand-checkable fixtures; natural held contexts are explicitly out of
scope. Token distance is deliberately left null and must be measured later with
the frozen tokenizer at execution time.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from t0083_evidence import (_json_loads, canonical_bytes, canonical_json,
                            sha256_bytes)

CASE_SCHEMA = "splot-t0083-capability-case-v1"
MANIFEST_SCHEMA = "splot-t0083-capability-manifest-v1"
REPORT_SCHEMA = "splot-t0083-capability-report-v1"
NORMALIZATION = "nfkc_casefold_strip_outer_punct_v1"
MAX_CASES = 128
MAX_CASE_BYTES = 4096
TASKS = ("retrieval", "multi_hop", "distractor", "counterfactual",
         "context_distance", "copy_vs_retrieval")
LANGUAGES = ("pl", "en")
SPLITS = ("dev", "held")
GENERATOR_SEEDS = {"dev": 8301, "held": 8302}


class CapabilityError(ValueError):
    pass


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise CapabilityError(detail)


def normalize_answer(text: str | None) -> str:
    """Explicit answer normalization used by the exact-match scorer."""
    if not isinstance(text, str):
        return ""
    value = unicodedata.normalize("NFKC", text).casefold().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"^[\W_]+|[\W_]+$", "", value, flags=re.UNICODE)
    return value


def _case_payload(case: dict) -> dict:
    return {key: value for key, value in case.items()
            if key not in ("case_id", "content_sha256")}


def _finalize_case(case: dict, task: str, language: str, split: str,
                   index: int) -> dict:
    payload = _case_payload(case)
    digest = sha256_bytes(canonical_bytes(payload))
    case["content_sha256"] = digest
    case["case_id"] = (f"t0083-{task}-{language}-{split}-"
                       f"{index:03d}-{digest[:8]}")
    _require(len(canonical_bytes(case)) <= MAX_CASE_BYTES,
             f"case exceeds {MAX_CASE_BYTES} bytes")
    return case


def _filler(language: str, count: int) -> str:
    if language == "pl":
        sentence = "Archiwum jest spokojne i nie zawiera odpowiedzi. "
    else:
        sentence = "The archive is quiet and contains no answer. "
    return sentence * count


def _choices(answer: str, foil: str, index: int) -> list[str]:
    return [answer, foil, f"D{index:04d}", f"E{index:04d}"]


def _make_case(task: str, language: str, split: str, index: int,
               seed: int) -> dict:
    n = seed * 100 + index + (0 if language == "en" else 500)
    key, value, foil, hop, extra = (
        f"K{n:05d}", f"V{n:05d}", f"F{n:05d}", f"H{n:05d}", f"Z{n:05d}")
    if language == "pl":
        base = (f"Rejestr wskazuje, że {key} mapuje na {value}. "
                f"Element rozpraszający wskazuje, że {key} mapuje na {foil}.")
        question = f"Na co mapuje {key}?"
        copy_context = f"Odpowiedź brzmi {value}."
        copy_question = "Skopiuj odpowiedź."
        multi_context = (f"{key} prowadzi do {hop}. "
                         f"{hop} prowadzi do {value}. "
                         f"Element rozpraszający prowadzi do {foil}.")
        multi_question = f"Do czego prowadzi {key} po dwóch krokach?"
        counter_context = (f"Jeżeli przełącznik jest WŁĄCZONY, {key} mapuje na "
                           f"{value}. Jeżeli jest WYŁĄCZONY, {key} mapuje na "
                           f"{foil}.")
        counter_question = f"Przełącznik WŁĄCZONY: na co mapuje {key}?"
        counter_cf_question = f"Przełącznik WYŁĄCZONY: na co mapuje {key}?"
        distance_question = f"Jaka wartość jest przypisana do {key}?"
    else:
        base = (f"The register says {key} maps to {value}. "
                f"A distractor says {key} maps to {foil}.")
        question = f"What does {key} map to?"
        copy_context = f"The answer is {value}."
        copy_question = "Copy the answer."
        multi_context = (f"{key} leads to {hop}. "
                         f"{hop} leads to {value}. "
                         f"A distractor leads to {foil}.")
        multi_question = f"What does {key} lead to after two hops?"
        counter_context = (f"If the switch is ON, {key} maps to {value}. "
                           f"If the switch is OFF, {key} maps to {foil}.")
        counter_question = f"Switch ON: what does {key} map to?"
        counter_cf_question = f"Switch OFF: what does {key} map to?"
        distance_question = f"Which value is assigned to {key}?"

    context = base
    answer = value
    question_text = question
    copy_mode = "retrieval"
    causal = False
    filler_count = 0
    if task == "multi_hop":
        context = multi_context
        question_text = multi_question
    elif task == "distractor":
        context = base + " " + _filler(language, 3)
    elif task == "counterfactual":
        context = counter_context
        question_text = counter_question
        causal = True
    elif task == "context_distance":
        filler_count = 1 if index % 2 == 0 else 8
        context = _filler(language, filler_count) + base
        question_text = distance_question
    elif task == "copy_vs_retrieval":
        copy_mode = "copy" if index % 2 == 0 else "retrieval"
        if copy_mode == "copy":
            context = copy_context
            question_text = copy_question
        else:
            context = base
            question_text = question

    if task == "counterfactual":
        counterfactual = {
            "perturbation": "switch_flip",
            "context": counter_context,
            "question": counter_cf_question,
            "answer": foil,
            "foil": value,
        }
    elif task == "copy_vs_retrieval":
        counterfactual = {
            "perturbation": "copy_value_swap",
            "context": (copy_context.replace(value, extra)
                        if copy_mode == "copy" else base.replace(value, extra)),
            "question": question_text,
            "answer": extra,
            "foil": value,
        }
    elif task == "multi_hop":
        counterfactual = {
            "perturbation": "second_hop_swap",
            "context": multi_context.replace(value, extra),
            "question": multi_question,
            "answer": extra,
            "foil": value,
        }
    else:
        counterfactual = {
            "perturbation": "value_swap",
            "context": context.replace(value, extra),
            "question": question_text,
            "answer": extra,
            "foil": value,
        }

    choices = _choices(answer, foil, n)
    chance = 1.0 / len(choices)
    bucket = "near" if filler_count <= 1 else "far"
    case = {
        "schema": CASE_SCHEMA,
        "task": task,
        "language": language,
        "split": split,
        "generator_seed": seed,
        "context": context,
        "question": question_text,
        "answer": answer,
        "foil": foil,
        "choices": choices,
        "chance_accuracy": chance,
        "floor_accuracy": 0.0,
        "ceiling_accuracy": 1.0,
        "counterfactual": counterfactual,
        "conditions": {
            "document_mode": ("isolated_reset" if index % 2 == 0
                              else "continuous_control"),
            "causal_perturbation": causal,
            "copy_vs_retrieval": copy_mode,
        },
        "distance": {
            "bucket": bucket,
            "filler_sentences": filler_count,
            "tokens": None,
            "method": "frozen_tokenizer_at_execution",
            "status": "pending_frozen_tokenizer",
        },
        "answer_oracle": {
            "normalization": NORMALIZATION,
            "answer": answer,
            "accepted": [answer, answer.lower(), f" {answer} "],
        },
        "natural_context": False,
    }
    return _finalize_case(case, task, language, split, index)


def generate_cases(dev_seed: int = GENERATOR_SEEDS["dev"],
                   held_seed: int = GENERATOR_SEEDS["held"]) -> list[dict]:
    """Generate the bounded deterministic PL/EN synthetic fixture set."""
    cases: list[dict] = []
    for split, seed in (("dev", dev_seed), ("held", held_seed)):
        for task in TASKS:
            for language in LANGUAGES:
                for index in range(2):
                    cases.append(_make_case(task, language, split, index, seed))
    _require(len(cases) <= MAX_CASES, "fixture exceeds 128 cases")
    ids = [case["case_id"] for case in cases]
    _require(len(ids) == len(set(ids)), "duplicate case IDs")
    hashes = [case["content_sha256"] for case in cases]
    _require(len(hashes) == len(set(hashes)), "duplicate case content")
    dev_hashes = {case["content_sha256"] for case in cases if case["split"] == "dev"}
    held_hashes = {case["content_sha256"] for case in cases if case["split"] == "held"}
    _require(not (dev_hashes & held_hashes), "dev/held content overlap")
    return cases


def build_manifest(cases: Sequence[dict],
                   dev_seed: int = GENERATOR_SEEDS["dev"],
                   held_seed: int = GENERATOR_SEEDS["held"]) -> dict:
    counts: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    for case in cases:
        cell = f"{case['task']}/{case['language']}"
        counts[case["split"]][cell] = counts[case["split"]].get(cell, 0) + 1
    return {
        "schema": MANIFEST_SCHEMA,
        "case_count": len(cases),
        "max_cases": MAX_CASES,
        "max_case_bytes": MAX_CASE_BYTES,
        "generator_seeds": {"dev": dev_seed, "held": held_seed},
        "tasks": list(TASKS),
        "languages": list(LANGUAGES),
        "splits": {split: {"count": sum(1 for case in cases if case["split"] == split),
                           "cells": counts[split]} for split in SPLITS},
        "split_disjoint": True,
        "token_distance": {
            "status": "pending_frozen_tokenizer",
            "method": "frozen_tokenizer_at_execution",
            "character_proxy_used": False,
        },
        "natural_contexts": {
            "included": False,
            "status": "separate_held_natural_contexts_not_generated",
        },
        "contamination_claim": False,
        "score": {
            "normalization": NORMALIZATION,
            "metric": "exact_normalized_match",
            "chance_adjusted": "(accuracy - chance) / (1 - chance)",
            "not_universal_iq": True,
        },
        "limitations": [
            "Synthetic design fixtures only; no natural held context, corpus or model run.",
            "Token distance is null until a frozen tokenizer is applied at execution time.",
            "Synthetic correctness is a diagnostic, not an intelligence or contamination claim.",
        ],
    }


def _validate_case(case: dict) -> None:
    required = ("schema", "case_id", "task", "language", "split",
                "generator_seed", "context", "question", "answer", "foil",
                "choices", "chance_accuracy", "counterfactual", "conditions",
                "distance", "answer_oracle", "content_sha256")
    missing = [key for key in required if key not in case]
    _require(not missing, f"case missing keys: {missing}")
    _require(case["schema"] == CASE_SCHEMA, "case schema mismatch")
    _require(case["task"] in TASKS, "unknown task")
    _require(case["language"] in LANGUAGES, "unknown language")
    _require(case["split"] in SPLITS, "unknown split")
    _require(type(case["generator_seed"]) is int, "generator seed must be int")
    _require(isinstance(case["context"], str) and case["context"].strip(),
             "context must be non-empty")
    _require(isinstance(case["question"], str) and case["question"].strip(),
             "question must be non-empty")
    _require(case["answer"] != case["foil"], "answer and foil must differ")
    choices = case["choices"]
    _require(isinstance(choices, list) and len(choices) >= 2,
             "choices must be a list")
    _require(len(set(choices)) == len(choices), "choices must be unique")
    _require(case["answer"] in choices and case["foil"] in choices,
             "choices must include answer and foil")
    _require(math.isclose(case["chance_accuracy"], 1.0 / len(choices),
                          rel_tol=0, abs_tol=1e-12),
             "chance accuracy mismatch")
    counterfactual = case["counterfactual"]
    _require(isinstance(counterfactual, dict), "counterfactual must be an object")
    for key in ("perturbation", "context", "question", "answer", "foil"):
        _require(key in counterfactual, f"counterfactual missing {key}")
    _require(counterfactual["answer"] != case["answer"],
             "counterfactual answer must differ")
    conditions = case["conditions"]
    _require(isinstance(conditions, dict), "conditions must be an object")
    _require(conditions.get("document_mode") in
             ("isolated_reset", "continuous_control"),
             "invalid document_mode")
    _require(type(conditions.get("causal_perturbation")) is bool,
             "causal_perturbation must be bool")
    _require(conditions.get("copy_vs_retrieval") in ("copy", "retrieval"),
             "copy_vs_retrieval must be copy/retrieval")
    distance = case["distance"]
    _require(isinstance(distance, dict), "distance must be an object")
    _require(distance.get("bucket") in ("near", "far"),
             "distance bucket must be near/far")
    _require(distance.get("tokens") is None,
             "token distance must be pending, not a character proxy")
    _require(distance.get("method") == "frozen_tokenizer_at_execution",
             "distance method must be frozen_tokenizer_at_execution")
    oracle = case["answer_oracle"]
    _require(isinstance(oracle, dict), "answer_oracle must be an object")
    _require(oracle.get("normalization") == NORMALIZATION,
             "answer normalization mismatch")
    accepted = oracle.get("accepted")
    _require(isinstance(accepted, list) and accepted, "answer oracle accepted list required")
    _require(any(normalize_answer(item) == normalize_answer(case["answer"])
                 for item in accepted), "answer oracle must accept the answer")
    payload = _case_payload(case)
    digest = sha256_bytes(canonical_bytes(payload))
    _require(digest == case["content_sha256"], "content hash mismatch")
    _require(case["case_id"].endswith(digest[:8]), "case id/hash mismatch")
    _require(len(canonical_bytes(case)) <= MAX_CASE_BYTES,
             "case exceeds byte cap")


def load_cases(path: str | Path) -> list[dict]:
    cases: list[dict] = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(raw.strip()), f"blank case line {line_number}")
        case = _json_loads(raw, f"{Path(path).name}:{line_number}")
        _require(isinstance(case, dict), "case must be an object")
        _validate_case(case)
        cases.append(case)
    _require(0 < len(cases) <= MAX_CASES, f"case count must be 1..{MAX_CASES}")
    _require(len({case["case_id"] for case in cases}) == len(cases),
             "duplicate case IDs")
    _require(len({case["content_sha256"] for case in cases}) == len(cases),
             "duplicate case content")
    return cases


def score_response(case: dict, response: str | None) -> int:
    oracle = case["answer_oracle"]
    normalized = normalize_answer(response)
    accepted = {normalize_answer(item) for item in oracle["accepted"]}
    return int(bool(normalized) and normalized in accepted)


def _cell(cases: Sequence[dict], responses: Mapping[str, str],
          key: str) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for case in cases:
        value = case["conditions"][key] if key in ("document_mode",
                                                   "causal_perturbation",
                                                   "copy_vs_retrieval") else case[key]
        groups.setdefault(value, []).append(case)
    rows = []
    for value in sorted(groups):
        bucket = groups[value]
        scored = [case for case in bucket if case["case_id"] in responses]
        correct = sum(score_response(case, responses[case["case_id"]])
                      for case in scored)
        chance = (sum(case["chance_accuracy"] for case in scored) / len(scored)
                  if scored else None)
        adjusted = ((correct / len(scored) - chance) / (1.0 - chance)
                    if scored and chance is not None and chance < 1 else None)
        rows.append({
            "value": value,
            "cases": len(bucket),
            "scored": len(scored),
            "coverage": len(scored) / len(bucket),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": chance,
            "chance_adjusted": adjusted,
        })
    return rows


def score_cases(cases: Sequence[dict], responses: Mapping[str, str]) -> dict:
    case_ids = {case["case_id"] for case in cases}
    unknown = sorted(set(responses) - case_ids)
    _require(not unknown, f"unknown response case IDs: {unknown[:5]}")
    missing = sorted(case_ids - set(responses))
    scored = [case for case in cases if case["case_id"] in responses]
    correct = sum(score_response(case, responses[case["case_id"]])
                  for case in scored)
    chance = (sum(case["chance_accuracy"] for case in scored) / len(scored)
              if scored else None)
    adjusted = ((correct / len(scored) - chance) / (1.0 - chance)
                if scored and chance is not None and chance < 1 else None)
    report = {
        "schema": REPORT_SCHEMA,
        "case_count": len(cases),
        "response_count": len(responses),
        "coverage": len(scored) / len(cases) if cases else 0.0,
        "missing_case_ids": missing,
        "overall": {
            "scored": len(scored),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": chance,
            "chance_adjusted": adjusted,
            "floor_accuracy": 0.0,
            "ceiling_accuracy": 1.0,
        },
        "cells": {
            "task": _cell(cases, responses, "task"),
            "language": _cell(cases, responses, "language"),
            "distance_bucket": _distance_cells(cases, responses),
            "distance_language": _distance_language_cells(cases, responses),
            "document_mode": _cell(cases, responses, "document_mode"),
            "causal_perturbation": _cell(cases, responses, "causal_perturbation"),
            "copy_vs_retrieval": _cell(cases, responses, "copy_vs_retrieval"),
        },
        "distance_status": "pending_frozen_tokenizer",
        "distance_note": ("Distance cells use the declared near/far design "
                          "bucket only. Token distance is null until the frozen "
                          "tokenizer is applied at execution; no character proxy."),
        "limitations": [
            "Synthetic exact-match diagnostic only; not a universal IQ or natural-language capability claim.",
            "Missing responses are reported as missing, never scored as zero.",
            "Chance-adjusted values are diagnostic and do not remove generator artifacts.",
            "No contamination claim follows from synthetic fixtures.",
        ],
    }
    return report


def _distance_cells(cases: Sequence[dict],
                    responses: Mapping[str, str]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for case in cases:
        groups.setdefault(case["distance"]["bucket"], []).append(case)
    rows = []
    for value in sorted(groups):
        bucket = groups[value]
        scored = [case for case in bucket if case["case_id"] in responses]
        correct = sum(score_response(case, responses[case["case_id"]])
                      for case in scored)
        chance = (sum(case["chance_accuracy"] for case in scored) / len(scored)
                  if scored else None)
        adjusted = ((correct / len(scored) - chance) / (1.0 - chance)
                    if scored and chance is not None and chance < 1 else None)
        rows.append({
            "value": value,
            "cases": len(bucket),
            "scored": len(scored),
            "coverage": len(scored) / len(bucket),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": chance,
            "chance_adjusted": adjusted,
            "token_distance_status": "pending_frozen_tokenizer",
        })
    return rows


def _distance_language_cells(cases: Sequence[dict],
                             responses: Mapping[str, str]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for case in cases:
        key = f"{case['distance']['bucket']}/{case['language']}"
        groups.setdefault(key, []).append(case)
    rows = []
    for value in sorted(groups):
        bucket = groups[value]
        scored = [case for case in bucket if case["case_id"] in responses]
        correct = sum(score_response(case, responses[case["case_id"]])
                      for case in scored)
        chance = (sum(case["chance_accuracy"] for case in scored) / len(scored)
                  if scored else None)
        adjusted = ((correct / len(scored) - chance) / (1.0 - chance)
                    if scored and chance is not None and chance < 1 else None)
        rows.append({
            "value": value,
            "cases": len(bucket),
            "scored": len(scored),
            "coverage": len(scored) / len(bucket),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": chance,
            "chance_adjusted": adjusted,
            "token_distance_status": "pending_frozen_tokenizer",
        })
    return rows


def report_markdown(report: dict) -> str:
    lines = ["# T0083 capability probe report", "",
             f"- **Schema:** `{report['schema']}`",
             f"- **Coverage:** {report['coverage']:.3f} "
             f"({report['overall']['scored']}/{report['case_count']})",
             f"- **Accuracy:** {report['overall']['accuracy']}",
             f"- **Chance-adjusted:** {report['overall']['chance_adjusted']}",
             f"- **Distance:** `{report['distance_status']}`", ""]
    for name in ("task", "language", "distance_bucket", "distance_language",
                 "document_mode", "causal_perturbation", "copy_vs_retrieval"):
        lines += [f"## {name}", "| Value | Scored/Cases | Accuracy | Chance | Adjusted |",
                  "|---|---:|---:|---:|---:|"]
        for row in report["cells"][name]:
            lines.append(f"| {row['value']} | {row['scored']}/{row['cases']} | "
                         f"{row['accuracy']} | {row['chance_accuracy']} | "
                         f"{row['chance_adjusted']} |")
        lines.append("")
    lines += ["## Limitations"] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def _load_responses(path: str | Path) -> dict[str, str]:
    responses: dict[str, str] = {}
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(raw.strip()), f"blank response line {line_number}")
        record = _json_loads(raw, f"{Path(path).name}:{line_number}")
        _require(isinstance(record, dict), "response must be an object")
        case_id = record.get("case_id")
        _require(isinstance(case_id, str) and case_id, "response case_id required")
        _require(case_id not in responses, f"duplicate response: {case_id}")
        _require(isinstance(record.get("response"), str), "response text required")
        responses[case_id] = record["response"]
    return responses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--out", required=True)
    generate.add_argument("--dev-seed", type=int, default=GENERATOR_SEEDS["dev"])
    generate.add_argument("--held-seed", type=int, default=GENERATOR_SEEDS["held"])
    score = sub.add_parser("score")
    score.add_argument("--cases", required=True)
    score.add_argument("--responses", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--markdown")
    args = parser.parse_args(argv)
    if args.command == "generate":
        cases = generate_cases(args.dev_seed, args.held_seed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "capability-cases.jsonl").write_text(
            "\n".join(canonical_json(case) for case in cases) + "\n",
            encoding="utf-8")
        manifest = build_manifest(cases, args.dev_seed, args.held_seed)
        (out / "capability-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True,
                       ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")
        print(f"generated {len(cases)} cases in {out}")
        return 0
    if args.command == "score":
        cases = load_cases(args.cases)
        responses = _load_responses(args.responses)
        report = score_cases(cases, responses)
        Path(args.out).write_text(canonical_json(report) + "\n", encoding="utf-8")
        if args.markdown:
            Path(args.markdown).write_text(report_markdown(report),
                                           encoding="utf-8")
        print(f"coverage={report['coverage']:.3f} "
              f"accuracy={report['overall']['accuracy']}")
        return 0 if not report["missing_case_ids"] else 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
