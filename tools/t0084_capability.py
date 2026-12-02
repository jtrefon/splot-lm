"""T0084 genuine tokenized PL/EN capability fixtures and scoring.

The v2 probes are synthetic but mechanically constructed: every case has an
actual frozen byte-BPE tokenizer, measured support-to-query and answer token
spans, explicit document IDs/masks, balanced choice order, and paired
near/far, distractor/control, reset/control, factual/counterfactual and
copy/retrieval conditions.  Character counts are never used as token distance.

The module is deliberately standard-library-only except for the optional
``torch`` import in the separate adapter.  The reference byte-BPE artifacts are
small, deterministic and generated from declared synthetic training documents;
they are not production tokenizers and no natural-context claim is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import bpe_reference as bpe

CASE_SCHEMA = "splot-t0084-capability-case-v2"
MANIFEST_SCHEMA = "splot-t0084-capability-manifest-v2"
RESPONSE_SCHEMA = "splot-t0084-capability-response-v2"
REPORT_SCHEMA = "splot-t0084-capability-report-v2"
TOKENIZER_SCHEMA = "splot-t0084-reference-tokenizer-v1"
NORMALIZATION = "nfkc_casefold_collapse_outer_punct_v2"
MAX_CASES = 128
MAX_CASE_BYTES = 16 * 1024
MAX_SEQUENCE_TOKENS = 512
MAX_CHOICES = 8
TOKENIZER_VOCAB = 320
TOKENIZER_MAX_MERGES = 56
TOKENIZER_TRAIN_SEED = 8401
BOUNDARY_ID = bpe.FIRST_RESERVED_ID
EOS_ID = bpe.EOS_ID
BOS_ID = bpe.BOS_ID
TASKS = ("retrieval", "multi_hop", "distractor", "counterfactual",
         "context_distance", "copy_vs_retrieval")
LANGUAGES = ("pl", "en")
SPLITS = ("dev", "held")
GENERATOR_SEEDS = {"dev": 8401, "held": 8402}
DISTANCE_NEAR_MAX = 192

TOKENIZER_DOCS = (
    bpe.Document("t0084-token-en-0", "train", "en", "prose",
                 "The quiet archive records maps, values, switches and notes. "),
    bpe.Document("t0084-token-en-1", "train", "en", "prose",
                 "A neutral note contains no mapping or answer. "),
    bpe.Document("t0084-token-en-2", "train", "en", "prose",
                 "Question answer choice register distractor evidence. "),
    bpe.Document("t0084-token-pl-0", "train", "pl", "prose",
                 "Spokojne archiwum przechowuje mapy, wartości i notatki. "),
    bpe.Document("t0084-token-pl-1", "train", "pl", "prose",
                 "Neutralna notatka nie zawiera odwzorowania ani odpowiedzi. "),
    bpe.Document("t0084-token-pl-2", "train", "pl", "prose",
                 "Pytanie odpowiedź wybór rejestr element rozpraszający. "),
    bpe.Document("t0084-token-en-3", "train", "en", "prose",
                 "If the switch is on the register maps a key to a value. "),
    bpe.Document("t0084-token-pl-3", "train", "pl", "prose",
                 "Jeżeli przełącznik jest włączony rejestr mapuje klucz. "),
)


class CapabilityError(ValueError):
    pass


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise CapabilityError(detail)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_reference_tokenizer() -> dict:
    """Build the declared, deterministic byte-BPE fixture tokenizer."""
    artifact = bpe.train_bpe(TOKENIZER_DOCS,
                             requested_vocab_size=TOKENIZER_VOCAB,
                             max_merges=TOKENIZER_MAX_MERGES)
    bpe.validate_artifact(artifact)
    return artifact


class ReferenceTokenizer:
    """Frozen tokenizer wrapper with exact token/character spans."""

    def __init__(self, artifact: Mapping[str, Any], expected_sha256: str):
        bpe.validate_artifact(artifact)
        digest = bpe.artifact_sha256(artifact)
        _require(digest == expected_sha256,
                 "tokenizer artifact SHA-256 mismatch")
        self.artifact = dict(artifact)
        self.sha256 = digest
        self.vocab_size = int(artifact["actual_vocab_size"])
        _require(self.vocab_size == TOKENIZER_VOCAB,
                 "fixture tokenizer vocabulary mismatch")

    @classmethod
    def from_path(cls, path: str | Path,
                  expected_sha256: str | None = None) -> "ReferenceTokenizer":
        raw = Path(path).read_bytes()
        _require(len(raw) <= bpe.MAX_ARTIFACT_BYTES,
                 "tokenizer artifact exceeds size cap")
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None:
            _require(digest == expected_sha256,
                     "tokenizer artifact SHA-256 mismatch")
        artifact = bpe.load_artifact(raw, digest)
        return cls(artifact, digest)

    def encode(self, text: str) -> list[int]:
        return bpe.encode(text, self.artifact)

    def token_bytes(self, token: int) -> bytes:
        return bpe.token_ids_to_bytes([token], self.artifact,
                                      allow_control=False)

    def decode(self, tokens: Sequence[int]) -> str:
        return bpe.decode(tokens, self.artifact, allow_control=False)

    def encode_with_offsets(self, text: str) -> dict:
        data = text.encode("utf-8")
        _require(len(data) <= bpe.MAX_DOCUMENT_BYTES,
                 "tokenizer input exceeds the reference byte cap")
        tokens = self.encode(text)
        byte_lengths = [len(self.token_bytes(token)) for token in tokens]
        _require(sum(byte_lengths) == len(data),
                 "tokenizer byte expansion mismatch")
        byte_offsets = [0]
        for length in byte_lengths:
            byte_offsets.append(byte_offsets[-1] + length)
        char_offsets = []
        for offset in byte_offsets:
            try:
                char_offsets.append(len(data[:offset].decode("utf-8")))
            except UnicodeDecodeError as exc:
                raise CapabilityError(
                    "tokenizer split a UTF-8 character") from exc
        spans = [{"token": index,
                  "byte_start": byte_offsets[index],
                  "byte_end": byte_offsets[index + 1],
                  "char_start": char_offsets[index],
                  "char_end": char_offsets[index + 1]}
                 for index in range(len(tokens))]
        return {"tokens": tokens, "spans": spans,
                "char_count": len(text), "byte_count": len(data)}


def normalize_answer(text: str | None) -> str:
    if not isinstance(text, str):
        return ""
    value = unicodedata.normalize("NFKC", text).casefold().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"^[\W_]+|[\W_]+$", "", value, flags=re.UNICODE)
    return value


def _is_prefix(left: str, right: str) -> bool:
    left, right = normalize_answer(left), normalize_answer(right)
    return bool(left) and left != right and right.startswith(left)


def _opaque(prefix: str, number: int) -> str:
    return f"{prefix}{number:05d}"


def _filler(language: str, count: int) -> str:
    if language == "pl":
        sentence = "Archiwum jest spokojne i nie zawiera odpowiedzi. "
    else:
        sentence = "The archive is quiet and contains no answer. "
    return sentence * count


def _choice_order(family_index: int, language: str, split: str) -> list[int]:
    """Balanced order independent of answer identity."""
    offset = {"en": 0, "pl": 1}[language]
    split_offset = {"dev": 0, "held": 2}[split]
    return [(family_index + offset + split_offset) % 4,
            (family_index + offset + split_offset + 1) % 4,
            (family_index + offset + split_offset + 2) % 4,
            (family_index + offset + split_offset + 3) % 4]


def _choices(answer: str, foil: str, opaque_a: str, opaque_b: str,
             family_index: int, language: str, split: str) -> list[dict]:
    values = [answer, foil, opaque_a, opaque_b]
    order = _choice_order(family_index, language, split)
    choices = [{"choice_id": f"c{position + 1}", "text": values[position]}
               for position in order]
    _require(len({choice["text"] for choice in choices}) == len(choices),
             "choice texts must be unique")
    for left in choices:
        for right in choices:
            _require(not _is_prefix(left["text"], right["text"]),
                     "choice text must not be a prefix of another choice")
    return choices


def _answer_choice(choices: Sequence[dict], answer: str) -> str:
    matches = [choice["choice_id"] for choice in choices
               if choice["text"] == answer]
    _require(len(matches) == 1, "answer must occur exactly once in choices")
    return matches[0]


def _doc(document_id: str, role: str, text: str) -> dict:
    return {"document_id": document_id, "role": role, "text": text}


def _family(task: str, language: str, split: str, seed: int,
            family_index: int) -> list[dict]:
    n = seed * 100 + family_index * 7 + (0 if language == "en" else 300)
    key = f"K{n:05d}"
    value = f"V{n:05d}"
    foil = f"F{n:05d}"
    hop = f"H{n:05d}"
    opaque_a = f"D{n:05d}"
    opaque_b = f"E{n:05d}"
    family_id = f"{split}-{language}-{task}-{family_index:02d}"
    pair_id = family_id

    if language == "pl":
        retrieval_support = f"Rejestr wskazuje, że {key} mapuje na {value}."
        retrieval_question = f"Na co mapuje {key}?"
        multi_support = (f"{key} prowadzi do {hop}. "
                         f"{hop} prowadzi do {value}.")
        multi_question = f"Do czego prowadzi {key} po dwóch krokach?"
        distractor = f"Element rozpraszający wskazuje, że {key} mapuje na {foil}."
        distance_question = f"Jaka wartość jest przypisana do {key}?"
        counter_on = f"Jeżeli przełącznik jest WŁĄCZONY, {key} mapuje na {value}."
        counter_off = f"Jeżeli przełącznik jest WYŁĄCZONY, {key} mapuje na {foil}."
        counter_question_on = f"Przełącznik WŁĄCZONY: na co mapuje {key}?"
        counter_question_off = f"Przełącznik WYŁĄCZONY: na co mapuje {key}?"
        copy_support = f"Odpowiedź brzmi {value}."
        copy_question = "Skopiuj odpowiedź."
    else:
        retrieval_support = f"The register says {key} maps to {value}."
        retrieval_question = f"What does {key} map to?"
        multi_support = (f"{key} leads to {hop}. "
                         f"{hop} leads to {value}.")
        multi_question = f"What does {key} lead to after two hops?"
        distractor = f"A distractor says {key} maps to {foil}."
        distance_question = f"Which value is assigned to {key}?"
        counter_on = f"If the switch is ON, {key} maps to {value}."
        counter_off = f"If the switch is OFF, {key} maps to {foil}."
        counter_question_on = f"Switch ON: what does {key} map to?"
        counter_question_off = f"Switch OFF: what does {key} map to?"
        copy_support = f"The answer is {value}."
        copy_question = "Copy the answer."

    choices = _choices(value, foil, opaque_a, opaque_b, family_index,
                       language, split)
    cases: list[dict] = []

    def add(role: str, document_mode: str, support: str, question: str,
            extra: str, extra_role: str, answer: str,
            distance_role: str, support_docs: int = 1) -> None:
        reset = document_mode == "reset"
        support_doc = _doc("doc-support" if reset else "doc-context",
                           "support", support)
        docs = [support_doc]
        if extra:
            docs.append(_doc("doc-extra" if reset else "doc-context",
                             extra_role, extra))
        query_doc = _doc("doc-query" if reset else "doc-context",
                         "question", question)
        choices_doc = _doc("doc-query" if reset else "doc-context",
                           "choices", "")
        cases.append({
            "family_id": family_id,
            "pair_id": pair_id,
            "pair_role": role,
            "task": task,
            "language": language,
            "split": split,
            "generator_family": f"t0084-{task}-{language}",
            "generator_seed": seed,
            "document_mode": document_mode,
            "documents": docs,
            "query_document": query_doc,
            "choices_document": choices_doc,
            "question": question,
            "choices": choices,
            "answer_text": answer,
            "answer_choice_id": _answer_choice(choices, answer),
            "answer_oracle": {
                "normalization": NORMALIZATION,
                "accepted": [answer, answer.lower(), f" {answer} "],
            },
            "distance_role": distance_role,
            "support_docs": support_docs,
            "answer_leakage_note": (
                "The answer appears in the deliberate context for this "
                "synthetic task." if task in ("retrieval", "copy_vs_retrieval",
                                               "multi_hop")
                else "The answer is not supplied by the prompt generator "
                     "outside deliberate context/choices."),
        })

    if task == "retrieval":
        add("reset", "reset", retrieval_support, retrieval_question, "",
            "unused", value, "near")
        add("control", "continuous", retrieval_support, retrieval_question,
            "", "unused", value, "near")
    elif task == "multi_hop":
        add("near", "continuous", multi_support, multi_question,
            _filler(language, 1), "filler", value, "near")
        add("far", "continuous", multi_support, multi_question,
            _filler(language, 10), "filler", value, "far")
    elif task == "distractor":
        neutral_value = f"Z{n:05d}"
        if language == "pl":
            neutral = (f"Element rozpraszający wskazuje, że {key} mapuje na "
                       f"{neutral_value}.")
        else:
            neutral = (f"A distractor says {key} maps to {neutral_value}.")
        add("distractor", "continuous", retrieval_support, distance_question,
            distractor + " " + _filler(language, 2), "distractor", value,
            "near")
        add("matched_neutral_value", "continuous", retrieval_support,
            distance_question, neutral + " " + _filler(language, 2),
            "neutral_value_distractor", value, "near")
    elif task == "counterfactual":
        add("factual", "continuous", counter_on, counter_question_on, "",
            "unused", value, "near")
        add("counterfactual", "continuous", counter_off, counter_question_off,
            "", "unused", foil, "near")
    elif task == "context_distance":
        add("near", "continuous", retrieval_support, distance_question,
            _filler(language, 1), "filler", value, "near")
        add("far", "continuous", retrieval_support, distance_question,
            _filler(language, 10), "filler", value, "far")
    elif task == "copy_vs_retrieval":
        add("copy", "continuous", copy_support, copy_question, "", "unused",
            value, "near")
        add("retrieval", "continuous", retrieval_support, retrieval_question,
            "", "unused", value, "near")
    else:
        raise CapabilityError(f"unknown task: {task}")
    return cases


def _prompt_parts(case: dict, include_choices: bool) -> list[dict]:
    parts = [dict(document) for document in case["documents"]]
    parts.append(dict(case["query_document"]))
    if include_choices:
        choice_text = " ".join(
            f"{choice['choice_id']}={choice['text']}"
            for choice in case["choices"])
        choices_doc = dict(case["choices_document"])
        choices_doc["text"] = choice_text
        parts.append(choices_doc)
    return parts


def build_prompt(case: dict, tokenizer: ReferenceTokenizer,
                 include_choices: bool = True) -> dict:
    """Build an explicit segment/boundary prompt with measured token spans."""
    parts = _prompt_parts(case, include_choices)
    input_ids: list[int] = []
    document_ids: list[int] = []
    position_ids: list[int] = []
    valid: list[bool] = []
    segment_rows = []
    document_map: dict[str, int] = {}
    previous_document = None
    position = 0
    for part_index, part in enumerate(parts):
        text = part["text"]
        _require(isinstance(text, str) and bool(text),
                 "prompt segment text must be non-empty")
        document_id = part["document_id"]
        document_int = document_map.setdefault(document_id,
                                               len(document_map))
        encoded = tokenizer.encode(text)
        _require(encoded, "prompt segment tokenized to empty")
        row_start = len(input_ids)
        if previous_document is None or document_int != previous_document:
            position = 0
        for token in encoded:
            input_ids.append(token)
            document_ids.append(document_int)
            position_ids.append(position)
            valid.append(True)
            position += 1
        segment_rows.append({
            "role": part["role"],
            "document_id": document_id,
            "document_index": document_int,
            "text": text,
            "token_start": row_start,
            "token_end": len(input_ids),
        })
        previous_document = document_int
        if part_index != len(parts) - 1:
            input_ids.append(BOUNDARY_ID)
            document_ids.append(document_int)
            position_ids.append(position)
            valid.append(True)
            position += 1
    _require(len(input_ids) <= MAX_SEQUENCE_TOKENS,
             "prompt exceeds the maximum sequence token count")
    support_rows = [row for row in segment_rows
                    if row["role"] == "support"]
    query_rows = [row for row in segment_rows if row["role"] == "question"]
    _require(len(support_rows) == 1 and len(query_rows) == 1,
             "prompt requires exactly one support and one question segment")
    support = support_rows[0]
    query = query_rows[0]
    _require(query["token_start"] >= support["token_end"],
             "query must follow support")
    distance = query["token_start"] - support["token_end"]
    payload = {
        "input_ids": input_ids,
        "document_ids": document_ids,
        "position_ids": position_ids,
        "valid": valid,
        "segments": segment_rows,
        "support_token_span": {"start": support["token_start"],
                               "end": support["token_end"]},
        "query_token_start": query["token_start"],
        "support_to_query_distance_tokens": distance,
        "include_choices": include_choices,
        "truncated": False,
    }
    payload["prompt_sha256"] = sha256_bytes(canonical_bytes(payload))
    return payload


def _candidate_tokens(case: dict, tokenizer: ReferenceTokenizer) -> dict:
    answer_tokens = tokenizer.encode(case["answer_text"])
    _require(answer_tokens, "answer tokenized to empty")
    choice_counts = {
        choice["choice_id"]: len(tokenizer.encode(choice["text"]))
        for choice in case["choices"]
    }
    return {
        "answer_tokens": answer_tokens,
        "answer_token_count": len(answer_tokens),
        "answer_byte_count": len(case["answer_text"].encode("utf-8")),
        "choice_token_counts": choice_counts,
        "eos_token_id": EOS_ID,
    }


def _finalize_case(case: dict, tokenizer: ReferenceTokenizer) -> dict:
    prompt = build_prompt(case, tokenizer, include_choices=True)
    free_prompt = build_prompt(case, tokenizer, include_choices=False)
    candidate = _candidate_tokens(case, tokenizer)
    if prompt["support_to_query_distance_tokens"] > MAX_SEQUENCE_TOKENS:
        raise CapabilityError("distance exceeds sequence cap")
    bucket = ("near" if prompt["support_to_query_distance_tokens"]
              <= DISTANCE_NEAR_MAX else "far")
    _require(bucket == case["distance_role"],
             "measured distance bucket disagrees with declared role")
    case = dict(case)
    case["tokenization"] = {
        "method": "frozen_byte_bpe_segment_offsets_v2",
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_schema": TOKENIZER_SCHEMA,
        "max_sequence_tokens": MAX_SEQUENCE_TOKENS,
        "prompt_token_count": len(prompt["input_ids"]),
        "free_prompt_token_count": len(free_prompt["input_ids"]),
        "support_token_span": prompt["support_token_span"],
        "query_token_start": prompt["query_token_start"],
        "support_to_query_distance_tokens":
            prompt["support_to_query_distance_tokens"],
        "distance_bucket": bucket,
        "answer_token_span": {"start": 0,
                              "end": candidate["answer_token_count"]},
        "answer_token_count": candidate["answer_token_count"],
        "answer_byte_count": candidate["answer_byte_count"],
        "choice_token_counts": candidate["choice_token_counts"],
        "segment_rows": prompt["segments"],
        "document_ids": prompt["document_ids"],
        "position_ids": prompt["position_ids"],
        "truncated": False,
        "character_proxy_used": False,
        "prompt_sha256": prompt["prompt_sha256"],
        "free_prompt_sha256": free_prompt["prompt_sha256"],
    }
    case["schema"] = CASE_SCHEMA
    payload = {key: value for key, value in case.items()
               if key not in ("case_id", "content_sha256")}
    digest = sha256_bytes(canonical_bytes(payload))
    case["content_sha256"] = digest
    case["case_id"] = (f"t0084-{case['task']}-{case['language']}-"
                       f"{case['split']}-{case['pair_role']}-"
                       f"{case['family_id'].rsplit('-', 1)[-1]}-"
                       f"{digest[:8]}")
    _require(len(canonical_bytes(case)) <= MAX_CASE_BYTES,
             f"case exceeds {MAX_CASE_BYTES} bytes")
    return case


def generate_cases(tokenizer: ReferenceTokenizer | None = None,
                   dev_seed: int = GENERATOR_SEEDS["dev"],
                   held_seed: int = GENERATOR_SEEDS["held"]) -> list[dict]:
    if tokenizer is None:
        artifact = build_reference_tokenizer()
        tokenizer = ReferenceTokenizer(artifact, bpe.artifact_sha256(artifact))
    cases: list[dict] = []
    for split, seed in (("dev", dev_seed), ("held", held_seed)):
        for task in TASKS:
            for language in LANGUAGES:
                family = _family(task, language, split, seed, 0)
                for case in family:
                    cases.append(_finalize_case(case, tokenizer))
    _require(len(cases) <= MAX_CASES, "fixture exceeds case cap")
    _require(len({case["case_id"] for case in cases}) == len(cases),
             "duplicate case IDs")
    _require(len({case["content_sha256"] for case in cases}) == len(cases),
             "duplicate case content")
    dev_hashes = {case["content_sha256"] for case in cases
                  if case["split"] == "dev"}
    held_hashes = {case["content_sha256"] for case in cases
                   if case["split"] == "held"}
    _require(not (dev_hashes & held_hashes), "dev/held content overlap")
    return cases


def build_manifest(cases: Sequence[dict], tokenizer: ReferenceTokenizer,
                   cases_sha256: str) -> dict:
    counts: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    pairs: dict[str, int] = {}
    for case in cases:
        cell = f"{case['task']}/{case['language']}"
        counts[case["split"]][cell] = counts[case["split"]].get(cell, 0) + 1
        pairs[case["pair_id"]] = pairs.get(case["pair_id"], 0) + 1
    return {
        "schema": MANIFEST_SCHEMA,
        "case_schema": CASE_SCHEMA,
        "case_count": len(cases),
        "cases_sha256": cases_sha256,
        "max_cases": MAX_CASES,
        "max_case_bytes": MAX_CASE_BYTES,
        "max_sequence_tokens": MAX_SEQUENCE_TOKENS,
        "generator_seeds": {"dev": GENERATOR_SEEDS["dev"],
                            "held": GENERATOR_SEEDS["held"]},
        "tasks": list(TASKS),
        "languages": list(LANGUAGES),
        "splits": {
            split: {
                "count": sum(1 for case in cases if case["split"] == split),
                "cells": counts[split],
            } for split in SPLITS
        },
        "pair_count": len(pairs),
        "pair_members": dict(sorted(pairs.items())),
        "tokenizer": {
            "schema": TOKENIZER_SCHEMA,
            "sha256": tokenizer.sha256,
            "artifact": tokenizer.artifact,
            "vocab_size": tokenizer.vocab_size,
            "method": "deterministic_byte_bpe_reference",
            "boundary_token_id": BOUNDARY_ID,
            "eos_token_id": EOS_ID,
            "special_ids": {"pad": bpe.PAD_ID, "bos": BOS_ID,
                            "eos": EOS_ID, "unk": bpe.UNK_ID},
            "tokenizer_training_documents": [
                {"doc_id": doc.doc_id, "split": doc.split,
                 "language": doc.language, "domain": doc.domain,
                 "sha256": sha256_bytes(doc.text.encode("utf-8"))}
                for doc in TOKENIZER_DOCS
            ],
            "note": ("Fixture tokenizer only; not a production tokenizer and "
                     "not a claim about the project tokenizer."),
        },
        "distance": {
            "method": "frozen_byte_bpe_segment_offsets_v2",
            "status": "measured",
            "near_max_tokens": DISTANCE_NEAR_MAX,
            "character_proxy_used": False,
            "truncation_rejected": True,
            "unit": "tokens",
        },
        "scoring": {
            "normalization": NORMALIZATION,
            "forced_choice": {
                "metric": "length_normalized_mean_logprob",
                "normalization": "mean over candidate tokens plus EOS",
                "tie_rule": "lowest choice_id after exact float comparison",
                "chance": "1 / actual number of declared choices",
            },
            "free_generation": {
                "metric": "exact_normalized_match",
                "chance": None,
                "note": "Reported separately; no invented chance baseline.",
            },
        },
        "natural_contexts": {
            "included": False,
            "status": "separate_held_natural_contexts_not_generated",
        },
        "contamination_claim": False,
        "limitations": [
            "Synthetic design fixtures only; no natural held context, corpus, "
            "trained checkpoint or capability claim.",
            "The reference byte-BPE tokenizer is a declared fixture, not the "
            "project production tokenizer.",
            "Token distance is measured on this fixture tokenizer with an "
            "explicit segment-boundary policy; it is not a character proxy.",
            "Forced-choice and free-generation scores are separate, and only "
            "forced-choice has a chance baseline.",
        ],
    }


def _validate_case(case: dict, tokenizer: ReferenceTokenizer) -> None:
    required = ("schema", "case_id", "family_id", "pair_id", "pair_role",
                "task", "language", "split", "generator_family",
                "generator_seed", "document_mode", "documents",
                "query_document", "choices_document", "question", "choices",
                "answer_text", "answer_choice_id", "answer_oracle",
                "distance_role", "tokenization", "content_sha256")
    missing = [key for key in required if key not in case]
    _require(not missing, f"case missing keys: {missing}")
    _require(case["schema"] == CASE_SCHEMA, "case schema mismatch")
    _require(case["task"] in TASKS, "unknown task")
    _require(case["language"] in LANGUAGES, "unknown language")
    _require(case["split"] in SPLITS, "unknown split")
    _require(case["document_mode"] in ("reset", "continuous"),
             "invalid document mode")
    _require(isinstance(case["documents"], list) and case["documents"],
             "documents must be a non-empty list")
    document_ids = []
    for document in case["documents"]:
        _require(isinstance(document, dict), "document must be an object")
        for key in ("document_id", "role", "text"):
            _require(key in document, f"document missing {key}")
        _require(isinstance(document["text"], str) and document["text"],
                 "document text must be non-empty")
        document_ids.append(document["document_id"])
    _require(isinstance(case["query_document"], dict), "query document required")
    _require(isinstance(case["choices_document"], dict),
             "choices document required")
    _require(case["query_document"]["text"] == case["question"],
             "query document/question mismatch")
    choices = case["choices"]
    _require(isinstance(choices, list) and 2 <= len(choices) <= MAX_CHOICES,
             "invalid choice count")
    _require(len({choice["choice_id"] for choice in choices}) == len(choices),
             "duplicate choice IDs")
    _require(len({choice["text"] for choice in choices}) == len(choices),
             "duplicate choice texts")
    _require(case["answer_choice_id"] in
             {choice["choice_id"] for choice in choices},
             "answer choice ID missing")
    _require(sum(1 for choice in choices
                 if choice["choice_id"] == case["answer_choice_id"]) == 1,
             "answer choice must be unique")
    _require(case["answer_text"] in {choice["text"] for choice in choices},
             "answer text missing from choices")
    for left in choices:
        for right in choices:
            _require(not _is_prefix(left["text"], right["text"]),
                     "choice prefix leakage")
    tokenization = case["tokenization"]
    _require(tokenization["tokenizer_sha256"] == tokenizer.sha256,
             "case tokenizer SHA mismatch")
    _require(tokenization["character_proxy_used"] is False,
             "character proxy is forbidden")
    _require(tokenization["truncated"] is False, "truncated case rejected")
    rebuilt = _finalize_case({key: value for key, value in case.items()
                              if key not in ("tokenization", "case_id",
                                             "content_sha256")}, tokenizer)
    for key in ("support_token_span", "query_token_start",
                "support_to_query_distance_tokens", "distance_bucket",
                "prompt_token_count", "free_prompt_token_count",
                "answer_token_count", "answer_byte_count",
                "choice_token_counts", "prompt_sha256",
                "free_prompt_sha256"):
        _require(tokenization[key] == rebuilt["tokenization"][key],
                 f"recomputed tokenization mismatch: {key}")
    _require(case["content_sha256"] == rebuilt["content_sha256"],
             "content hash mismatch")
    _require(case["case_id"] == rebuilt["case_id"], "case ID/hash mismatch")
    _require(len(canonical_bytes(case)) <= MAX_CASE_BYTES,
             "case exceeds byte cap")


def load_cases(path: str | Path, tokenizer: ReferenceTokenizer) -> list[dict]:
    cases = []
    for line_number, raw in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(raw.strip()), f"blank case line {line_number}")
        try:
            case = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CapabilityError(
                f"{Path(path).name}:{line_number} invalid JSON: {exc}") from exc
        _require(isinstance(case, dict), "case must be an object")
        _validate_case(case, tokenizer)
        cases.append(case)
    _require(0 < len(cases) <= MAX_CASES, "case count out of range")
    _require(len({case["case_id"] for case in cases}) == len(cases),
             "duplicate case IDs")
    _require(len({case["content_sha256"] for case in cases}) == len(cases),
             "duplicate case content")
    return cases


def _validate_prediction(case: dict, prediction: dict) -> None:
    _require(isinstance(prediction, dict), "prediction must be an object")
    _require(prediction.get("case_id") == case["case_id"],
             "prediction case ID mismatch")
    choice_ids = {choice["choice_id"] for choice in case["choices"]}
    _require(prediction.get("choice_id") in choice_ids,
             "prediction choice ID is not declared")
    scores = prediction.get("candidate_logprobs")
    if scores is not None:
        _require(isinstance(scores, dict), "candidate_logprobs must be an object")
        _require(set(scores) == choice_ids,
                 "candidate_logprobs must cover exactly the declared choices")
        for value in scores.values():
            _require(type(value) in (int, float) and math.isfinite(value),
                     "candidate logprob must be finite")
        expected = min(sorted(scores),
                       key=lambda choice_id: (-float(scores[choice_id]),
                                              choice_id))
        _require(prediction["choice_id"] == expected,
                 "declared choice does not follow the length-normalized tie rule")


def _cell(cases: Sequence[dict], predictions: Mapping[str, dict],
          key: str) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for case in cases:
        value = (case["tokenization"][key] if key == "distance_bucket"
                 else case[key])
        groups.setdefault(value, []).append(case)
    rows = []
    for value in sorted(groups):
        bucket = groups[value]
        scored = [case for case in bucket if case["case_id"] in predictions]
        correct = sum(1 for case in scored
                      if predictions[case["case_id"]]["choice_id"]
                      == case["answer_choice_id"])
        chance = (sum(1.0 / len(case["choices"]) for case in scored)
                  / len(scored) if scored else None)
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
            "missing": len(bucket) - len(scored),
        })
    return rows


def score_forced_choice(cases: Sequence[dict], predictions: Mapping[str, dict]) -> dict:
    case_ids = {case["case_id"] for case in cases}
    unknown = sorted(set(predictions) - case_ids)
    _require(not unknown, f"unknown prediction case IDs: {unknown[:5]}")
    missing = sorted(case_ids - set(predictions))
    for case in cases:
        if case["case_id"] in predictions:
            _validate_prediction(case, predictions[case["case_id"]])
    scored = [case for case in cases if case["case_id"] in predictions]
    correct = sum(1 for case in scored
                  if predictions[case["case_id"]]["choice_id"]
                  == case["answer_choice_id"])
    chance = (sum(1.0 / len(case["choices"]) for case in scored) / len(scored)
              if scored else None)
    adjusted = ((correct / len(scored) - chance) / (1.0 - chance)
                if scored and chance is not None and chance < 1 else None)
    pair_rows = []
    pair_ids = sorted({case["pair_id"] for case in cases})
    for pair_id in pair_ids:
        pair = [case for case in cases if case["pair_id"] == pair_id]
        scored_pair = [case for case in pair if case["case_id"] in predictions]
        pair_correct = sum(1 for case in scored_pair
                           if predictions[case["case_id"]]["choice_id"]
                           == case["answer_choice_id"])
        pair_rows.append({
            "pair_id": pair_id,
            "task": pair[0]["task"],
            "language": pair[0]["language"],
            "split": pair[0]["split"],
            "members": len(pair),
            "scored": len(scored_pair),
            "correct": pair_correct,
            "accuracy": (pair_correct / len(scored_pair)
                         if scored_pair else None),
            "missing": len(pair) - len(scored_pair),
        })
    report = {
        "schema": REPORT_SCHEMA,
        "mode": "forced_choice",
        "case_count": len(cases),
        "prediction_count": len(predictions),
        "coverage": len(scored) / len(cases) if cases else 0.0,
        "missing_case_ids": missing,
        "missing_reasons": {
            case_id: "missing_prediction" for case_id in missing
        },
        "overall": {
            "scored": len(scored),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": chance,
            "chance_adjusted": adjusted,
            "floor_accuracy": 0.0,
            "ceiling_accuracy": 1.0,
            "normalization": "length_normalized_mean_logprob",
            "tie_rule": "lowest choice_id after exact float comparison",
        },
        "cells": {
            "task": _cell(cases, predictions, "task"),
            "operation": _cell(cases, predictions, "task"),
            "language": _cell(cases, predictions, "language"),
            "distance_bucket": _cell(cases, predictions, "distance_bucket"),
            "document_mode": _cell(cases, predictions, "document_mode"),
            "pair_role": _cell(cases, predictions, "pair_role"),
        },
        "paired": pair_rows,
        "distance_status": "measured",
        "tokenizer_sha256": (cases[0]["tokenization"]["tokenizer_sha256"]
                             if cases else None),
        "limitations": [
            "Synthetic exact-choice diagnostic only; no natural-language or "
            "universal capability claim.",
            "Missing predictions are reported, never scored as zero.",
            "Chance is computed from the actual declared choice set and only "
            "for forced choice.",
            "Token distance is measured on the fixture tokenizer; it is not a "
            "character proxy.",
        ],
    }
    return report


def _free_cell(cases: Sequence[dict], responses: Mapping[str, str],
               key: str) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for case in cases:
        value = (case["tokenization"][key] if key == "distance_bucket"
                 else case[key])
        groups.setdefault(value, []).append(case)
    rows = []
    for value in sorted(groups):
        bucket = groups[value]
        scored = [case for case in bucket if case["case_id"] in responses]
        correct = 0
        for case in scored:
            normalized = normalize_answer(responses[case["case_id"]])
            accepted = {normalize_answer(item)
                        for item in case["answer_oracle"]["accepted"]}
            correct += int(bool(normalized) and normalized in accepted)
        rows.append({
            "value": value,
            "cases": len(bucket),
            "scored": len(scored),
            "coverage": len(scored) / len(bucket),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": None,
            "chance_adjusted": None,
            "missing": len(bucket) - len(scored),
        })
    return rows


def score_free_generation(cases: Sequence[dict], responses: Mapping[str, str]) -> dict:
    case_ids = {case["case_id"] for case in cases}
    unknown = sorted(set(responses) - case_ids)
    _require(not unknown, f"unknown response case IDs: {unknown[:5]}")
    missing = sorted(case_ids - set(responses))
    scored = [case for case in cases if case["case_id"] in responses]
    correct = 0
    for case in scored:
        normalized = normalize_answer(responses[case["case_id"]])
        accepted = {normalize_answer(item)
                    for item in case["answer_oracle"]["accepted"]}
        correct += int(bool(normalized) and normalized in accepted)
    return {
        "schema": REPORT_SCHEMA,
        "mode": "free_generation",
        "case_count": len(cases),
        "response_count": len(responses),
        "coverage": len(scored) / len(cases) if cases else 0.0,
        "missing_case_ids": missing,
        "missing_reasons": {case_id: "missing_response" for case_id in missing},
        "overall": {
            "scored": len(scored),
            "correct": correct,
            "accuracy": correct / len(scored) if scored else None,
            "chance_accuracy": None,
            "chance_adjusted": None,
            "floor_accuracy": 0.0,
            "ceiling_accuracy": 1.0,
            "normalization": NORMALIZATION,
            "chance_note": "No chance baseline is invented for free generation.",
        },
        "cells": {
            "task": _free_cell(scored, responses, "task"),
            "operation": _free_cell(scored, responses, "task"),
            "language": _free_cell(scored, responses, "language"),
            "distance_bucket": _free_cell(scored, responses,
                                         "distance_bucket"),
            "pair_role": _free_cell(scored, responses, "pair_role"),
        },
        "limitations": [
            "Free generation is scored separately by exact normalized match.",
            "No chance baseline is claimed for free generation.",
        ],
    }


def report_markdown(report: dict) -> str:
    lines = ["# T0084 capability report", "",
             f"- **Mode:** `{report['mode']}`",
             f"- **Coverage:** {report['coverage']:.3f} "
             f"({report['overall']['scored']}/{report['case_count']})",
             f"- **Accuracy:** {report['overall']['accuracy']}"]
    if report["mode"] == "forced_choice":
        lines += [f"- **Chance:** {report['overall']['chance_accuracy']}",
                  f"- **Chance-adjusted:** "
                  f"{report['overall']['chance_adjusted']}",
                  f"- **Token distance:** `{report['distance_status']}`"]
    else:
        lines += ["- **Chance:** not applicable (free generation)"]
    lines.append("")
    for name, rows in report.get("cells", {}).items():
        lines += [f"## {name}",
                  "| Value | Scored/Cases | Accuracy | Chance | Adjusted |",
                  "|---|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(f"| {row['value']} | {row['scored']}/{row['cases']} | "
                         f"{row['accuracy']} | {row['chance_accuracy']} | "
                         f"{row['chance_adjusted']} |")
        lines.append("")
    if report.get("paired"):
        lines += ["## Paired groups",
                  "| Pair | Task | Scored/Members | Accuracy | Missing |",
                  "|---|---|---:|---:|---:|"]
        for row in report["paired"]:
            lines.append(f"| {row['pair_id']} | {row['task']} | "
                         f"{row['scored']}/{row['members']} | "
                         f"{row['accuracy']} | {row['missing']} |")
        lines.append("")
    lines += ["## Limitations"] + [f"- {item}"
                                   for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def _load_predictions(path: str | Path) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    for line_number, raw in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(raw.strip()), f"blank prediction line {line_number}")
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CapabilityError(
                f"{Path(path).name}:{line_number} invalid JSON: {exc}") from exc
        _require(isinstance(record, dict), "prediction must be an object")
        case_id = record.get("case_id")
        _require(isinstance(case_id, str) and case_id,
                 "prediction case_id required")
        _require(case_id not in predictions, f"duplicate prediction: {case_id}")
        predictions[case_id] = record
    return predictions


def _load_responses(path: str | Path) -> dict[str, str]:
    responses: dict[str, str] = {}
    for line_number, raw in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(raw.strip()), f"blank response line {line_number}")
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CapabilityError(
                f"{Path(path).name}:{line_number} invalid JSON: {exc}") from exc
        _require(isinstance(record, dict), "response must be an object")
        case_id = record.get("case_id")
        _require(isinstance(case_id, str) and case_id,
                 "response case_id required")
        _require(case_id not in responses, f"duplicate response: {case_id}")
        _require(isinstance(record.get("response"), str),
                 "response text required")
        responses[case_id] = record["response"]
    return responses


def generate_fixtures(out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifact = build_reference_tokenizer()
    digest = bpe.artifact_sha256(artifact)
    tokenizer_path = out / "tokenizer.json"
    tokenizer_path.write_text(bpe.serialize_artifact(artifact),
                              encoding="utf-8")
    tokenizer = ReferenceTokenizer(artifact, digest)
    cases = generate_cases(tokenizer)
    cases_path = out / "capability-cases.jsonl"
    cases_path.write_text(
        "\n".join(canonical_json(case) for case in cases) + "\n",
        encoding="utf-8")
    manifest = build_manifest(cases, tokenizer, sha256_file(cases_path))
    (out / "capability-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    return {"cases": cases, "manifest": manifest,
            "tokenizer": tokenizer, "tokenizer_path": tokenizer_path,
            "cases_path": cases_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--out", required=True)
    score = sub.add_parser("score-forced")
    score.add_argument("--cases", required=True)
    score.add_argument("--tokenizer", required=True)
    score.add_argument("--predictions", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--markdown")
    free = sub.add_parser("score-free")
    free.add_argument("--cases", required=True)
    free.add_argument("--tokenizer", required=True)
    free.add_argument("--responses", required=True)
    free.add_argument("--out", required=True)
    free.add_argument("--markdown")
    args = parser.parse_args(argv)
    if args.command == "generate":
        result = generate_fixtures(args.out)
        print(f"generated {len(result['cases'])} cases in {args.out}")
        return 0
    tokenizer = ReferenceTokenizer.from_path(args.tokenizer)
    cases = load_cases(args.cases, tokenizer)
    if args.command == "score-forced":
        predictions = _load_predictions(args.predictions)
        report = score_forced_choice(cases, predictions)
    else:
        responses = _load_responses(args.responses)
        report = score_free_generation(cases, responses)
    Path(args.out).write_text(canonical_json(report) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(report_markdown(report),
                                       encoding="utf-8")
    print(f"coverage={report['coverage']:.3f} "
          f"accuracy={report['overall']['accuracy']}")
    return 0 if not report["missing_case_ids"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
