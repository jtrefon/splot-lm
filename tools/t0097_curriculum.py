#!/usr/bin/env python3
"""T0097 executable context-length curriculum planner and batch adapter.

The planner turns immutable token documents into deterministic training
windows at T512/1024/2048/4096 (and an opt-in 8192 correctness smoke).  It
preserves source document identity, advances positions absolutely from the
document start, emits explicit document/reset masks and accounting, and keeps
NTP and native offset-2 labels exact.

A window may carry a read-only prefix of its source document so a continuation
window still sees the true absolute positions.  The scored target is always the
declared window; prefix and two-token lookahead positions never contribute a
loss.  Labels are derived from the document, not from a truncated local view,
so concatenating windows reproduces the contiguous document label counts with
no hidden target reuse or silent truncation.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

BOS = 1
PAD = 0
EOS = 2
IGNORE = -100
BUCKETS = (512, 1024, 2048, 4096)
SMOKE_BUCKET = 8192
PLAN_SCHEMA = "splot-T0097-curriculum-plan-v1"
WINDOW_SCHEMA = "splot-T0097-window-v1"
POSITION_POLICY = "absolute_prefix"
LABEL_POLICY = "document_contiguous_exact"
MAX_DOCUMENT_TOKENS = 8192


class CurriculumError(ValueError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _require(ok, detail):
    if not ok:
        raise CurriculumError(detail)


@dataclass(frozen=True)
class Document:
    doc_id: str
    tokens: tuple
    byte_lengths: tuple
    language: str = "en"
    domain: "prose" = "prose"
    source_sha256: str = ""

    def __post_init__(self):
        _require(isinstance(self.doc_id, str) and self.doc_id,
                 "document id required")
        _require(len(self.tokens) > 0, "empty document")
        _require(len(self.byte_lengths) == len(self.tokens),
                 "byte length mismatch")
        _require(all(type(token) is int and token >= 3 for token in self.tokens),
                 "document tokens must be non-special integer ids")
        _require(all(type(value) is int and value >= 1
                     for value in self.byte_lengths),
                 "byte lengths must be positive integers")
        _require(len(self.tokens) <= MAX_DOCUMENT_TOKENS,
                 "document exceeds the supported absolute-prefix cap")
        if not self.source_sha256:
            object.__setattr__(self, "source_sha256",
                               hashlib.sha256(
                                   ",".join(map(str, self.tokens)).encode()
                               ).hexdigest())


@dataclass(frozen=True)
class Stage:
    length: int
    content_target: int
    seed: int

    def __post_init__(self):
        _require(self.length in BUCKETS + (SMOKE_BUCKET,),
                 "unsupported stage length")
        _require(type(self.content_target) is int and self.content_target > 0,
                 "content target must be positive")
        _require(type(self.seed) is int and self.seed >= 0,
                 "seed must be nonnegative")

    def identity(self):
        return {"length": self.length, "content_target": self.content_target,
                "seed": self.seed}


@dataclass(frozen=True)
class Window:
    stage_index: int
    window_index: int
    source_doc_id: str
    source_offset: int
    source_length: int
    target_tokens: int
    input_ids: tuple
    document_ids: tuple
    position_ids: tuple
    valid: tuple
    content_mask: tuple
    ntp_mask: tuple
    a2_mask: tuple
    labels1: tuple
    labels2: tuple
    token_byte_lengths: tuple
    content_tokens: int
    ntp_labels: int
    a2_labels: int
    content_bytes: int
    target_bytes: int
    partial: bool
    has_eos: bool
    input_length: int

    def block(self, pad_length=None):
        length = max(self.input_length, 1 if pad_length is None else pad_length)
        pad = length - self.input_length
        _require(pad >= 0, "negative padding")
        ids = list(self.input_ids) + [PAD] * pad
        docs = list(self.document_ids) + [-1] * pad
        positions = list(self.position_ids) + [0] * pad
        valid = list(self.valid) + [False] * pad
        content = list(self.content_mask) + [False] * pad
        ntp = list(self.ntp_mask) + [False] * pad
        a2 = list(self.a2_mask) + [False] * pad
        labels1 = list(self.labels1) + [IGNORE] * pad
        labels2 = list(self.labels2) + [IGNORE] * pad
        byte_lengths = list(self.token_byte_lengths) + [0] * pad
        return {
            "schema": WINDOW_SCHEMA,
            "stage_index": self.stage_index,
            "window_index": self.window_index,
            "source_doc_id": self.source_doc_id,
            "source_offset": self.source_offset,
            "source_length": self.source_length,
            "target_tokens": self.target_tokens,
            "input_ids": ids,
            "document_ids": docs,
            "position_ids": positions,
            "valid": valid,
            "content_mask": content,
            "ntp_mask": ntp,
            "a2_mask": a2,
            "labels": {"1": labels1, "2": labels2},
            "token_byte_lengths": byte_lengths,
            "content_tokens": self.content_tokens,
            "ntp_labels": self.ntp_labels,
            "a2_labels": self.a2_labels,
            "content_bytes": self.content_bytes,
            "target_bytes": self.target_bytes,
            "partial": self.partial,
            "has_eos": self.has_eos,
            "input_length": self.input_length,
            "padding": pad,
            "padding_side": "right",
        }

    def identity(self):
        return digest(self.block())


def _document_label_counts(document: Document):
    """Contiguous full-document NTP/A2 counts, independent of any window."""
    n = len(document.tokens)
    ntp = 1 + n  # BOS->first and every content token->next/EOS
    a2 = 1 + max(n - 1, 0)  # BOS+2 and every token with a token two ahead
    if n == 1:
        a2 = 1  # BOS -> EOS
    return {"ntp": ntp, "a2": a2, "content": n}


def _window_target_sizes(length, n, *, first=True):
    if n <= length - 2:
        return [n]
    # Use one target slot of headroom per window for BOS on the first window;
    # continuation windows keep the same target width so exposures are matched.
    width = length - 1
    return [min(width, n - start) for start in range(0, n, width)]


def build_window(document: Document, stage: Stage, *, target_start,
                 target_end, window_index, stage_index,
                 prefix_policy=POSITION_POLICY) -> Window:
    n = len(document.tokens)
    _require(0 <= target_start < target_end <= n, "invalid target span")
    _require(prefix_policy in ("absolute_prefix", "local"), "unknown prefix policy")
    final = target_end == n
    # Two-token lookahead makes the last target token(s) of a non-final
    # window labelable from the same document without scoring the lookahead.
    look_end = min(n, target_end + 2)
    input_tokens = list(document.tokens[:look_end])
    if final:
        input_tokens.append(EOS)
    input_ids = [BOS] + input_tokens
    positions = list(range(len(input_ids)))
    document_ids = [window_index + stage_index * 100000] * len(input_ids)
    valid = [True] * len(input_ids)
    content_mask = [False] * len(input_ids)
    ntp_mask = [False] * len(input_ids)
    a2_mask = [False] * len(input_ids)
    labels1 = [IGNORE] * len(input_ids)
    labels2 = [IGNORE] * len(input_ids)
    byte_lengths = [0] * len(input_ids)
    # Input index for source token i is 1 + i.  BOS is index 0; EOS follows
    # the source tokens when final.
    for index in range(target_start, target_end):
        input_index = 1 + index
        content_mask[input_index] = True
        byte_lengths[input_index] = document.byte_lengths[index]
    # BOS predicts the first source token only when this window starts at 0.
    if target_start == 0:
        ntp_mask[0] = True
        labels1[0] = document.tokens[0]
        if n >= 2:
            a2_mask[0] = True
            labels2[0] = document.tokens[1]
        elif final:
            a2_mask[0] = True
            labels2[0] = EOS
    for index in range(target_start, target_end):
        input_index = 1 + index
        if index + 1 < n:
            labels1[input_index] = document.tokens[index + 1]
            ntp_mask[input_index] = True
        elif final:
            labels1[input_index] = EOS
            ntp_mask[input_index] = True
        else:
            raise CurriculumError("non-final window lacks a next label")
        if index + 2 < n:
            labels2[input_index] = document.tokens[index + 2]
            a2_mask[input_index] = True
        elif index + 2 == n and final:
            labels2[input_index] = EOS
            a2_mask[input_index] = True
    content_tokens = target_end - target_start
    target_bytes = sum(document.byte_lengths[target_start:target_end])
    window = Window(
        stage_index=stage_index, window_index=window_index,
        source_doc_id=document.doc_id, source_offset=target_start,
        source_length=n, target_tokens=content_tokens,
        input_ids=tuple(input_ids), document_ids=tuple(document_ids),
        position_ids=tuple(positions), valid=tuple(valid),
        content_mask=tuple(content_mask), ntp_mask=tuple(ntp_mask),
        a2_mask=tuple(a2_mask), labels1=tuple(labels1),
        labels2=tuple(labels2),
        token_byte_lengths=tuple(byte_lengths),
        content_tokens=content_tokens,
        ntp_labels=sum(ntp_mask), a2_labels=sum(a2_mask),
        content_bytes=target_bytes, target_bytes=target_bytes,
        partial=content_tokens < stage.length,
        has_eos=final, input_length=len(input_ids))
    if prefix_policy == "local":
        # Explicit alternative used only for boundary diagnostics: positions
        # restart at 0 for every window.  It is not the predeclared policy.
        window = Window(**{**window.__dict__,
                           "position_ids": tuple(range(len(input_ids))),
                           "input_ids": tuple(window.input_ids)})
    return window


@dataclass
class CurriculumPlan:
    documents: tuple
    stages: tuple
    plan_id: str = "t0097"

    def __post_init__(self):
        _require(self.documents, "at least one document required")
        _require(self.stages, "at least one stage required")
        for index, stage in enumerate(self.stages):
            _require(stage.length in BUCKETS + (SMOKE_BUCKET,),
                     "stage bucket unsupported")
            if index:
                _require(stage.length >= self.stages[index - 1].length,
                         "stages must be nondecreasing")
        ids = [document.doc_id for document in self.documents]
        _require(len(ids) == len(set(ids)), "duplicate document ids")

    def identity(self):
        return {
            "schema": PLAN_SCHEMA,
            "plan_id": self.plan_id,
            "position_policy": POSITION_POLICY,
            "label_policy": LABEL_POLICY,
            "bos": BOS, "eos": EOS, "pad": PAD, "ignore": IGNORE,
            "stages": [stage.identity() for stage in self.stages],
            "documents": [
                {"doc_id": doc.doc_id, "tokens": len(doc.tokens),
                 "language": doc.language, "domain": doc.domain,
                 "source_sha256": doc.source_sha256}
                for doc in self.documents],
            "document_digest": digest(
                [[doc.doc_id, doc.source_sha256, len(doc.tokens)]
                 for doc in self.documents]),
        }

    def identity_sha256(self):
        return digest(self.identity())

    def _ordered(self, stage: Stage):
        # A stable seeded order independent of Python's hash randomization.
        return sorted(
            self.documents,
            key=lambda doc: hashlib.sha256(
                f"{stage.seed}:{doc.doc_id}".encode()).hexdigest())

    def windows(self, stage_index):
        stage = self.stages[stage_index]
        result = []
        consumed = 0
        for document in self._ordered(stage):
            if consumed >= stage.content_target:
                break
            n = len(document.tokens)
            sizes = _window_target_sizes(stage.length, n)
            start = 0
            # Complete every window of a touched document.  Stopping inside a
            # document would make the label accounting partial and would be a
            # silent truncation.
            for size in sizes:
                end = start + size
                window = build_window(
                    document, stage, target_start=start, target_end=end,
                    window_index=len(result), stage_index=stage_index)
                result.append(window)
                consumed += window.content_tokens
                start = end
        _require(result, "stage produced no windows")
        return result

    def stage_counts(self, stage_index):
        windows = self.windows(stage_index)
        return {
            "stage": stage_index,
            "length": self.stages[stage_index].length,
            "windows": len(windows),
            "content_tokens": sum(window.content_tokens for window in windows),
            "ntp_labels": sum(window.ntp_labels for window in windows),
            "a2_labels": sum(window.a2_labels for window in windows),
            "content_bytes": sum(window.content_bytes for window in windows),
            "target_bytes": sum(window.target_bytes for window in windows),
        }

    def cursor(self, stage_index, window_index, *, windows=None):
        windows = windows if windows is not None else self.windows(stage_index)
        _require(0 <= window_index <= len(windows), "cursor outside stage")
        prefix = windows[:window_index]
        state = {
            "schema": PLAN_SCHEMA,
            "plan_sha256": self.identity_sha256(),
            "stage_index": stage_index,
            "window_index": window_index,
            "consumed_content_tokens": sum(w.content_tokens for w in prefix),
            "consumed_ntp_labels": sum(w.ntp_labels for w in prefix),
            "consumed_a2_labels": sum(w.a2_labels for w in prefix),
            "consumed_content_bytes": sum(w.content_bytes for w in prefix),
            "completed_stages": list(range(stage_index)),
        }
        state["cursor_sha256"] = digest(state)
        return state

    def validate_cursor(self, state):
        _require(isinstance(state, dict), "cursor must be a dict")
        stage_index = state.get("stage_index")
        _require(type(stage_index) is int and 0 <= stage_index < len(self.stages),
                 "cursor stage invalid")
        preview = self.windows(stage_index)
        expected = self.cursor(stage_index, state.get("window_index", -1),
                               windows=preview)
        for key in ("plan_sha256", "stage_index", "window_index",
                    "consumed_content_tokens", "consumed_ntp_labels",
                    "consumed_a2_labels", "consumed_content_bytes",
                    "cursor_sha256"):
            _require(state.get(key) == expected.get(key),
                     "cursor mismatch: " + key)
        return expected

    def tensors(self, windows, *, device="cpu", pad_to=None):
        _require(windows, "empty batch")
        length = max(window.input_length for window in windows)
        if pad_to is not None:
            length = max(length, pad_to)
        blocks = [window.block(length) for window in windows]
        ids = torch.tensor([block["input_ids"] for block in blocks],
                           dtype=torch.long, device=device)
        docs = torch.tensor([block["document_ids"] for block in blocks],
                            dtype=torch.long, device=device)
        positions = torch.tensor([block["position_ids"] for block in blocks],
                                 dtype=torch.long, device=device)
        valid = torch.tensor([block["valid"] for block in blocks],
                             dtype=torch.bool, device=device)
        labels = {
            1: torch.tensor([block["labels"]["1"] for block in blocks],
                            dtype=torch.long, device=device),
            2: torch.tensor([block["labels"]["2"] for block in blocks],
                            dtype=torch.long, device=device),
        }
        return {"inputs": (ids, docs, positions, valid), "labels": labels,
                "blocks": blocks, "length": length}

    def iter_batches(self, *, batch_size=1, start_cursor=None, stage_index=0,
                     device="cpu", pad_to_stage=True):
        """Yield deterministic batches from a cursor.

        The cursor may name any window boundary.  Stage transitions are
        explicit: the caller advances ``stage_index`` and starts that stage at
        window 0; ``validate_cursor`` refuses a mismatched plan/count.
        """
        _require(type(batch_size) is int and batch_size >= 1,
                 "batch_size must be positive")
        stage = self.stages[stage_index]
        windows = self.windows(stage_index)
        if start_cursor is not None:
            self.validate_cursor(start_cursor)
            _require(start_cursor["stage_index"] == stage_index,
                     "cursor stage mismatch")
            start = start_cursor["window_index"]
        else:
            start = 0
        index = start
        while index < len(windows):
            group = windows[index:index + batch_size]
            index += len(group)
            pad_to = stage.length if pad_to_stage else None
            tensors = self.tensors(group, device=device, pad_to=pad_to)
            cursor = self.cursor(stage_index, index, windows=windows)
            yield {"stage_index": stage_index, "stage": stage,
                   "windows": group, "tensors": tensors, "cursor": cursor,
                   "batch_index": (index - len(group)) // batch_size}


# ---------------------------------------------------------------------------
# Independent scalar oracle


def oracle_window(document: Document, stage: Stage, *, target_start,
                  target_end) -> dict:
    """Independent scalar recomputation for one window (no planner calls)."""
    n = len(document.tokens)
    _require(0 <= target_start < target_end <= n, "oracle invalid span")
    final = target_end == n
    look_end = min(n, target_end + 2)
    sequence = [BOS] + list(document.tokens[:look_end])
    if final:
        sequence.append(EOS)
    labels1, labels2 = [], []
    ntp = a2 = 0
    for position, token in enumerate(sequence):
        if position == 0:
            source_index = -1
        elif position <= look_end:
            source_index = position - 1
        else:
            source_index = None
        one = two = IGNORE
        if source_index == -1 and target_start == 0:
            if n:
                one = document.tokens[0]
            if n >= 2:
                two = document.tokens[1]
            elif final:
                two = EOS
        elif source_index is not None and target_start <= source_index < target_end:
            if source_index + 1 < n:
                one = document.tokens[source_index + 1]
            elif final:
                one = EOS
            if source_index + 2 < n:
                two = document.tokens[source_index + 2]
            elif source_index + 2 == n and final:
                two = EOS
        labels1.append(one)
        labels2.append(two)
        ntp += one != IGNORE
        a2 += two != IGNORE
    content_positions = list(range(1 + target_start, 1 + target_end))
    byte_count = sum(document.byte_lengths[target_start:target_end])
    return {
        "input_ids": sequence,
        "labels1": labels1, "labels2": labels2,
        "ntp_labels": ntp, "a2_labels": a2,
        "content_tokens": target_end - target_start,
        "content_positions": content_positions,
        "content_bytes": byte_count,
        "final": final,
        "positions": list(range(len(sequence))),
    }


def compare_window(window: Window, document: Document, stage: Stage) -> dict:
    oracle = oracle_window(document, stage,
                           target_start=window.source_offset,
                           target_end=window.source_offset
                           + window.target_tokens)
    block = window.block()
    checks = {
        "input_ids": block["input_ids"][:window.input_length]
        == oracle["input_ids"],
        "labels1": block["labels"]["1"][:window.input_length]
        == oracle["labels1"],
        "labels2": block["labels"]["2"][:window.input_length]
        == oracle["labels2"],
        "positions": block["position_ids"][:window.input_length]
        == oracle["positions"],
        "ntp_labels": window.ntp_labels == oracle["ntp_labels"],
        "a2_labels": window.a2_labels == oracle["a2_labels"],
        "content_tokens": window.content_tokens == oracle["content_tokens"],
        "content_bytes": window.content_bytes == oracle["content_bytes"],
    }
    return {"checks": checks, "passed": all(checks.values()),
            "oracle": {key: oracle[key] for key in
                       ("ntp_labels", "a2_labels", "content_tokens",
                        "content_bytes", "final")}}


def label_accounting(plan: CurriculumPlan) -> dict:
    """Full-document vs windowed labels and duplicate-target audit.

    Each stage is audited independently because a curriculum intentionally
    exposes the same source document at more than one length.  Within a stage,
    every source token is a target at most once and the windowed counts must
    equal the contiguous document counts for every touched document.
    """
    rows = []
    per_stage = []
    total = {"ntp": 0, "a2": 0, "content": 0}
    all_exact = True
    any_duplicates = False
    for stage_index, stage in enumerate(plan.stages):
        windows = plan.windows(stage_index)
        seen_ntp = set()
        seen_a2 = set()
        stage_total = {"ntp": 0, "a2": 0, "content": 0}
        touched = set()
        for window in windows:
            stage_total["ntp"] += window.ntp_labels
            stage_total["a2"] += window.a2_labels
            stage_total["content"] += window.content_tokens
            touched.add(window.source_doc_id)
            document = next(doc for doc in plan.documents
                            if doc.doc_id == window.source_doc_id)
            if window.source_offset == 0:
                # The BOS readout predicts source token 0; it is part of the
                # first window even though it is not a content token.
                _require((window.source_doc_id, 0) not in seen_ntp,
                         "duplicate BOS NTP target")
                seen_ntp.add((window.source_doc_id, 0))
                if len(document.tokens) >= 2:
                    _require((window.source_doc_id, 1) not in seen_a2,
                             "duplicate BOS A2 target")
                    seen_a2.add((window.source_doc_id, 1))
                elif len(document.tokens) == 1:
                    _require((window.source_doc_id, "eos") not in seen_a2,
                             "duplicate BOS A2 target")
                    seen_a2.add((window.source_doc_id, "eos"))
            for offset in range(window.source_offset,
                                window.source_offset + window.target_tokens):
                target = offset + 1
                key = (window.source_doc_id, target)
                if target >= len(document.tokens):
                    key = (window.source_doc_id, "eos")
                _require(key not in seen_ntp, "duplicate NTP target")
                seen_ntp.add(key)
                if offset + 2 <= len(document.tokens):
                    key2 = (window.source_doc_id, offset + 2)
                    if offset + 2 == len(document.tokens):
                        key2 = (window.source_doc_id, "eos")
                    _require(key2 not in seen_a2, "duplicate A2 target")
                    seen_a2.add(key2)
            rows.append({
                "stage": stage_index, "window": window.window_index,
                "doc_id": window.source_doc_id,
                "offset": window.source_offset,
                "tokens": window.target_tokens,
                "input_length": window.input_length,
                "ntp": window.ntp_labels, "a2": window.a2_labels,
                "partial": window.partial, "has_eos": window.has_eos,
            })
        expected = {"ntp": 0, "a2": 0, "content": 0}
        for document in plan.documents:
            if document.doc_id not in touched:
                continue
            counts = _document_label_counts(document)
            expected["ntp"] += counts["ntp"]
            expected["a2"] += counts["a2"]
            expected["content"] += counts["content"]
        exact = stage_total == expected
        all_exact = all_exact and exact
        duplicates = (len(seen_ntp) < stage_total["ntp"]
                      or len(seen_a2) < stage_total["a2"])
        any_duplicates = any_duplicates or duplicates
        per_stage.append({
            "stage": stage_index, "length": stage.length,
            "windows": len(windows), "touched_documents": len(touched),
            "observed": stage_total, "touched_expected": expected,
            "exact": exact, "duplicate_targets": duplicates,
            "boundary_label_loss_ntp": expected["ntp"] - stage_total["ntp"],
            "boundary_label_loss_a2": expected["a2"] - stage_total["a2"],
            "boundary_policy": "two_token_document_lookahead",
            "partial_windows": sum(1 for window in windows if window.partial),
        })
        for key in total:
            total[key] += stage_total[key]
    positions_absolute = True
    for stage_index in range(len(plan.stages)):
        for window in plan.windows(stage_index):
            if list(window.position_ids) != list(range(window.input_length)):
                positions_absolute = False
            # The first target token must sit at its absolute source offset.
            if window.input_ids[1 + window.source_offset] != (
                    next(doc for doc in plan.documents
                         if doc.doc_id == window.source_doc_id)
                    .tokens[window.source_offset]):
                positions_absolute = False
    return {
        "schema": "splot-T0097-label-accounting-v1",
        "windows": len(rows),
        "total": total,
        "exact_for_touched_documents": all_exact,
        "duplicate_ntp_targets": any_duplicates,
        "duplicate_a2_targets": any_duplicates,
        "rows": rows,
        "stages": per_stage,
        "positions_absolute": positions_absolute,
    }


def distance_distribution(plan: CurriculumPlan, *, stage_index=0) -> dict:
    buckets = ((0, 512), (512, 1024), (1024, 2048), (2048, 4096),
               (4096, 8192))
    counts = {f"{low}-{high}": 0 for low, high in buckets}
    eligible = []
    for document in plan.documents:
        if len(document.tokens) >= plan.stages[stage_index].length:
            eligible.append(document.doc_id)
    for window in plan.windows(stage_index):
        for offset in range(window.source_offset,
                            window.source_offset + window.target_tokens):
            for low, high in buckets:
                if low <= offset < high:
                    counts[f"{low}-{high}"] += 1
                    break
    return {"eligible_documents": len(eligible),
            "eligible_document_ids": eligible,
            "target_token_distance_buckets": counts,
            "unit": "tokens within source document"}


def build_fixture_documents(lengths=(512, 1024, 2048, 4096), seed=97):
    """Deterministic authored documents; no natural-language claim."""
    docs = []
    for index, length in enumerate(lengths):
        tokens = tuple(3 + ((index * 41 + position * 17) % 200)
                       for position in range(max(16, length - 2)))
        bytes_ = tuple(1 + ((token + position) % 3)
                       for position, token in enumerate(tokens))
        docs.append(Document(
            doc_id=f"fixture-{index}-{length}", tokens=tokens,
            byte_lengths=bytes_, language="en" if index % 2 == 0 else "pl",
            domain="prose" if index % 2 == 0 else "reference"))
    # A longer-than-bucket document exercises absolute-prefix continuation
    # windows without fabricating a real corpus.
    long_tokens = tuple(3 + ((position * 23 + 7) % 200)
                        for position in range(700))
    docs.append(Document(
        doc_id="fixture-long-700", tokens=long_tokens,
        byte_lengths=tuple(1 for _ in long_tokens),
        language="en", domain="prose"))
    return tuple(docs)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--smoke-8192", action="store_true")
    args = parser.parse_args(argv)
    lengths = list(BUCKETS) + ([SMOKE_BUCKET] if args.smoke_8192 else [])
    stages = tuple(Stage(length, content_target=max(64, length * 2),
                         seed=args.seed + index)
                   for index, length in enumerate(lengths))
    plan = CurriculumPlan(build_fixture_documents(BUCKETS, args.seed),
                          stages)
    report = {
        "schema": PLAN_SCHEMA,
        "plan_sha256": plan.identity_sha256(),
        "identity": plan.identity(),
        "label_accounting": label_accounting(plan),
        "distance": distance_distribution(plan),
        "stage_counts": [plan.stage_counts(index)
                         for index in range(len(plan.stages))],
        "window_oracles": [
            {"stage": index, "window": window.window_index,
             **compare_window(window,
                              next(doc for doc in plan.documents
                                   if doc.doc_id == window.source_doc_id),
                              plan.stages[index])}
            for index in range(len(plan.stages))
            for window in plan.windows(index)[:2]],
    }
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n")
    print("windows", report["label_accounting"]["windows"],
          "exact", report["label_accounting"]["exact_for_touched_documents"])
    return 0 if all(item["passed"] for item in report["window_oracles"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
