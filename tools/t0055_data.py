"""T0055 verified T0053 corpus, eligible subset and matched raw-byte windows.

The sealed test split is metadata-audited only.  Training and validation windows
are built from the frozen T0053 records, not from a new acquisition.  Window
sizes are chosen per language/domain cell so every candidate tokenizer fits the
same raw bytes inside T=512, with BOS/EOS and padding masked separately.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from pilot_stream_corpus import SPECIAL_IDS, SPECIAL_TOKENS

SEQUENCE = 512
BOS = SPECIAL_IDS["<bos>"]
EOS = SPECIAL_IDS["<eos>"]
PAD = SPECIAL_IDS["<pad>"]
LANGUAGES = ("pl", "en", "code", "mixed")
DOMAINS = ("general", "literature", "history", "geography", "math",
           "physical_science", "life_science", "engineering", "programming",
           "systems", "social_science", "education")
LICENSE_ALLOW = {"PD", "PD-PROVIDER", "CC0-1.0", "CC-BY-4.0", "CC-BY-3.0",
                 "PSF-2.0", "EU-REUSE-2011-833", "US-GOV-PD", "NASA-PD"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_text(value: str) -> str:
    return sha(value.encode("utf-8"))


def load_jsonl_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_reservoir(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _license_ok(record: dict) -> tuple[bool, str]:
    if record["license_id"] not in LICENSE_ALLOW:
        return False, "licence_not_allowlisted"
    prov = record["provenance"]
    if not re.fullmatch(r"[0-9a-f]{64}", prov.get("license_evidence_sha256", "")):
        return False, "missing_licence_evidence"
    if not record.get("attribution"):
        return False, "missing_attribution"
    if not prov.get("license_basis") or not prov.get("territorial_basis"):
        return False, "missing_territorial_basis"
    if record["license_id"] == "PD":
        death = prov.get("author_death_year")
        if not isinstance(death, int) or death + 70 >= 2026:
            return False, "pd_author_not_clear"
        if prov.get("derivation") != "original":
            return False, "pd_derivative_not_cleared"
    if record["license_id"] in ("CC-BY-4.0", "CC-BY-3.0", "CC0-1.0"):
        if not str(prov.get("license_url", "")).startswith("https://creativecommons.org/"):
            return False, "cc_url_not_item_level"
    if record["license_id"] == "EU-REUSE-2011-833":
        if "2011/833" not in prov.get("license_basis", ""):
            return False, "eu_reuse_basis_missing"
    if record["license_id"] in ("US-GOV-PD", "NASA-PD"):
        basis = (prov.get("license_basis") or "").lower()
        if "government" not in basis and "17 u.s.c" not in basis:
            return False, "us_gov_basis_missing"
    return True, ""


def verify_t0053(private_root: Path) -> dict:
    reservoir = load_reservoir(private_root / "reservoir/reservoir.jsonl")
    manifest = {row["doc_id"]: row for row in load_jsonl_gzip(private_root / "manifest.jsonl.gz")}
    closure = json.loads((private_root / "closure/closure.json").read_text())
    mismatches = Counter()
    eligible, excluded = [], []
    by_split = defaultdict(lambda: {"documents": 0, "bytes": 0})
    by_cell = defaultdict(lambda: {"documents": 0, "bytes": 0})
    by_source = defaultdict(lambda: {"documents": 0, "bytes": 0})
    content_splits = defaultdict(set)
    normalized_splits = defaultdict(set)
    component_splits = defaultdict(set)
    for record in reservoir:
        doc_id = record["doc_id"]
        prov = record["provenance"]
        row = manifest.get(doc_id)
        text = record["text"]
        encoded = text.encode("utf-8")
        if row is None:
            mismatches["manifest_missing"] += 1
            excluded.append({"doc_id": doc_id, "reason": "manifest_missing"})
            continue
        fields = {
            "source_id": record["source_id"], "component_id": record["component_id"],
            "group_id": record["group_id"], "source_revision": prov["source_revision"],
            "record_id": prov["record_id"], "item_sha256": prov["item_sha256"],
            "content_sha256": record["content_sha256"], "license_id": record["license_id"],
            "license_url": prov["license_url"],
            "license_evidence_sha256": record["license_evidence_sha256"],
            "attribution": record["attribution"], "language": record["language"],
            "domain": record["domain"], "subdomain": record["subdomain"],
            "genre": record["genre"], "split": record["split"],
            "bytes": len(encoded),
        }
        bad = [key for key, value in fields.items() if row.get(key) != value]
        if bad:
            mismatches["manifest_field:" + ",".join(sorted(bad))] += 1
            excluded.append({"doc_id": doc_id, "reason": "manifest_field_mismatch"})
            continue
        if sha(encoded) != record["content_sha256"] or len(encoded) != row["bytes"]:
            mismatches["content_hash"] += 1
            excluded.append({"doc_id": doc_id, "reason": "content_hash_mismatch"})
            continue
        ok, reason = _license_ok(record)
        if not ok:
            mismatches[reason] += 1
            excluded.append({"doc_id": doc_id, "reason": reason})
            continue
        eligible.append(record)
        by_split[record["split"]]["documents"] += 1
        by_split[record["split"]]["bytes"] += len(encoded)
        by_cell[f"{record['language']}|{record['domain']}|{record['split']}"]["documents"] += 1
        by_cell[f"{record['language']}|{record['domain']}|{record['split']}"]["bytes"] += len(encoded)
        by_source[record["source_id"]]["documents"] += 1
        by_source[record["source_id"]]["bytes"] += len(encoded)
        content_splits[record["content_sha256"]].add(record["split"])
        normalized_splits[sha_text(re.sub(r"\W+", "", text.casefold()))].add(record["split"])
        component_splits[record["component_id"]].add(record["split"])
    leaks = {
        "content_hash_cross_split": {key: sorted(value) for key, value in content_splits.items()
                                     if len(value) > 1},
        "normalized_hash_cross_split": {key: sorted(value) for key, value in normalized_splits.items()
                                        if len(value) > 1},
        "component_cross_split": {key: sorted(value) for key, value in component_splits.items()
                                  if len(value) > 1},
    }
    source_disjoint = {}
    for source in ("cpython-docs", "tldr"):
        rows = [r for r in eligible if r["source_id"] == source]
        source_disjoint[source] = {
            "splits": dict(Counter(r["split"] for r in rows)),
            "note": ("single source; a source-disjoint alternative would remove this "
                     "domain from the other splits, so no resplit is performed"),
        }
    report = {
        "schema": "splot-T0055-eligibility-v1",
        "reservoir_documents": len(reservoir),
        "eligible_documents": len(eligible),
        "excluded_documents": len(excluded),
        "manifests_verified": len(manifest),
        "closure_status": closure.get("status"),
        "closure_sources": sorted(closure.get("sources", {})),
        "mismatches": dict(mismatches),
        "excluded": excluded[:100],
        "by_split": dict(sorted(by_split.items())),
        "by_source": dict(sorted(by_source.items())),
        "by_cell": dict(sorted(by_cell.items())),
        "leakage": leaks,
        "source_disjoint_diagnostic": source_disjoint,
        "test_metadata_only": True,
        "eligible_doc_ids_sha256": sha_text("\n".join(sorted(r["doc_id"] for r in eligible))),
        "status": ("passed" if not mismatches and not any(leaks.values())
                   and closure.get("status") == "passed" else "blocked"),
    }
    return {"records": eligible, "report": report}


# --------------------------------------------------------------------------- #
# Deterministic UTF-8 windows
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Window:
    doc_id: str
    cell: str
    split: str
    offset: int
    raw_bytes: int
    sha256: str
    text: str


def utf8_slice(data: bytes, start: int, size: int) -> tuple[int, int] | None:
    if start >= len(data):
        return None
    while start < len(data) and (data[start] & 0xC0) == 0x80:
        start += 1
    end = min(len(data), start + size)
    if end < len(data):
        while end > start and (data[end] & 0xC0) == 0x80:
            end -= 1
    if end <= start:
        return None
    try:
        data[start:end].decode("utf-8")
    except UnicodeDecodeError:
        return None
    return start, end


def _cell_size(cell: str, docs: list[dict], tokenizers: dict, sizes=(512,)) -> int:
    samples = []
    for record in docs[:3]:
        data = record["text"].encode("utf-8")
        for start in (0, max(0, len(data) // 2)):
            span = utf8_slice(data, start, 2048)
            if span:
                samples.append(data[span[0]:span[1]].decode("utf-8"))
    if not samples:
        return 512
    for size in sizes:
        ok = True
        for sample in samples:
            data = sample.encode("utf-8")
            span = utf8_slice(data, 0, size)
            if not span:
                ok = False
                break
            text = data[span[0]:span[1]].decode("utf-8")
            for tokenizer in tokenizers.values():
                if len(tokenizer.encode(text, add_special_tokens=False).ids) > SEQUENCE - 2:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return size
    return 512


def _quota(total: int, weights: dict[str, int], minimum: int = 1) -> dict[str, int]:
    if not weights:
        return {}
    keys = sorted(weights)
    sum_weight = sum(weights.values())
    quotas = {key: max(minimum, int(round(total * weights[key] / sum_weight))) for key in keys}
    while sum(quotas.values()) > total:
        key = max(keys, key=lambda value: (quotas[value], value))
        if quotas[key] <= minimum:
            break
        quotas[key] -= 1
    while sum(quotas.values()) < total:
        key = max(keys, key=lambda value: (weights[value], value))
        quotas[key] += 1
    return quotas


def build_windows(records: list[dict], tokenizers: dict, *,
                  train_windows: int = 256, validation_windows: int = 512) -> tuple[dict, dict]:
    result = {"train": [], "validation": []}
    report = {"cells": {}, "sizes": {}, "quotas": {}, "raw_bytes": {}, "documents": {}}
    for split, target in (("train", train_windows), ("validation", validation_windows)):
        rows = [r for r in records if r["split"] == split]
        cells = defaultdict(list)
        for record in rows:
            cells[f"{record['language']}|{record['domain']}"].append(record)
        for cell in cells:
            cells[cell].sort(key=lambda r: sha_text("t0055|" + r["doc_id"]))
        weights = {cell: sum(len(r["text"].encode()) for r in docs)
                   for cell, docs in cells.items()}
        quotas = _quota(target, weights)
        for cell in sorted(cells):
            docs = cells[cell]
            size = _cell_size(cell, docs, tokenizers)
            report["sizes"][cell] = size
            report["quotas"][f"{split}|{cell}"] = quotas[cell]
            windows = []
            for record in docs:
                data = record["text"].encode("utf-8")
                offset = 0
                while offset < len(data) and len(windows) < quotas[cell]:
                    span = utf8_slice(data, offset, size)
                    if span is None:
                        break
                    start, end = span
                    text = data[start:end].decode("utf-8")
                    if len(text.strip()) == 0:
                        offset = end
                        continue
                    windows.append(Window(record["doc_id"], cell, split, start,
                                          end - start, sha(data[start:end]), text))
                    offset = end
            result[split].extend(windows)
            report["cells"][f"{split}|{cell}"] = len(windows)
        result[split].sort(key=lambda w: (w.cell, w.doc_id, w.offset))
        report["raw_bytes"][split] = sum(w.raw_bytes for w in result[split])
        report["documents"][split] = len({w.doc_id for w in result[split]})
    report["train_windows"] = len(result["train"])
    report["validation_windows"] = len(result["validation"])
    report["by_language"] = {}
    for split in ("train", "validation"):
        by = defaultdict(int)
        for window in result[split]:
            by[window.cell.split("|")[0]] += window.raw_bytes
        report["by_language"][split] = dict(sorted(by.items()))
    return result, report


def encode_window(window: Window, tokenizer, document_index: int) -> dict:
    ids = tokenizer.encode(window.text, add_special_tokens=False).ids
    if len(ids) + 2 > SEQUENCE:
        raise ValueError(f"window {window.sha256} exceeds {SEQUENCE} tokens")
    sequence = [BOS] + ids + [EOS]
    length = len(sequence)
    input_ids = sequence + [PAD] * (SEQUENCE - length)
    labels = [-100] * SEQUENCE
    for index in range(length - 1):
        labels[index] = sequence[index + 1]
    return {
        "input_ids": input_ids,
        "document_ids": [document_index] * length + [-1] * (SEQUENCE - length),
        "position_ids": list(range(length)) + [0] * (SEQUENCE - length),
        "valid": [True] * length + [False] * (SEQUENCE - length),
        "labels": {1: labels, 2: [-100] * SEQUENCE},
        "window": window,
    }


def build_blocks(windows: list[Window], tokenizer) -> list[dict]:
    return [encode_window(window, tokenizer, index) for index, window in enumerate(windows)]


def tokenizer_fingerprint(tokenizer) -> dict:
    vocab = tokenizer.get_vocab()
    specials = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    return {"vocab_size": tokenizer.get_vocab_size(),
            "specials": specials,
            "vocab_sha256": sha_text("\n".join(f"{token}\t{index}" for token, index in
                                               sorted(vocab.items())))}
