"""T0067 offset-specific byte accounting. Standard library only.

The target of label position ``p`` for offset ``k`` is ``p+k``.  A label is
counted only when that target exists, is valid, is in the same document, has a
consecutive position and its token ID equals the stored label.  Content bytes are
taken from the *target* token (never the source position).  EOS/control targets
are separate from content and ordinary NLL/accuracy; nothing is double counted.
"""
from __future__ import annotations

import math

IGNORE = -100
EOS = 2
SPECIAL_IDS = frozenset(range(8))
CATEGORIES = ("content", "eos", "special", "invalid")
INVALID_REASONS = ("truncated", "padding", "cross_document", "nonconsecutive",
                   "token_mismatch", "zero_byte_content")


def _is_int_list(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(item) is int for item in value))


def validate_block(block, length=None):
    if not isinstance(block, dict):
        raise ValueError("block must be a dict")
    if length is None:
        length = len(block.get("input_ids", []))
    if length <= 0:
        raise ValueError("block length must be positive")
    for key in ("input_ids", "document_ids", "position_ids",
                "token_byte_lengths"):
        if not _is_int_list(block.get(key), length):
            raise ValueError(f"block {key} must be {length} integers")
    for key in ("valid", "control_mask"):
        if (not isinstance(block.get(key), list) or len(block[key]) != length
                or any(type(item) is not bool for item in block[key])):
            raise ValueError(f"block {key} must be {length} booleans")
    labels = block.get("labels")
    if not isinstance(labels, dict) or set(labels) != {1, 2}:
        raise ValueError("block labels must contain offsets 1 and 2")
    for offset in (1, 2):
        if not _is_int_list(labels[offset], length):
            raise ValueError(f"labels[{offset}] must be {length} integers")


def classify_target(block, position, offset):
    """Classify one stored label; returns (category, target_index, bytes, reason)."""
    labels = block["labels"][offset]
    label = labels[position]
    if label == IGNORE:
        return None, None, 0, "ignored"
    target = position + offset
    length = len(block["input_ids"])
    if target >= length:
        return "invalid", target, 0, "truncated"
    if not block["valid"][target]:
        return "invalid", target, 0, "padding"
    if block["document_ids"][target] != block["document_ids"][position]:
        return "invalid", target, 0, "cross_document"
    if block["position_ids"][target] != block["position_ids"][position] + offset:
        return "invalid", target, 0, "nonconsecutive"
    if block["input_ids"][target] != label:
        return "invalid", target, 0, "token_mismatch"
    token = block["input_ids"][target]
    if block["control_mask"][target]:
        return ("eos" if token == EOS else "special"), target, 0, None
    if token in SPECIAL_IDS:
        return "special", target, 0, None
    size = block["token_byte_lengths"][target]
    if size <= 0:
        return "invalid", target, 0, "zero_byte_content"
    return "content", target, size, None


def account_block(block, offsets=(1, 2), length=None):
    if length is None:
        length = len(block.get("input_ids", []))
    validate_block(block, length)
    result = {}
    for offset in offsets:
        if offset not in (1, 2):
            raise ValueError("only offsets 1 and 2 are defined")
        item = {"offset": offset, "labels": 0, "content_labels": 0,
                "eos_labels": 0, "special_labels": 0, "invalid_labels": 0,
                "content_bytes": 0, "invalid_reasons": {}, "targets": []}
        for position, label in enumerate(block["labels"][offset]):
            if label == IGNORE:
                continue
            category, target, size, reason = classify_target(block, position, offset)
            if category is None:
                continue
            item["labels"] += 1
            item["targets"].append({"position": position, "target": target,
                                    "category": category, "bytes": size})
            if category == "content":
                item["content_labels"] += 1
                item["content_bytes"] += size
            elif category == "eos":
                item["eos_labels"] += 1
            elif category == "special":
                item["special_labels"] += 1
            else:
                item["invalid_labels"] += 1
                item["invalid_reasons"][reason] = item["invalid_reasons"].get(reason, 0) + 1
        if item["labels"] != (item["content_labels"] + item["eos_labels"]
                              + item["special_labels"] + item["invalid_labels"]):
            raise AssertionError("label categories do not partition labels")
        result[offset] = item
    return result


def content_bpb(nll_sum, content_bytes):
    if content_bytes is None or content_bytes <= 0:
        return None
    if not isinstance(nll_sum, (int, float)) or not math.isfinite(nll_sum):
        raise ValueError("nll_sum must be finite")
    return nll_sum / (math.log(2.0) * content_bytes)


def account_nll(block, offset, nll_row, correct_row=None, length=None):
    if length is None:
        length = len(block.get("input_ids", []))
    """Account one model output row for one offset, including content-only BPB."""
    if not isinstance(nll_row, list) or len(nll_row) != length:
        raise ValueError("nll_row must match sequence length")
    if correct_row is not None and (not isinstance(correct_row, list)
                                    or len(correct_row) != length):
        raise ValueError("correct_row must match sequence length")
    base = account_block(block, offsets=(offset,), length=length)[offset]
    sums = {category: 0.0 for category in CATEGORIES}
    correct = {category: 0 for category in CATEGORIES}
    counts = {category: 0 for category in CATEGORIES}
    for target in base["targets"]:
        category = target["category"]
        value = nll_row[target["position"]]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("nonfinite NLL")
        sums[category] += float(value)
        counts[category] += 1
        if correct_row is not None and correct_row[target["position"]]:
            correct[category] += 1
    def ratio(value, count):
        return value / count if count else None
    def accuracy(value, count):
        return value / count if count else None
    return {
        "offset": offset, "labels": base["labels"],
        "ordinary_labels": base["labels"], "ordinary_nll": ratio(sums["content"] + sums["eos"] + sums["special"], base["labels"] - base["invalid_labels"]),
        "ordinary_accuracy": accuracy(correct["content"] + correct["eos"] + correct["special"], base["labels"] - base["invalid_labels"]),
        "content_labels": base["content_labels"], "content_nll": ratio(sums["content"], base["content_labels"]),
        "content_accuracy": accuracy(correct["content"], base["content_labels"]),
        "content_bytes": base["content_bytes"],
        "content_bpb": content_bpb(sums["content"], base["content_bytes"]),
        "eos_labels": base["eos_labels"], "eos_nll": ratio(sums["eos"], base["eos_labels"]),
        "eos_accuracy": accuracy(correct["eos"], base["eos_labels"]),
        "special_labels": base["special_labels"],
        "special_nll": ratio(sums["special"], base["special_labels"]),
        "invalid_labels": base["invalid_labels"],
        "invalid_reasons": dict(base["invalid_reasons"]),
    }


def aggregate(per_block, offsets=(1, 2)):
    """Aggregate account_nll results; null ratios/BPB for zero denominators."""
    result = {}
    for offset in offsets:
        rows = [row[offset] for row in per_block]
        def total(key):
            return sum(row[key] for row in rows)
        labels = total("labels")
        valid_labels = sum(row["labels"] - row["invalid_labels"] for row in rows)
        content_labels = total("content_labels")
        eos_labels = total("eos_labels")
        content_bytes = total("content_bytes")
        content_nll_sum = sum((row["content_nll"] or 0) * row["content_labels"] for row in rows)
        eos_nll_sum = sum((row["eos_nll"] or 0) * row["eos_labels"] for row in rows)
        ordinary_nll_sum = sum((row["ordinary_nll"] or 0)
                               * (row["labels"] - row["invalid_labels"]) for row in rows)
        correct_content = sum((row["content_accuracy"] or 0) * row["content_labels"] for row in rows)
        correct_eos = sum((row["eos_accuracy"] or 0) * row["eos_labels"] for row in rows)
        result[offset] = {
            "labels": labels, "valid_labels": valid_labels,
            "content_labels": content_labels, "eos_labels": eos_labels,
            "content_bytes": content_bytes,
            "ordinary_nll": ordinary_nll_sum / valid_labels if valid_labels else None,
            "content_nll": content_nll_sum / content_labels if content_labels else None,
            "content_bpb": content_bpb(content_nll_sum, content_bytes),
            "content_accuracy": correct_content / content_labels if content_labels else None,
            "eos_nll": eos_nll_sum / eos_labels if eos_labels else None,
            "eos_accuracy": correct_eos / eos_labels if eos_labels else None,
        }
    return result
