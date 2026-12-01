"""T0069 strict offset accounting. Standard library only.

Unlike the T0067 prototype, this module fails closed on invalid source or target
semantics, unexpected ignored labels, control-mask/special-ID inconsistency and
negative/nonfinite NLL.  It never counts an invalid label as ordinary, and it
returns ``None`` (not zero) when correctness or a denominator is unavailable.
"""
from __future__ import annotations

import math

IGNORE = -100
EOS = 2
CATEGORIES = ("content", "control", "eos", "invalid")
INVALID_REASONS = ("source_invalid", "source_cross_document",
                   "source_nonconsecutive", "truncated", "target_padding",
                   "cross_document", "nonconsecutive", "token_mismatch",
                   "control_token_not_special", "special_token_not_control",
                   "zero_byte_content", "negative_byte_content")


class AccountingError(ValueError):
    pass


def _int_list(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(item) is int for item in value))


def _bool_list(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(item) is bool for item in value))


def validate_block(block, length=None, special_ids=None):
    if not isinstance(block, dict):
        raise AccountingError("block must be an object")
    if length is None:
        length = len(block.get("input_ids", []))
    if length <= 0:
        raise AccountingError("block length must be positive")
    for key in ("input_ids", "document_ids", "position_ids",
                "token_byte_lengths"):
        if not _int_list(block.get(key), length):
            raise AccountingError(f"{key} must be {length} integers")
    for key in ("valid", "control_mask"):
        if not _bool_list(block.get(key), length):
            raise AccountingError(f"{key} must be {length} booleans")
    labels = block.get("labels")
    if not isinstance(labels, dict) or set(labels) != {1, 2}:
        raise AccountingError("labels must contain offsets 1 and 2")
    for offset in (1, 2):
        if not _int_list(labels[offset], length):
            raise AccountingError(f"labels[{offset}] must be {length} integers")
    if special_ids is not None:
        if not isinstance(special_ids, (set, frozenset)) or not all(
                type(item) is int and item >= 0 for item in special_ids):
            raise AccountingError("special_ids must be nonnegative integer tokens")
    if any(size < 0 for size in block["token_byte_lengths"]):
        raise AccountingError("negative byte length")


def _source_ok(block, position, offset):
    for step in range(offset + 1):
        index = position + step
        if index >= len(block["input_ids"]):
            return False, "truncated"
        if not block["valid"][index]:
            return False, "source_invalid"
        if block["document_ids"][index] != block["document_ids"][position]:
            return False, "source_cross_document"
        if block["position_ids"][index] != block["position_ids"][position] + step:
            return False, "source_nonconsecutive"
    return True, None


def classify_label(block, position, offset, *, special_ids, eos_id=EOS):
    """Return (category, target, bytes, reason, ignored_expected)."""
    label = block["labels"][offset][position]
    target = position + offset
    if label == IGNORE:
        ok, _ = _source_ok(block, position, offset)
        if target >= len(block["input_ids"]):
            return None, target, 0, "truncated", True
        if not block["valid"][target]:
            return None, target, 0, "target_padding", True
        if block["document_ids"][target] != block["document_ids"][position]:
            return None, target, 0, "cross_document", True
        if block["position_ids"][target] != block["position_ids"][position] + offset:
            return None, target, 0, "nonconsecutive", True
        if not ok:
            return None, target, 0, "source_invalid", True
        # A valid contiguous target must have a label; IGNORE is not an
        # expected omission here and is fatal in strict accounting.
        return None, target, 0, "unexpected_ignored", False
    ok, reason = _source_ok(block, position, offset)
    if not ok:
        return "invalid", target, 0, reason, False
    if not block["valid"][target]:
        return "invalid", target, 0, "target_padding", False
    if block["document_ids"][target] != block["document_ids"][position]:
        return "invalid", target, 0, "cross_document", False
    if block["position_ids"][target] != block["position_ids"][position] + offset:
        return "invalid", target, 0, "nonconsecutive", False
    if block["input_ids"][target] != label:
        return "invalid", target, 0, "token_mismatch", False
    token = block["input_ids"][target]
    control = block["control_mask"][target]
    if control and token not in special_ids:
        return "invalid", target, 0, "control_token_not_special", False
    if not control and token in special_ids:
        return "invalid", target, 0, "special_token_not_control", False
    if control:
        return ("eos" if token == eos_id else "control"), target, 0, None, False
    size = block["token_byte_lengths"][target]
    if size < 0:
        return "invalid", target, 0, "negative_byte_content", False
    if size == 0:
        return "invalid", target, 0, "zero_byte_content", False
    return "content", target, size, None, False


def account_block(block, offsets=(1, 2), length=None, *, special_ids,
                  eos_id=EOS, strict=True):
    if length is None:
        length = len(block.get("input_ids", []))
    validate_block(block, length, special_ids)
    result = {}
    for offset in offsets:
        if offset not in (1, 2):
            raise AccountingError("only offsets 1 and 2 are defined")
        item = {"offset": offset, "stored_labels": 0, "ordinary_labels": 0,
                "content_labels": 0, "control_labels": 0, "eos_labels": 0,
                "invalid_labels": 0, "expected_ignored": 0,
                "unexpected_ignored": 0, "content_bytes": 0,
                "invalid_reasons": {}, "targets": []}
        for position, label in enumerate(block["labels"][offset]):
            if label == IGNORE:
                category, target, size, reason, expected = classify_label(
                    block, position, offset, special_ids=special_ids, eos_id=eos_id)
                if expected:
                    item["expected_ignored"] += 1
                else:
                    item["unexpected_ignored"] += 1
                    item["invalid_reasons"][reason] = item["invalid_reasons"].get(reason, 0) + 1
                continue
            category, target, size, reason, _ = classify_label(
                block, position, offset, special_ids=special_ids, eos_id=eos_id)
            item["stored_labels"] += 1
            item["targets"].append({"position": position, "target": target,
                                    "category": category, "bytes": size})
            if category == "content":
                item["content_labels"] += 1
                item["content_bytes"] += size
                item["ordinary_labels"] += 1
            elif category == "eos":
                item["eos_labels"] += 1
                item["ordinary_labels"] += 1
            elif category == "control":
                item["control_labels"] += 1
                item["ordinary_labels"] += 1
            else:
                item["invalid_labels"] += 1
                item["invalid_reasons"][reason] = item["invalid_reasons"].get(reason, 0) + 1
        if item["ordinary_labels"] != (item["content_labels"] + item["control_labels"] + item["eos_labels"]):
            raise AssertionError("ordinary categories do not partition")
        if strict and (item["invalid_labels"] or item["unexpected_ignored"]):
            raise AccountingError(f"offset {offset} has invalid labels: {item['invalid_reasons']}")
        result[offset] = item
    return result


def content_bpb(nll_sum, content_bytes):
    if content_bytes is None or content_bytes <= 0:
        return None
    if not isinstance(nll_sum, (int, float)) or not math.isfinite(nll_sum) or nll_sum < 0:
        raise AccountingError("NLL must be finite and nonnegative")
    return nll_sum / (math.log(2.0) * content_bytes)


def account_nll(block, offset, nll_row, correct_row=None, *, length=None,
                special_ids, eos_id=EOS, strict=True):
    if length is None:
        length = len(block.get("input_ids", []))
    if not isinstance(nll_row, list) or len(nll_row) != length:
        raise AccountingError("nll_row length mismatch")
    if correct_row is not None and (not isinstance(correct_row, list)
                                    or len(correct_row) != length):
        raise AccountingError("correct_row length mismatch")
    base = account_block(block, offsets=(offset,), length=length,
                         special_ids=special_ids, eos_id=eos_id,
                         strict=strict)[offset]
    sums = {category: 0.0 for category in ("content", "control", "eos")}
    correct = {category: 0 for category in ("content", "control", "eos")}
    counts = {category: 0 for category in ("content", "control", "eos")}
    for target in base["targets"]:
        category = target["category"]
        if category == "invalid":
            raise AccountingError("invalid label in NLL accounting")
        value = nll_row[target["position"]]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise AccountingError("NLL must be finite and nonnegative")
        sums[category] += float(value)
        counts[category] += 1
        if correct_row is not None and correct_row[target["position"]] is True:
            correct[category] += 1
    def ratio(value, count):
        return value / count if count else None
    def accuracy(value, count):
        return value / count if (correct_row is not None and count) else None
    ordinary_nll = sum(sums.values())
    ordinary_correct = sum(correct.values())
    return {
        "offset": offset, "stored_labels": base["stored_labels"],
        "ordinary_labels": base["ordinary_labels"],
        "ordinary_nll": ratio(ordinary_nll, base["ordinary_labels"]),
        "ordinary_accuracy": accuracy(ordinary_correct, base["ordinary_labels"]),
        "content_labels": base["content_labels"],
        "content_nll": ratio(sums["content"], base["content_labels"]),
        "content_accuracy": accuracy(correct["content"], base["content_labels"]),
        "content_bytes": base["content_bytes"],
        "content_bpb": content_bpb(sums["content"], base["content_bytes"]),
        "control_labels": base["control_labels"],
        "control_nll": ratio(sums["control"], base["control_labels"]),
        "control_accuracy": accuracy(correct["control"], base["control_labels"]),
        "eos_labels": base["eos_labels"],
        "eos_nll": ratio(sums["eos"], base["eos_labels"]),
        "eos_accuracy": accuracy(correct["eos"], base["eos_labels"]),
        "invalid_labels": base["invalid_labels"],
        "unexpected_ignored": base["unexpected_ignored"],
        "expected_ignored": base["expected_ignored"],
        "invalid_reasons": dict(base["invalid_reasons"]),
    }


def aggregate(per_block, offsets=(1, 2)):
    """Aggregate exact sums/counts per offset and optional depth."""
    groups = {}
    for row in per_block:
        for offset in offsets:
            key = (offset, row[offset].get("depth", 1))
            groups.setdefault(key, []).append(row[offset])
    result = {}
    for (offset, depth), rows in sorted(groups.items()):
        def total(key):
            return sum(row[key] for row in rows)
        def weighted(value_key, count_key):
            return sum((row[value_key] or 0) * row[count_key] for row in rows)
        ordinary_labels = total("ordinary_labels")
        content_labels = total("content_labels")
        control_labels = total("control_labels")
        eos_labels = total("eos_labels")
        content_bytes = total("content_bytes")
        ordinary_nll = weighted("ordinary_nll", "ordinary_labels")
        content_nll = weighted("content_nll", "content_labels")
        control_nll = weighted("control_nll", "control_labels")
        eos_nll = weighted("eos_nll", "eos_labels")
        ordinary_accuracy = (None if any(row["ordinary_accuracy"] is None for row in rows)
                             else weighted("ordinary_accuracy", "ordinary_labels") / ordinary_labels
                             if ordinary_labels else None)
        content_accuracy = (None if any(row["content_accuracy"] is None for row in rows)
                            else weighted("content_accuracy", "content_labels") / content_labels
                            if content_labels else None)
        eos_accuracy = (None if any(row["eos_accuracy"] is None for row in rows)
                        else weighted("eos_accuracy", "eos_labels") / eos_labels
                        if eos_labels else None)
        control_accuracy = (None if any(row["control_accuracy"] is None for row in rows)
                            else weighted("control_accuracy", "control_labels") / control_labels
                            if control_labels else None)
        result[(offset, depth)] = {
            "offset": offset, "depth": depth,
            "stored_labels": total("stored_labels"),
            "ordinary_labels": ordinary_labels,
            "ordinary_nll": ordinary_nll / ordinary_labels if ordinary_labels else None,
            "ordinary_accuracy": ordinary_accuracy,
            "content_labels": content_labels,
            "content_nll": content_nll / content_labels if content_labels else None,
            "content_accuracy": content_accuracy,
            "content_bytes": content_bytes,
            "content_bpb": content_bpb(content_nll, content_bytes),
            "control_labels": control_labels,
            "control_nll": control_nll / control_labels if control_labels else None,
            "control_accuracy": control_accuracy,
            "eos_labels": eos_labels,
            "eos_nll": eos_nll / eos_labels if eos_labels else None,
            "eos_accuracy": eos_accuracy,
            "invalid_labels": total("invalid_labels"),
            "unexpected_ignored": total("unexpected_ignored"),
            "expected_ignored": total("expected_ignored"),
        }
    return result
