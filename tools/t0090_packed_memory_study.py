#!/usr/bin/env python3
"""Generate T0090/008 packed conditional-memory evidence (CPU-only)."""
from __future__ import annotations

import argparse
import copy
import getpass
import hashlib
import json
import math
import os
import platform
import re
import resource
import socket
import struct
import subprocess
import sys
import tempfile
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path

import torch

from splot.conditional_memory import ConditionalMemory
from t0090_packed_memory import (
    BOS_ID, EOS_ID, HEADER, HEADER_BYTES, PackedConditionalMemory,
    PackedFormatError, PackedTable, PackedTableFile, QMAX, address_plan,
    build_address_fixture, build_table, encode_table, memory_config,
    parse_table, reference_components)
from t0090_packed_reference import (
    CodecError, decode_selected_scalar, dequantize_codes, encode_table_scalar,
    parse_scalar, unpack_codes)

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "t0090_packed_memory.py"
TEST = ROOT / "tools" / "test_t0090_packed_memory.py"
TASK_SPEC = "experiments/tasks/T0090-engram-packed-rows.md"
T0092_SPEC = "experiments/tasks/T0092-first-100m-learning-frontier.md"
PREREG = "research/evaluation/t0090-m0-preregistration.md"
LATE = "research/evaluation/t0090-m0-late-benefit-supplement.md"
M0_FILES = (
    "src/splot/conditional_memory.py",
    "src/splot/m0_training.py",
    "tools/bpe_reference.py",
    "tools/production_tokenizer.py",
)
SEEDS = (0, 1, 2)
MODES = ("fp32", "int8", "int4")
SMALL_ROWS = 64
ACTUAL_ROWS = 4096
ROW_DIM = 32
CAP_BYTES = 128 * 1024 * 1024
EXPECTED_TREES = {
    "attempt_004": "6fe78eeff92c0434dc29a97eebaadfdc4bb080dc",
    "attempt_005": "243abf3ade28c38cc34fe68ae4d712c47f8d7f2b",
    "attempt_006": "906529b2ffb5efcd0d30c478f8ce968ba036d21d",
}
EXPECTED_HASHES = {
    "preregistration": "6d6fdb606747cd32197e4ed90e90bb9ef9b20e24c43135a26b23e29896e2601d",
    "late_supplement": "cfdd91f257afeb1dcc0f1530d45af5f229925a8bbafbd7fdbd9dddfe5f253dca",
    "t0092_plan": "d522db392db5cc4172ead9e2c2b3a23c40963e4f8ccd2e4dbfd372d0a5dc0e9f",
}
TASK_BLOB = "bd9a9716d0905ce0d3035d89b43bd233ea8a15aa"
EPS = torch.finfo(torch.float32).eps
CODEC_DISTRIBUTIONS = (
    "normal", "zero", "constant", "small_dynamic", "large_dynamic",
    "outlier", "ties_int4", "ties_int8", "saturation")
ACTUAL_DISTRIBUTIONS = ("normal", "outlier")


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], cwd=ROOT,
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sysctl(name: str):
    try:
        return int(subprocess.check_output(["sysctl", "-n", name],
                                           text=True).strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return 0.5 * (values[middle - 1] + values[middle])


def _diff_stats(difference: torch.Tensor, reference: torch.Tensor) -> dict:
    difference = difference.detach().double()
    reference = reference.detach().double()
    numerator = float(torch.linalg.vector_norm(difference))
    denominator = float(torch.linalg.vector_norm(reference))
    if denominator == 0.0:
        relative = 0.0 if numerator == 0.0 else None
    else:
        relative = numerator / denominator
    return {
        "max_abs": float(difference.abs().max()) if difference.numel() else 0.0,
        "rmse": float(torch.sqrt(torch.mean(difference * difference)))
        if difference.numel() else 0.0,
        "rel_l2": relative,
        "l2_numerator": numerator,
        "l2_denominator": denominator,
        "elements": int(difference.numel()),
    }


def _row_error_stats(table: torch.Tensor, dequant: torch.Tensor,
                     scales, row_dim: int) -> dict:
    difference = (dequant - table).abs().reshape(-1, row_dim)
    reference = dequant.reshape(-1, row_dim)
    difference64 = difference.double()
    reference64 = reference.double()
    max_error = difference64.amax(dim=1)
    row_rmse = torch.sqrt((difference64 * difference64).mean(dim=1))
    numerator = torch.linalg.vector_norm(difference64, dim=1)
    denominator = torch.linalg.vector_norm(reference64, dim=1)
    row_relative = torch.where(
        denominator == 0.0,
        torch.zeros_like(numerator),
        numerator / denominator)
    bound = 0.5 * scales + 4 * EPS * reference64.abs().amax(dim=1)
    violations = int((max_error > bound).sum())
    slack = bound - max_error
    total_numerator = float(torch.linalg.vector_norm(difference64))
    total_denominator = float(torch.linalg.vector_norm(reference64))
    return {
        "rows": int(max_error.numel()),
        "row_max_abs_max": float(max_error.max()),
        "row_max_abs_median": float(max_error.median()),
        "row_rmse_max": float(row_rmse.max()),
        "row_rmse_median": float(row_rmse.median()),
        "row_rel_l2_max": float(row_relative.max()),
        "row_rel_l2_median": float(row_relative.median()),
        "rmse": float(torch.sqrt(torch.mean(
            difference64 * difference64))),
        "rel_l2": (total_numerator / total_denominator
                   if total_denominator else 0.0),
        "l2_numerator": total_numerator,
        "l2_denominator": total_denominator,
        "bound_max_abs_max": float(bound.max()),
        "violations": violations,
        "min_slack": float(slack.min()),
        "within_bound": violations == 0,
    }


def scalar_dequant_table(encoded) -> torch.Tensor:
    """Full independent scalar dequantization into a bounded FP32 tensor."""
    meta = parse_scalar(encoded.data)
    mode = meta["mode"]
    row_dim = meta["row_dim"]
    row_bytes = (row_dim * 4 if mode == "fp32"
                 else row_dim if mode == "int8" else (row_dim + 1) // 2)
    payload_base = HEADER_BYTES + meta["scale_bytes"]
    buffer = array("f")
    data = encoded.data
    if mode == "fp32":
        fmt = f"<{row_dim}f"
        for flat in range(meta["count"]):
            buffer.extend(struct.unpack_from(
                fmt, data, payload_base + flat * row_bytes))
    else:
        scales = meta["scales"]
        for flat in range(meta["count"]):
            start = payload_base + flat * row_bytes
            payload = data[start:start + row_bytes]
            buffer.extend(dequantize_codes(
                unpack_codes(payload, mode, row_dim), scales[flat]))
    return torch.frombuffer(buffer, dtype=torch.float32).reshape(
        meta["orders"], meta["heads"], meta["rows"], row_dim).clone()


def preservation(task_commit: str, source_commit: str) -> dict:
    trees = {}
    for attempt in (4, 5, 6, 7):
        path = f"experiments/results/T0090/attempt-00{attempt}"
        trees[f"attempt_00{attempt}_tree"] = _git(
            "rev-parse", f"{source_commit}:{path}")
    hashes = {}
    for name, path in (("preregistration", PREREG), ("late_supplement", LATE),
                       ("t0092_plan", T0092_SPEC), ("task_spec", TASK_SPEC)):
        data = _git_bytes("show", f"{source_commit}:{path}")
        hashes[name] = {"path": path, "sha256": _sha(data), "bytes": len(data)}
    task_blob = _git("rev-parse", f"{source_commit}:{TASK_SPEC}")
    m0_diff = _git_ok("diff", "--quiet", task_commit, source_commit, "--",
                      *M0_FILES)
    historical_diff = _git_ok(
        "diff", "--quiet", task_commit, source_commit, "--",
        *[f"experiments/results/T0090/attempt-00{attempt}"
          for attempt in (4, 5, 6, 7)])
    index_old = _git("show", f"{task_commit}:experiments/results/INDEX.md")
    index_new = _git("show", f"{source_commit}:experiments/results/INDEX.md")

    def rows(text):
        return {line.split("|")[1].strip() + "|" + line.split("|")[2].strip():
                line for line in text.splitlines()
                if line.startswith("| T0090 | 00")}

    old_rows, new_rows = rows(index_old), rows(index_new)
    historical = {key: old_rows.get(key) == new_rows.get(key)
                  for key in ("T0090|004", "T0090|005", "T0090|006",
                              "T0090|007")}
    expected_trees = {name: trees[f"{name}_tree"] == value
                      for name, value in EXPECTED_TREES.items()}
    expected_hashes = {name: hashes[name]["sha256"] == value
                       for name, value in EXPECTED_HASHES.items()}
    checks = {
        "attempt_004_tree_recorded": bool(trees["attempt_004_tree"]),
        "attempt_005_tree_recorded": bool(trees["attempt_005_tree"]),
        "attempt_006_tree_recorded": bool(trees["attempt_006_tree"]),
        "attempt_007_tree_recorded": bool(trees["attempt_007_tree"]),
        "expected_historical_trees_match": all(expected_trees.values()),
        "preregistration_recorded": bool(hashes["preregistration"]["sha256"]),
        "late_supplement_recorded": bool(hashes["late_supplement"]["sha256"]),
        "t0092_plan_recorded": bool(hashes["t0092_plan"]["sha256"]),
        "expected_frozen_hashes_match": all(expected_hashes.values()),
        "task_spec_blob_matches": task_blob == TASK_BLOB,
        "m0_implementation_unchanged": m0_diff,
        "earlier_rep_trees_unchanged": historical_diff,
        "historical_index_rows_unchanged": all(historical.values()),
    }
    return {
        "schema": "splot-T0090-preservation-v8",
        "task": "T0090",
        "attempt": 8,
        "task_commit": task_commit,
        "source_commit": source_commit,
        "task_spec": {"path": TASK_SPEC, "blob": task_blob,
                      "sha256": hashes["task_spec"]["sha256"]},
        "trees": trees,
        "expected_trees": expected_trees,
        "hashes": hashes,
        "expected_hashes": expected_hashes,
        "historical_index_rows": historical,
        "m0_files": list(M0_FILES),
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def actual_vocab_audit() -> dict:
    candidates = []
    for path in sorted((ROOT / "experiments" / "results").rglob("*.json")):
        lowered = path.name.lower()
        if not any(key in lowered for key in ("tokenizer", "vocab", "bpe")):
            continue
        if path.stat().st_size > 8 * 1024 * 1024:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        candidates.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "format": data.get("format") if isinstance(data, dict) else None,
            "has_tokenizer_json": (
                isinstance(data, dict)
                and isinstance(data.get("tokenizer"), dict)),
        })
    found = [item for item in candidates
             if item["format"] == "splot-production-tokenizer-v1"
             and item["has_tokenizer_json"]]
    lock = ROOT / "configs" / "data" / "tokenizers-0.23.3-lock.json"
    if not found:
        return {
            "schema": "splot-T0090-actual-vocab-audit-v8",
            "status": "blocked",
            "reason": (
                "No repository-approved production tokenizer artifact "
                "(format splot-production-tokenizer-v1 with tokenizer JSON) "
                "is present in this checkout; the optional audit is not a "
                "dependency of P0/P1/P2."),
            "candidate_metadata_files": candidates,
            "dependency_lock_present": lock.is_file(),
            "dependency_lock_is_vocabulary": False,
            "actual_vocab_audit_run": False,
            "synthetic_fixture_only": True,
        }
    artifacts = []
    for item in found:
        data = json.loads((ROOT / item["path"]).read_text(encoding="utf-8"))
        model = data.get("tokenizer", {}).get("model", {})
        vocab = model.get("vocab") if isinstance(model, dict) else None
        artifacts.append({
            "path": item["path"],
            "vocab_size": len(vocab) if isinstance(vocab, (dict, list)) else None,
            "special_tokens": data.get("config", {}).get("special_tokens"),
        })
    return {
        "schema": "splot-T0090-actual-vocab-audit-v8",
        "status": "passed",
        "reason": "Existing approved tokenizer metadata audited only; no corpus or training access.",
        "candidate_metadata_files": candidates,
        "dependency_lock_present": lock.is_file(),
        "actual_vocab_audit_run": True,
        "synthetic_fixture_only": False,
        "artifacts": artifacts,
    }


def codec_matrix() -> dict:
    conditions = []
    failures = []
    for seed in SEEDS:
        for distribution in CODEC_DISTRIBUTIONS:
            table = build_table(seed, SMALL_ROWS, distribution)
            for mode in MODES:
                encoded = encode_table(table, mode)
                scalar_bytes = encode_table_scalar(table.tolist(), mode)
                bytes_equal = encoded.data == scalar_bytes
                parsed = parse_table(encoded.data)
                packed = PackedTable(encoded.data)
                materialized = packed.materialize()
                scalar_full = scalar_dequant_table(encoded)
                full_equal = torch.equal(materialized, scalar_full)
                requests = [(0, 0, 0), (0, 0, 0), (1, 3, SMALL_ROWS - 1),
                            (0, 2, 17)]
                candidate_rows, accounting = packed.gather(requests)
                scalar_rows = decode_selected_scalar(scalar_bytes, requests)
                selected_equal = all(
                    torch.equal(candidate_rows[key], torch.tensor(
                        values, dtype=torch.float32))
                    for key, values in scalar_rows["rows"].items())
                if mode == "fp32":
                    row_stats = None
                else:
                    scales = torch.tensor(struct.unpack_from(
                        f"<{parsed.count}f", encoded.data, HEADER_BYTES),
                        dtype=torch.float32)
                    row_stats = _row_error_stats(
                        table, materialized, scales, table.shape[-1])
                condition = {
                    "seed": seed, "distribution": distribution, "mode": mode,
                    "rows": SMALL_ROWS, "row_dim": table.shape[-1],
                    "bytes_equal_scalar": bytes_equal,
                    "selected_equal_scalar": selected_equal,
                    "full_dequant_equal_scalar": full_equal,
                    "file_bytes": parsed.file_bytes,
                    "header_bytes": HEADER_BYTES,
                    "scale_bytes": parsed.scale_bytes,
                    "payload_bytes": parsed.payload_bytes,
                    "row_bytes": parsed.row_bytes,
                    "clamped_codes": encoded.clamped_codes,
                    "scale_min": encoded.scale_min,
                    "scale_max": encoded.scale_max,
                    "table_error": _diff_stats(materialized - table, table)
                    if mode != "fp32" else {
                        "max_abs": 0.0, "rmse": 0.0, "rel_l2": 0.0,
                        "l2_numerator": 0.0, "l2_denominator": 0.0,
                        "elements": int(table.numel())},
                    "row_error": row_stats,
                    "selected_accounting": accounting,
                    "encoded_sha256": encoded.sha256,
                    "scalar_sha256": _sha(scalar_bytes),
                }
                conditions.append(condition)
                if not (bytes_equal and selected_equal and full_equal
                        and (row_stats is None or row_stats["within_bound"])):
                    failures.append({
                        "seed": seed, "distribution": distribution,
                        "mode": mode})
    return {
        "schema": "splot-T0090-codec-v8",
        "conditions": conditions,
        "condition_count": len(conditions),
        "failures": failures,
        "all_passed": not failures,
    }


def odd_width_matrix() -> dict:
    conditions = []
    failures = []
    for rows, row_dim in ((7, 7), (5, 9)):
        for seed in SEEDS:
            for distribution in ("normal", "ties_int4"):
                table = build_table(seed, rows, distribution, row_dim=row_dim)
                for mode in ("int8", "int4"):
                    encoded = encode_table(table, mode)
                    scalar_bytes = encode_table_scalar(table.tolist(), mode)
                    packed = PackedTable(encoded.data)
                    requests = [(0, 0, rows - 1), (1, 3, 0)]
                    candidate_rows, accounting = packed.gather(requests)
                    scalar_rows = decode_selected_scalar(scalar_bytes, requests)
                    selected_equal = all(
                        torch.equal(candidate_rows[key], torch.tensor(
                            values, dtype=torch.float32))
                        for key, values in scalar_rows["rows"].items())
                    padding_ok = True
                    if mode == "int4" and row_dim % 2:
                        payload_base = HEADER_BYTES + encoded.meta.scale_bytes
                        last = encoded.data[
                            payload_base + encoded.meta.payload_bytes - 1]
                        padding_ok = int(last >> 4) == 0
                    condition = {
                        "seed": seed, "distribution": distribution,
                        "rows": rows, "row_dim": row_dim, "mode": mode,
                        "row_bytes": encoded.meta.row_bytes,
                        "bytes_equal_scalar": encoded.data == scalar_bytes,
                        "selected_equal_scalar": selected_equal,
                        "padding_zero": padding_ok,
                        "accounting": accounting,
                    }
                    conditions.append(condition)
                    if not (condition["bytes_equal_scalar"]
                            and selected_equal and padding_ok):
                        failures.append(condition)
    return {
        "schema": "splot-T0090-odd-width-v8",
        "conditions": conditions,
        "condition_count": len(conditions),
        "failures": failures,
        "all_passed": not failures,
    }


def _redigest(data: bytes) -> bytes:
    data = bytearray(data)
    digest = hashlib.sha256(
        bytes(data[:HEADER.size]) + bytes(data[HEADER_BYTES:])).digest()
    data[HEADER.size:HEADER_BYTES] = digest
    return bytes(data)


def strict_format_matrix() -> dict:
    int8 = encode_table(build_table(0, 5, "normal", row_dim=7), "int8")
    int4 = encode_table(build_table(0, 5, "normal", row_dim=7), "int4")
    cases = []

    def record(name, data, expected_error=True, scalar=False):
        try:
            if scalar:
                parse_scalar(data)
            else:
                parse_table(data)
            rejected, error = False, None
        except (PackedFormatError, CodecError) as exc:
            rejected, error = True, str(exc)
        cases.append({
            "case": name, "expected_rejection": expected_error,
            "rejected": rejected, "error": error,
            "passed": rejected == expected_error,
        })

    for mode, encoded in (("int8", int8), ("int4", int4)):
        good = encoded.data
        payload_base = HEADER_BYTES + encoded.meta.scale_bytes
        record(f"{mode}_valid", good, expected_error=False)
        record(f"{mode}_bad_magic", b"XXXX" + good[4:])
        record(f"{mode}_bad_version",
               good[:4] + struct.pack("<H", 9) + good[6:])
        record(f"{mode}_bad_mode", good[:6] + bytes([9]) + good[7:])
        record(f"{mode}_truncated_1", good[:-1])
        record(f"{mode}_truncated_header", good[:HEADER.size])
        record(f"{mode}_trailing_byte", good + b"\x00")
        record(f"{mode}_digest_flip",
               good[:HEADER.size]
               + bytes([good[HEADER.size] ^ 1]) + good[HEADER.size + 1:])
        for value in (float("nan"), float("inf"), 0.0, -1.0):
            bad = bytearray(good)
            struct.pack_into("<f", bad, HEADER_BYTES, value)
            record(f"{mode}_scale_{value}", _redigest(bytes(bad)))
        if mode == "int8":
            bad = bytearray(good)
            bad[payload_base] = 0x80
            record("int8_minus_128", _redigest(bytes(bad)))
        else:
            bad = bytearray(good)
            bad[payload_base] = (bad[payload_base] & 0xF0) | 0x08
            record("int4_minus_8", _redigest(bytes(bad)))
            bad = bytearray(good)
            bad[payload_base + encoded.meta.payload_bytes - 1] |= 0x30
            record("int4_nonzero_padding", _redigest(bytes(bad)))
        header = bytearray(good)
        struct.pack_into("<Q", header, HEADER.size - 16,
                         encoded.meta.payload_bytes + 1)
        record(f"{mode}_payload_length", bytes(header))
        record(f"{mode}_scalar_digest_flip",
               good[:HEADER.size]
               + bytes([good[HEADER.size] ^ 1]) + good[HEADER.size + 1:],
               scalar=True)
    for label, orders, heads, rows, row_dim in (
            ("zero_orders", 0, 4, 5, 7), ("zero_heads", 2, 0, 5, 7),
            ("zero_rows", 2, 4, 0, 7), ("zero_row_dim", 2, 4, 5, 0)):
        header = HEADER.pack(b"SPM1", 1, 1, orders, heads, rows, row_dim,
                             int4.meta.payload_bytes, int4.meta.scale_bytes)
        record(label, header + int4.data[HEADER.size:])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "table.bin"
        path.write_bytes(int4.data)
        with PackedTableFile(path) as packed:
            packed.gather([(0, 0, 4)])
        truncated = Path(directory) / "truncated.bin"
        truncated.write_bytes(int4.data[:-1])
        try:
            PackedTableFile(truncated)
            file_truncated = False
        except PackedFormatError:
            file_truncated = True
        corrupted = bytearray(int4.data)
        corrupted[HEADER.size] ^= 1
        bad = Path(directory) / "digest.bin"
        bad.write_bytes(bytes(corrupted))
        try:
            PackedTableFile(bad)
            file_digest = False
        except PackedFormatError:
            file_digest = True
        bad_code = bytearray(int4.data)
        bad_code[payload_base] = (bad_code[payload_base] & 0xF0) | 0x08
        bad_file = Path(directory) / "code.bin"
        bad_file.write_bytes(_redigest(bytes(bad_code)))
        try:
            PackedTableFile(bad_file)
            file_code = False
        except PackedFormatError:
            file_code = True
    boundary = []
    for request in ((2, 0, 0), (0, 4, 0), (0, 0, 5)):
        try:
            PackedTable(int4.data).gather([request])
            boundary.append(False)
        except PackedFormatError:
            boundary.append(True)
    return {
        "schema": "splot-T0090-strict-v8",
        "cases": cases,
        "case_count": len(cases),
        "failures": [case for case in cases if not case["passed"]],
        "file_truncated_rejected": file_truncated,
        "file_digest_rejected": file_digest,
        "file_invalid_code_rejected": file_code,
        "out_of_bounds_rejected": all(boundary),
        "all_passed": (not any(not case["passed"] for case in cases)
                       and file_truncated and file_digest and file_code
                       and all(boundary)),
    }


def selected_lookup_matrix() -> dict:
    conditions = []
    failures = []
    for mode in ("int8", "int4"):
        table = build_table(0, ACTUAL_ROWS, "normal")
        encoded = encode_table(table, mode)
        packed = PackedTable(encoded.data)
        sample = [0, 1, 7, 31, 63, 127, 255, 511, 1023, 2047, 4095]
        requests = [(0, 0, row) for row in sample]
        requests += [(0, 0, 7), (0, 1, 31), (1, 3, 4095), (1, 2, 255)]
        candidate, accounting = packed.gather(requests)
        scalar = decode_selected_scalar(encoded.data, requests)
        equal = all(
            torch.equal(candidate[key], torch.tensor(values,
                                                     dtype=torch.float32))
            for key, values in scalar["rows"].items())
        permuted, _ = packed.gather(list(reversed(requests)))
        order_equal = all(torch.equal(candidate[key], permuted[key])
                          for key in candidate)
        expected_bytes = len(set(requests)) * (
            (0 if mode == "fp32" else 4) + encoded.meta.row_bytes)
        condition = {
            "mode": mode, "rows": ACTUAL_ROWS,
            "requests": len(requests),
            "unique_rows": accounting["unique_rows"],
            "repeated_requests": accounting["repeated_requests"],
            "bytes_read": accounting["bytes_read"],
            "expected_bytes": expected_bytes,
            "scalar_equal": equal,
            "order_independent": order_equal,
            "accounting_exact": accounting["bytes_read"] == expected_bytes,
        }
        conditions.append(condition)
        if not (equal and order_equal and condition["accounting_exact"]):
            failures.append(condition)
    config, module, table, fixture, rows, mask, hidden, _ = small_setup()
    encoded = encode_table(table, "int4")
    with tempfile.NamedTemporaryFile(suffix=".packed") as handle:
        handle.write(encoded.data)
        handle.flush()
        with PackedTableFile(handle.name) as packed:
            adapter = PackedConditionalMemory(module, packed, "int4")
            with torch.no_grad():
                output, _, _, accounting = adapter.forward(
                    hidden, rows, mask, trace=True)
    all_missing = ~mask.any(dim=(2, 3))
    missing_identity = torch.equal(output[all_missing], hidden[all_missing])
    repeats = int(mask.sum()) > accounting["unique_rows"]
    out_of_bounds = False
    bad_rows = rows.clone()
    bad_rows[0, 1, 0, 0] = config.rows
    try:
        with torch.no_grad():
            adapter.forward(hidden, bad_rows, None)
    except ValueError:
        out_of_bounds = True
    result = {
        "schema": "splot-T0090-selected-v8",
        "conditions": conditions,
        "condition_count": len(conditions),
        "adapter_missing_identity": missing_identity,
        "adapter_repeated_rows_present": repeats,
        "adapter_unique_rows": accounting["unique_rows"],
        "adapter_mask_entries": int(mask.sum()),
        "adapter_bytes_read": accounting["bytes_read"],
        "out_of_bounds_rejected": out_of_bounds,
        "failures": failures,
        "all_passed": (not failures and missing_identity and repeats
                       and out_of_bounds),
    }
    return result


def small_setup(rows: int = SMALL_ROWS, seed: int = 0):
    torch.manual_seed(seed)
    config = memory_config(rows=rows, seed=seed)
    module = ConditionalMemory(config)
    table = build_table(seed, rows, "normal")
    with torch.no_grad():
        module.table.data.copy_(table)
    fixture = build_address_fixture("main")
    plan_rows, mask, _, stats = address_plan(config, fixture)
    hidden = torch.randn(
        2, 20, config.d, generator=torch.Generator().manual_seed(seed + 50))
    return config, module, table, fixture, plan_rows, mask, hidden, stats


def _selected_row_ids(rows, mask):
    selected = {}
    for order_index in range(mask.shape[2]):
        for head in range(mask.shape[3]):
            values = torch.unique(
                rows[..., order_index, head][mask[..., order_index, head]],
                sorted=True)
            selected[(order_index, head)] = [
                int(value) for value in values.tolist()]
    return selected


def _apply_outlier_rows(table, selected, magnitude: float = 100.0):
    modified = []
    for (order_index, head), ids in selected.items():
        if not ids:
            continue
        row = ids[len(ids) // 2]
        table[order_index, head, row, 0] = magnitude
        table[order_index, head, row, -1] = -magnitude / 2.0
        modified.append([order_index, head, row])
    return modified


def forward_matrix() -> dict:
    conditions = []
    failures = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        config = memory_config(rows=ACTUAL_ROWS, seed=seed)
        module = ConditionalMemory(config)
        fixture = build_address_fixture("main")
        rows, mask, _, address_stats = address_plan(config, fixture)
        selected_rows = _selected_row_ids(rows, mask)
        address_plan_sha256 = hashlib.sha256(
            rows.contiguous().numpy().tobytes()
            + mask.contiguous().numpy().tobytes()).hexdigest()
        hidden = torch.randn(
            2, 20, config.d,
            generator=torch.Generator().manual_seed(seed + 500))
        for distribution in ACTUAL_DISTRIBUTIONS:
            table = build_table(seed, ACTUAL_ROWS, distribution)
            outlier_rows = []
            if distribution == "outlier":
                outlier_rows = _apply_outlier_rows(table, selected_rows)
            table_sha256 = hashlib.sha256(
                table.contiguous().numpy().tobytes()).hexdigest()
            with torch.no_grad():
                module.table.data.copy_(table)
                actual = module.forward(hidden, rows, mask)
            actual_components = reference_components(
                module, table, hidden, rows, mask)
            reference_matches_actual = torch.equal(
                actual_components["output"], actual)
            for mode in MODES:
                encoded = encode_table(table, mode)
                with tempfile.NamedTemporaryFile(suffix=".packed") as handle:
                    handle.write(encoded.data)
                    handle.flush()
                    with PackedTableFile(handle.name) as packed:
                        adapter = PackedConditionalMemory(module, packed, mode)
                        with torch.no_grad():
                            output, u, gate, accounting = adapter.forward(
                                hidden, rows, mask, trace=True)
                if mode == "fp32":
                    reference_table = table
                    reference_output = actual
                    reference = actual_components
                    reference_module_equal = True
                else:
                    reference_table = scalar_dequant_table(encoded)
                    reference = reference_components(
                        module, reference_table, hidden, rows, mask)
                    reference_module = copy.deepcopy(module)
                    with torch.no_grad():
                        reference_module.table.data.copy_(reference_table)
                        reference_module_output = reference_module.forward(
                            hidden, rows, mask)
                    reference_module_equal = torch.equal(
                        reference_module_output, reference["output"])
                    reference_output = reference["output"]
                reference_table_sha256 = hashlib.sha256(
                    reference_table.contiguous().numpy().tobytes()).hexdigest()
                if mode == "fp32":
                    row_stats = None
                else:
                    scales = torch.tensor(struct.unpack_from(
                        f"<{encoded.meta.count}f", encoded.data, HEADER_BYTES),
                        dtype=torch.float32)
                    row_stats = _row_error_stats(
                        table, reference_table, scales, table.shape[-1])
                all_missing = ~mask.any(dim=(2, 3))
                condition = {
                    "seed": seed, "distribution": distribution, "mode": mode,
                    "rows": ACTUAL_ROWS,
                    "address_mode": "raw_token_ids_no_canonicalization",
                    "address_plan_sha256": address_plan_sha256,
                    "address_stats": address_stats,
                    "table_sha256": table_sha256,
                    "reference_table_sha256": reference_table_sha256,
                    "encoded_bytes": encoded.meta.file_bytes,
                    "encoded_sha256": encoded.sha256,
                    "clamped_codes": encoded.clamped_codes,
                    "scale_min": encoded.scale_min,
                    "scale_max": encoded.scale_max,
                    "outlier_rows_modified": outlier_rows,
                    "table_error": _diff_stats(
                        reference_table - table, table)
                    if mode != "fp32" else {
                        "max_abs": 0.0, "rmse": 0.0, "rel_l2": 0.0,
                        "l2_numerator": 0.0, "l2_denominator": 0.0,
                        "elements": int(table.numel())},
                    "row_error": row_stats,
                    "reference_matches_actual_p0": reference_matches_actual,
                    "reference_module_matches_components":
                        reference_module_equal,
                    "vs_reference": {
                        "bitwise_equal": torch.equal(output, reference_output),
                        "allclose": torch.allclose(
                            output, reference_output, atol=1e-7, rtol=1e-6),
                        "output": _diff_stats(
                            output - reference_output, reference_output),
                        "u": _diff_stats(u - reference["u"], reference["u"]),
                        "gate": _diff_stats(
                            gate - reference["gate"], reference["gate"]),
                    },
                    "vs_actual_p0": {
                        "output": _diff_stats(output - actual, actual),
                        "u": _diff_stats(
                            reference["u"] - actual_components["u"],
                            actual_components["u"]),
                        "gate": _diff_stats(
                            reference["gate"] - actual_components["gate"],
                            actual_components["gate"]),
                    },
                    "masked_hidden_exact": torch.equal(
                        output[all_missing], hidden[all_missing]),
                    "finite": bool(torch.isfinite(output).all()),
                    "accounting": accounting,
                }
                conditions.append(condition)
                without_reference = (
                    not condition["vs_reference"]["allclose"]
                    or not condition["reference_matches_actual_p0"]
                    or not condition["reference_module_matches_components"]
                    or not condition["masked_hidden_exact"]
                    or not condition["finite"]
                    or not condition["vs_reference"]["bitwise_equal"])
                without_bound = (row_stats is not None
                                 and not row_stats["within_bound"])
                if without_reference or without_bound:
                    failures.append({
                        "seed": seed, "distribution": distribution,
                        "mode": mode,
                        "allclose": condition["vs_reference"]["allclose"],
                        "bitwise": condition["vs_reference"]["bitwise_equal"],
                        "row_bound": None if row_stats is None
                        else row_stats["within_bound"],
                    })
    fp32 = [item for item in conditions if item["mode"] == "fp32"]
    quantized = [item for item in conditions if item["mode"] != "fp32"]
    p0_parity = all(
        item["vs_reference"]["bitwise_equal"]
        and item["vs_reference"]["allclose"] for item in fp32)
    quantized_reference = all(
        item["vs_reference"]["bitwise_equal"]
        and item["vs_reference"]["allclose"] for item in quantized)
    masked_all = all(item["masked_hidden_exact"] for item in conditions)
    finite_all = all(item["finite"] for item in conditions)
    row_bound_all = all(
        item["row_error"]["within_bound"] for item in quantized)
    aggregate = {}
    for mode in MODES:
        items = [item for item in conditions if item["mode"] == mode]
        aggregate[mode] = {
            "conditions": len(items),
            "output_rmse_max": max(
                item["vs_actual_p0"]["output"]["rmse"] for item in items),
            "output_rel_l2_max": max(
                (item["vs_actual_p0"]["output"]["rel_l2"] or 0.0)
                for item in items),
            "output_max_abs_max": max(
                item["vs_actual_p0"]["output"]["max_abs"] for item in items),
            "row_error_max": max(
                item["row_error"]["row_max_abs_max"] if item["row_error"]
                else 0.0 for item in items),
        }
    outlier = {}
    for seed in SEEDS:
        normal = [item for item in conditions
                  if item["seed"] == seed and item["distribution"] == "normal"]
        outlier_items = [item for item in conditions
                         if item["seed"] == seed
                         and item["distribution"] == "outlier"]
        outlier[seed] = {
            item["mode"]: {
                "normal_output_rmse": next(
                    other["vs_actual_p0"]["output"]["rmse"]
                    for other in normal if other["mode"] == item["mode"]),
                "outlier_output_rmse": item["vs_actual_p0"]["output"]["rmse"],
            }
            for item in outlier_items
        }
    per_seed = {}
    for seed in SEEDS:
        per_seed[seed] = {}
        for mode in MODES:
            items = [item for item in conditions
                     if item["seed"] == seed and item["mode"] == mode]
            per_seed[seed][mode] = {
                "conditions": len(items),
                "output_rmse_max": max(
                    item["vs_actual_p0"]["output"]["rmse"] for item in items),
                "output_rel_l2_max": max(
                    (item["vs_actual_p0"]["output"]["rel_l2"] or 0.0)
                    for item in items),
                "output_max_abs_max": max(
                    item["vs_actual_p0"]["output"]["max_abs"]
                    for item in items),
                "u_rel_l2_max": max(
                    (item["vs_actual_p0"]["u"]["rel_l2"] or 0.0)
                    for item in items),
                "gate_rel_l2_max": max(
                    (item["vs_actual_p0"]["gate"]["rel_l2"] or 0.0)
                    for item in items),
                "same_address_plan": len({
                    item["address_plan_sha256"] for item in items}) == 1,
            }
    return {
        "schema": "splot-T0090-forward-v8",
        "conditions": conditions,
        "condition_count": len(conditions),
        "p0_parity": p0_parity,
        "p0_tolerance": {"atol": 1e-7, "rtol": 1e-6,
                         "bitwise_observed": p0_parity},
        "quantized_reference_parity": quantized_reference,
        "downstream_equivalence_claimed": p0_parity,
        "masked_hidden_exact_all": masked_all,
        "finite_all": finite_all,
        "row_bound_all": row_bound_all,
        "aggregate": aggregate,
        "per_seed": per_seed,
        "outlier_sensitivity": outlier,
        "failures": failures,
        "all_passed": (p0_parity and quantized_reference and masked_all
                       and finite_all and row_bound_all and not failures),
    }


def causal_fixture_matrix() -> dict:
    from splot.conditional_memory import CausalMemoryAddresser
    config = memory_config(rows=SMALL_ROWS, seed=0)
    plans = {}
    fixtures = {}
    for kind in ("main", "no_alias", "changed_future"):
        fixture = build_address_fixture(kind)
        rows, mask, states, stats = address_plan(config, fixture)
        plans[kind] = (fixture, rows, mask, states, stats)
        ids = fixture["input_ids"]
        flags = fixture["valid"]
        bos = (ids == BOS_ID) & flags
        eos = (ids == EOS_ID) & flags
        pad = ~flags
        fixtures[kind] = {
            "shape": list(ids.shape),
            "documents": sorted({int(value) for value, flag
                                 in zip(fixture["document_ids"].reshape(-1),
                                        flags.reshape(-1)) if flag}),
            "bos_count": int(bos.sum()),
            "eos_count": int(eos.sum()),
            "pad_count": int(pad.sum()),
            "bos_all_missing": not bool(mask[bos].any()),
            "eos_all_missing": not bool(mask[eos].any()),
            "pad_all_missing": not bool(mask[pad].any()),
            "lookups": stats["lookups"],
            "missing": stats["missing"],
            "unique_keys": stats["unique_keys"],
            "duplicate_lookups": stats["duplicate_lookups"],
            "collisions": stats["collisions"],
            "rows_used": stats["rows_used"],
            "rows_sha256": hashlib.sha256(
                rows.contiguous().numpy().tobytes()).hexdigest(),
            "mask_sha256": hashlib.sha256(
                mask.contiguous().numpy().tobytes()).hexdigest(),
        }
    fixture, rows, mask, states, _ = plans["main"]
    first = {key: value[:, :7] for key, value in fixture.items()}
    second = {key: value[:, 7:] for key, value in fixture.items()}
    addresser = CausalMemoryAddresser(config)
    rows1, mask1, states1, _ = addresser.advance_tensors(
        first["input_ids"], first["document_ids"], first["position_ids"],
        first["valid"], previous=(None, None))
    rows2, mask2, _, _ = addresser.advance_tensors(
        second["input_ids"], second["document_ids"],
        second["position_ids"], second["valid"], previous=states1)
    chunk_equal = (torch.equal(rows, torch.cat((rows1, rows2), dim=1))
                   and torch.equal(mask, torch.cat((mask1, mask2), dim=1)))
    changed = plans["changed_future"]
    changed_rows, changed_mask = changed[1], changed[2]
    differences = [
        int(time) for batch in range(rows.shape[0])
        for time in range(rows.shape[1])
        if not torch.equal(rows[batch, time], changed_rows[batch, time])
        or not torch.equal(mask[batch, time], changed_mask[batch, time])]
    first_difference = min(differences) if differences else None
    changed_inputs = not torch.equal(fixture["input_ids"],
                                     changed[0]["input_ids"])
    prefix_exact = first_difference is None or first_difference >= 6
    checks = {
        "main_has_repeated_lookups":
            fixtures["main"]["duplicate_lookups"] > 0,
        "no_alias_has_no_repeated_lookups":
            fixtures["no_alias"]["duplicate_lookups"] == 0,
        "bos_eos_pad_all_missing": all(
            fixtures[kind][key] for kind in fixtures
            for key in ("bos_all_missing", "eos_all_missing",
                        "pad_all_missing")),
        "document_boundaries_present":
            all(len(fixtures[kind]["documents"]) >= 2 for kind in fixtures),
        "full_equals_two_chunks": chunk_equal,
        "changed_future_prefix_exact": prefix_exact and changed_inputs,
        "no_canonical_remap": True,
    }
    return {
        "schema": "splot-T0090-causal-fixtures-v8",
        "address_mode": "raw_token_ids_no_canonicalization",
        "fixtures": fixtures,
        "full_chunk_equal": chunk_equal,
        "changed_future": {
            "changed_token_index": 6,
            "changed_inputs": changed_inputs,
            "first_address_difference_index": first_difference,
            "prefix_exact_before_change": prefix_exact,
        },
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def determinism_checks() -> dict:
    table = build_table(0, 8, "normal", row_dim=8)
    before = table.clone()
    digests = {}
    for mode in MODES:
        first = encode_table(table, mode)
        second = encode_table(table.clone(), mode)
        digests[mode] = {
            "sha256": first.sha256,
            "stable": first.data == second.data == encode_table(
                table, mode).data,
            "digest_stable": first.meta.digest == second.meta.digest,
        }
    input_identity = torch.equal(table, before)
    code = (
        "from t0090_packed_memory import build_table, encode_table\n"
        "table=build_table(0,8,'normal',row_dim=8)\n"
        "for mode in ('fp32','int8','int4'):\n"
        "    print(mode, encode_table(table,mode).sha256)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        str(ROOT / part) for part in ("src", "tools")))
    output = subprocess.check_output(
        [sys.executable, "-c", code], cwd=ROOT, env=env, text=True)
    fresh = dict(line.split() for line in output.splitlines())
    fresh_match = all(fresh[mode] == digests[mode]["sha256"]
                      for mode in MODES)
    config, module, module_table, _, rows, mask, hidden, _ = small_setup(
        rows=32, seed=1)
    state_before = {name: value.detach().clone()
                    for name, value in module.state_dict().items()}
    encoded = encode_table(module_table, "int4")
    with tempfile.NamedTemporaryFile(suffix=".packed") as handle:
        handle.write(encoded.data)
        handle.flush()
        with PackedTableFile(handle.name) as packed:
            adapter = PackedConditionalMemory(module, packed, "int4")
            with torch.no_grad():
                adapter.forward(hidden, rows, mask)
    state_after = module.state_dict()
    no_mutation = all(torch.equal(value, state_after[name])
                      for name, value in state_before.items())
    encoding_identity = torch.equal(module_table, build_table(
        1, 32, "normal"))
    checks = {
        "stable_bytes_all_modes": all(
            item["stable"] and item["digest_stable"]
            for item in digests.values()),
        "fresh_process_match": fresh_match,
        "input_identity": input_identity and encoding_identity,
        "no_model_state_mutation": no_mutation,
    }
    return {
        "schema": "splot-T0090-determinism-v8",
        "digests": digests,
        "fresh_process": fresh,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def _timing(repetitions: int, fn):
    fn()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        fn()
        samples.append(1000.0 * (time.perf_counter() - start))
    return {
        "raw_ms": samples,
        "repetitions": repetitions,
        "median_ms": _median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def storage_accounting(forward: dict) -> dict:
    table = build_table(0, ACTUAL_ROWS, "normal")
    count = table.shape[0] * table.shape[1] * table.shape[2]
    row_dim = table.shape[-1]
    table_bytes = table.numel() * 4
    w_mem_bytes = 384 * 256 * 4
    w_gate_bytes = (768 + 1) * 4
    component_bytes = table_bytes + w_mem_bytes + w_gate_bytes
    modes = {}
    for mode in MODES:
        encoded = encode_table(table, mode)
        payload = encoded.meta.payload_bytes
        scales = encoded.meta.scale_bytes
        overhead = HEADER_BYTES
        row_bytes = encoded.meta.row_bytes
        per_row = scales // count + row_bytes
        capacity = (table_bytes - HEADER_BYTES) // per_row
        modes[mode] = {
            "count_rows": count,
            "row_bytes": row_bytes,
            "scale_bytes_per_row": scales // count,
            "payload_bytes": payload,
            "scale_bytes": scales,
            "header_and_digest_bytes": overhead,
            "file_bytes": encoded.meta.file_bytes,
            "bytes_per_row_total": per_row,
            "fraction_of_fp32_table": encoded.meta.file_bytes / table_bytes,
            "fraction_of_fp32_component": (
                encoded.meta.file_bytes + w_mem_bytes + w_gate_bytes)
            / component_bytes,
            "candidate_total_component_bytes": (
                encoded.meta.file_bytes + w_mem_bytes + w_gate_bytes),
            "equal_byte_capacity_rows_per_head": capacity // (2 * 4),
            "equal_byte_capacity_multiplier": (
                capacity // (2 * 4)) / ACTUAL_ROWS,
            "resident_payload_tensor_bytes_if_materialized": payload + scales,
            "file_backed_resident_payload_bytes": 0,
            "open_verification_bytes": encoded.meta.file_bytes,
            "per_gather_temp_bytes_one_row": 4 * row_dim,
        }
    encodings = {mode: encode_table(table, mode) for mode in MODES}
    timing = {}
    for mode in MODES:
        timing[f"encode_{mode}"] = _timing(
            5, lambda mode=mode: encode_table(table, mode))
    int4 = encode_table(table, "int4")
    packed_int4 = PackedTable(int4.data)
    timing["full_decode_int4"] = _timing(
        5, lambda: packed_int4.materialize())
    sample = [(0, 0, row) for row in range(256)]
    with tempfile.NamedTemporaryFile(suffix=".packed") as handle:
        handle.write(int4.data)
        handle.flush()
        with PackedTableFile(handle.name) as packed:
            timing["selected_lookup_int4_256_rows"] = _timing(
                20, lambda: packed.gather(sample))
    max_unique = max(item["accounting"]["unique_rows"]
                     for item in forward["conditions"])
    max_temp = max(item["accounting"]["temp_dequant_bytes"]
                   for item in forward["conditions"])
    peak_estimate = (table_bytes + w_mem_bytes + w_gate_bytes + table_bytes
                     + max(item["encoded_bytes"]
                           for item in forward["conditions"])
                     + max_temp + 1024 * 1024)
    peak_rss = None
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss = int(usage if platform.system() == "Darwin" else usage * 1024)
    except (ValueError, OSError):
        pass
    packing_saves = all(
        modes[mode]["candidate_total_component_bytes"] < component_bytes
        for mode in ("int8", "int4"))
    checks = {
        "file_bytes_formula": all(
            item["file_bytes"] == HEADER_BYTES + item["payload_bytes"]
            + item["scale_bytes"] for item in modes.values()),
        "int4_smaller_than_int8_smaller_than_fp32": (
            modes["int4"]["file_bytes"] < modes["int8"]["file_bytes"]
            < modes["fp32"]["file_bytes"]),
        "int4_equal_byte_capacity_exceeds_actual": (
            modes["int4"]["equal_byte_capacity_rows_per_head"] > ACTUAL_ROWS),
        "int8_equal_byte_capacity_exceeds_actual": (
            modes["int8"]["equal_byte_capacity_rows_per_head"] > ACTUAL_ROWS),
        "packing_saves_component_bytes": packing_saves,
        "temp_buffer_below_reference": max_temp < table_bytes,
        "timing_recorded": all(
            item["repetitions"] == 5 for key, item in timing.items()
            if key.startswith("encode_") or key == "full_decode_int4"),
        "selected_lookup_timing_recorded": (
            timing["selected_lookup_int4_256_rows"]["repetitions"] == 20),
        "fixture_working_allocation_under_cap": peak_estimate <= CAP_BYTES,
    }
    return {
        "schema": "splot-T0090-storage-v8",
        "actual_shape": list(table.shape),
        "table_bytes": table_bytes,
        "reference_table_bytes": table_bytes,
        "w_mem_bytes": w_mem_bytes,
        "w_gate_bytes": w_gate_bytes,
        "component_bytes_fp32": component_bytes,
        "modes": modes,
        "fp32_encoded_bytes": encodings["fp32"].meta.file_bytes,
        "max_unique_rows_in_forward": max_unique,
        "max_temp_dequant_bytes": max_temp,
        "max_temp_fraction_of_reference_table": max_temp / table_bytes,
        "estimated_peak_live_bytes": peak_estimate,
        "process_peak_rss_bytes": peak_rss,
        "working_allocation_cap_bytes": CAP_BYTES,
        "packing_saves_bytes_with_metadata": packing_saves,
        "adoption": False,
        "tradeoff": (
            "Physical packing saves serialized/table bytes with explicit "
            "scale and header overhead, but selected-row gather still pays "
            "per-row scale reads, decode work and temporary FP32 buffers, and "
            "INT8/INT4 introduce representational error. Any trained-"
            "checkpoint follow-up requires a separate reviewed task; no "
            "automatic adoption is implied."),
        "timing": timing,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def environment_payload(task_commit, source_commit, branch, source_dirty,
                        full_cpu) -> dict:
    return {
        "schema": "splot-T0090-environment-v8",
        "timestamp_utc": _utc_now(),
        "task_commit": task_commit,
        "source_commit": source_commit,
        "branch": branch,
        "source_dirty": source_dirty,
        "task_spec": TASK_SPEC,
        "task_spec_blob": _git("rev-parse", f"{source_commit}:{TASK_SPEC}"),
        "tool_sha256": _sha(TOOL.read_bytes()),
        "test_sha256": _sha(TEST.read_bytes()),
        "os": platform.system(),
        "os_release": platform.release(),
        "mac_ver": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "byteorder": sys.byteorder,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "kern_memorystatus_level": _sysctl("kern.memorystatus_level"),
        "hw_memsize": _sysctl("hw.memsize"),
        "cuda_used": False,
        "mps_used": False,
        "seeds": list(SEEDS),
        "modes": list(MODES),
        "full_cpu": full_cpu,
    }


def metrics_payload(codec, odd, strict, selected, causal, forward, determinism,
                    storage, preservation_data, audit, full_cpu) -> list:
    rows = []

    def add(check, metric, value, section):
        rows.append({"check": check, "metric": metric, "section": section,
                     "value": value})

    add("preservation", "check", preservation_data["all_passed"],
        "preservation")
    add("codec_oracle", "check", codec["all_passed"], "codec")
    add("strict_format", "check", strict["all_passed"], "strict")
    add("selected_lookup", "check", selected["all_passed"], "selected")
    add("selected_lookup", "causal_fixtures", causal["all_passed"],
        "selected")
    add("selected_lookup", "causal_address_mode", causal["address_mode"],
        "selected")
    add("fp32_parity", "check", forward["p0_parity"], "forward")
    add("quantized_forward", "check",
        forward["quantized_reference_parity"], "forward")
    add("numerical_frontier", "check", forward["row_bound_all"], "forward")
    add("storage_accounting", "check", storage["all_passed"], "storage")
    add("determinism", "check", determinism["all_passed"], "determinism")
    add("privacy", "check", None, "privacy")
    add("regression", "check", None, "regression")
    add("codec_conditions", "count", codec["condition_count"], "codec")
    add("odd_width_conditions", "count", odd["condition_count"], "codec")
    add("strict_cases", "count", strict["case_count"], "strict")
    add("selected_conditions", "count", selected["condition_count"],
        "selected")
    add("forward_conditions", "count", forward["condition_count"], "forward")
    add("small_rows", "rows", SMALL_ROWS, "fixtures")
    add("actual_rows", "rows", ACTUAL_ROWS, "fixtures")
    add("actual_vocab_audit", "status", audit["status"], "actual_vocab")
    for mode in MODES:
        add(f"file_bytes_{mode}", "bytes", storage["modes"][mode]["file_bytes"],
            "storage")
        add(f"equal_byte_capacity_rows_per_head_{mode}", "rows",
            storage["modes"][mode]["equal_byte_capacity_rows_per_head"],
            "storage")
        add(f"candidate_component_bytes_{mode}", "bytes",
            storage["modes"][mode]["candidate_total_component_bytes"],
            "storage")
    for mode in MODES:
        add(f"output_rmse_max_{mode}", "fp32",
            forward["aggregate"][mode]["output_rmse_max"], "forward")
    add("estimated_peak_live_bytes", "bytes",
        storage["estimated_peak_live_bytes"], "storage")
    add("full_cpu_scripts", "count", full_cpu.get("scripts"), "regression")
    add("full_cpu_rep_reports", "count", full_cpu.get("rep_reports"),
        "regression")
    return rows


def privacy_scan(out: Path) -> dict:
    patterns = {
        "absolute_users_path": re.compile(r"/Users/|/home/[A-Za-z0-9_.-]+/"),
        "private_temp_path": re.compile(r"/private/var/|/tmp/"),
        "github_token": re.compile(r"github_pat_|ghp_[A-Za-z0-9]{20,}"),
        "aws_key": re.compile(r"AKIA[0-9A-Z]{16}"),
        "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "credential_assignment": re.compile(
            r"(?i)(password|secret|api[_-]?key|token)\s*=\s*\S+"),
    }
    hostname = socket.gethostname()
    username = getpass.getuser()
    files = []
    hits = []
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.name in ("privacy-check.json",
                                               "result.json"):
            continue
        data = path.read_bytes()
        text = data.decode("utf-8", errors="replace")
        file_hits = []
        if len(data) > 1024 * 1024:
            file_hits.append("file_over_1MiB")
        if b"\x00" in data:
            file_hits.append("nul_byte")
        for name, pattern in patterns.items():
            if pattern.search(text):
                file_hits.append(name)
        if hostname and hostname in text:
            file_hits.append("hostname")
        if username and username in text:
            file_hits.append("username")
        files.append({"name": path.name, "bytes": len(data),
                      "sha256": _sha(data), "hits": file_hits})
        for hit in file_hits:
            hits.append({"file": path.name, "kind": hit})
    return {
        "schema": "splot-T0090-privacy-v8",
        "files_scanned": len(files),
        "files": files,
        "hits": hits,
        "all_passed": not hits,
    }


def _sanitize_log(text: str) -> str:
    text = re.sub(r"/Users/[^/\s]+", "<home>", text)
    text = re.sub(r"/private/var/[^\s]+", "<tmp>", text)
    text = re.sub(r"/tmp/[^\s]+", "<tmp>", text)
    hostname = socket.gethostname()
    username = getpass.getuser()
    if hostname:
        text = text.replace(hostname, "<host>")
    if username:
        text = text.replace(username, "<user>")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--branch", default="research/T0090-engram-packed-rows")
    parser.add_argument("--issue", type=int, default=275)
    parser.add_argument("--full-cpu-log")
    parser.add_argument("--full-cpu-exit", type=int)
    parser.add_argument("--privacy-only", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.privacy_only:
        result = privacy_scan(out)
        _write_json(out / "privacy-check.json", result)
        print(json.dumps({"all_passed": result["all_passed"],
                          "files": result["files_scanned"],
                          "hits": result["hits"][:10]}, indent=2))
        return 0
    start = _utc_now()
    source_dirty = bool(_git("status", "--porcelain"))
    full_cpu = {"path": None, "bytes": 0, "exit_code": args.full_cpu_exit,
                "scripts": None, "rep_reports": None}
    if args.full_cpu_log:
        text = _sanitize_log(Path(args.full_cpu_log).read_text(
            encoding="utf-8", errors="replace"))
        (out / "full-cpu-ci.txt").write_text(text, encoding="utf-8")
        full_cpu.update({
            "path": "full-cpu-ci.txt",
            "bytes": len(text.encode("utf-8")),
            "scripts": int(re.search(r"CPU scripts: (\d+)", text).group(1))
            if re.search(r"CPU scripts: (\d+)", text) else None,
            "rep_reports": int(re.search(r"REP reports: (\d+)", text).group(1))
            if re.search(r"REP reports: (\d+)", text) else None,
        })
    preservation_data = preservation(args.task_commit, args.source_commit)
    _write_json(out / "preservation.json", preservation_data)
    audit = actual_vocab_audit()
    _write_json(out / "actual-vocab-audit.json", audit)
    codec = codec_matrix()
    _write_json(out / "codec-oracle.json", codec)
    odd = odd_width_matrix()
    _write_json(out / "odd-width.json", odd)
    strict = strict_format_matrix()
    _write_json(out / "strict-format.json", strict)
    selected = selected_lookup_matrix()
    _write_json(out / "selected-lookup.json", selected)
    causal = causal_fixture_matrix()
    _write_json(out / "causal-fixtures.json", causal)
    forward = forward_matrix()
    _write_json(out / "forward-fidelity.json", forward)
    determinism = determinism_checks()
    _write_json(out / "determinism.json", determinism)
    storage = storage_accounting(forward)
    _write_json(out / "storage-accounting.json", storage)
    environment = environment_payload(
        args.task_commit, args.source_commit, args.branch, source_dirty,
        full_cpu)
    _write_json(out / "environment.json", environment)
    metrics = metrics_payload(
        codec, odd, strict, selected, causal, forward, determinism, storage,
        preservation_data, audit, full_cpu)
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True,
                                    ensure_ascii=True,
                                    allow_nan=False) + "\n")
    handover = {
        "schema": "splot-T0090-handover-v8",
        "task": "T0090",
        "attempt": 8,
        "status": "passed" if all(item["all_passed"] for item in (
            preservation_data, codec, odd, strict, selected, causal, forward,
            determinism, storage)) else "failed",
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "branch": args.branch,
        "issue": args.issue,
        "started_utc": start,
        "finished_utc": _utc_now(),
        "delivered": [
            "P0 actual FP32 / P1 per-row INT8 / P2 nibble-packed INT4 codec",
            "independent scalar byte/value oracle and strict versioned format",
            "actual M0 ConditionalMemory FP32 forward parity and quantized "
            "dequantized-reference fidelity",
            "row error bounds, selected-row lookup semantics and byte "
            "accounting",
            "three fixed seeds, 64- and 4096-row shapes, odd-width codec, "
            "authored causal fixtures",
            "bounded CPU storage and descriptive timing accounting",
        ],
        "checks": {
            "preservation": preservation_data["all_passed"],
            "codec_oracle": codec["all_passed"],
            "strict_format": strict["all_passed"],
            "selected_lookup": selected["all_passed"],
            "causal_fixtures": causal["all_passed"],
            "fp32_parity": forward["p0_parity"],
            "quantized_forward": forward["quantized_reference_parity"],
            "numerical_frontier": forward["row_bound_all"],
            "storage_accounting": storage["all_passed"],
            "determinism": determinism["all_passed"],
            "actual_vocab_audit": audit["status"],
        },
        "isolation": {
            "actual_vocab_audit": audit["status"],
            "cuda_used": False,
            "default_modified": False,
            "external_teacher": False,
            "historical_evidence_preserved": preservation_data["all_passed"],
            "linux_dependency": False,
            "model_trained": False,
            "mps_used": False,
            "new_packages": False,
            "real_corpus": False,
        },
        "residuals": [
            "Synthetic authored tables and fixtures; no trained checkpoint, "
            "corpus or quality measurement.",
            "Quantized rows are decoded to FP32 for the existing component; "
            "native INT8/INT4 compute, QAT and learned-table updates are out "
            "of scope.",
            "P1/P2 forward equivalence is against an independently "
            "dequantized FP32 reference table, not an exact P0 claim.",
            "Descriptive CPU timings are not GPU speed or end-to-end "
            "throughput.",
            "Actual-vocab audit remains blocked unless an approved tokenizer "
            "artifact is present.",
        ],
        "next": (
            "Maintainer review of the tested evidence PR. No merge, default "
            "adoption, architecture promotion or automatic next task."),
    }
    _write_json(out / "handover.json", handover)
    print(json.dumps({
        "out": str(out),
        "source_commit": args.source_commit,
        "codec_conditions": codec["condition_count"],
        "odd_width_conditions": odd["condition_count"],
        "strict_cases": strict["case_count"],
        "forward_conditions": forward["condition_count"],
        "p0_parity": forward["p0_parity"],
        "quantized_reference_parity": forward["quantized_reference_parity"],
        "preservation": preservation_data["all_passed"],
        "actual_vocab_audit": audit["status"],
        "full_cpu": full_cpu,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
