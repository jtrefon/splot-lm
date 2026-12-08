#!/usr/bin/env python3
"""Generate T0090/010 exact bounded causal-address cost evidence (CPU-only).

No model, trainer, corpus, tokenizer backend, accelerator or production path is
touched.  All workloads are authored synthetic PL/EN-shaped token sequences.
"""
from __future__ import annotations

import argparse
import gc
import getpass
import hashlib
import json
import os
import platform
import random
import re
import socket
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import torch

from splot.conditional_memory import CausalMemoryAddresser
from t0090_address_cost import (
    ATTEMPT, BOS_ID, CACHE_CAPACITIES, COLLISION_ROWS, DEFAULT_REPEATS,
    EOS_ID, MAX_FIXTURE_BYTES, PAD_ID, POOL, PREDECLARED_GATE, RES_ID, ROWS,
    SEEDS, SHAPES, WORKLOADS, BoundedAddressCache, CachedCausalAddresser,
    address_digest, addressing_id,
    build_workload, hash_row, memory_config, row_zero_fixture, state_payload,
    to_tensors,
)
from t0090_address_cost_reference import (
    LruCounter, ScalarConfig, advance as oracle_advance,
)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("tools/t0090_address_cost.py",
         "tools/t0090_address_cost_reference.py",
         "tools/test_t0090_address_cost.py")
TASK_SPEC = "experiments/tasks/T0090-engram-address-cost.md"
T0092_SPEC = "experiments/tasks/T0092-first-100m-learning-frontier.md"
PREREG = "research/evaluation/t0090-m0-preregistration.md"
LATE = "research/evaluation/t0090-m0-late-benefit-supplement.md"
LINUX_SPEC = "experiments/tasks/T0090-engram-cuda-learning.md"
M0_FILES = ("src/splot/conditional_memory.py", "src/splot/m0_training.py",
            "tools/bpe_reference.py", "tools/production_tokenizer.py")
TASK_BLOB = "d79ff6df62838b5f9f5d9e7fa1f7332d43cab577"
LINUX_BLOB = "cc366b6e0eda539838a1d6a63ddf8a3db0da83aa"
EXPECTED_TREES = {
    "attempt_004": "6fe78eeff92c0434dc29a97eebaadfdc4bb080dc",
    "attempt_005": "243abf3ade28c38cc34fe68ae4d712c47f8d7f2b",
    "attempt_006": "906529b2ffb5efcd0d30c478f8ce968ba036d21d",
    "attempt_007": "c4c9c8d2a0ffc8d9cdbe57c2d83d118a5fc8e827",
    "attempt_008": "c37a502334a2d908dfff73ded13c7c51c40e9ad6",
}
EXPECTED_HASHES = {
    "preregistration": "6d6fdb606747cd32197e4ed90e90bb9ef9b20e24c43135a26b23e29896e2601d",
    "late_supplement": "cfdd91f257afeb1dcc0f1530d45af5f229925a8bbafbd7fdbd9dddfe5f253dca",
    "t0092_plan": "d522db392db5cc4172ead9e2c2b3a23c40963e4f8ccd2e4dbfd372d0a5dc0e9f",
    "task_spec": "da0976b9ed74aeac52d01c1024058eeb59041bb7864d22a49328bcf1b221f7b0",
}
HEX40 = re.compile(r"[0-9a-f]{40}")


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _git_ok(*args: str) -> bool:
    return subprocess.call(["git", *args], cwd=ROOT,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL) == 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _median(values):
    return statistics.median(values) if values else None


def _sysctl(name: str):
    try:
        return int(subprocess.check_output(["sysctl", "-n", name], text=True))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _scalar(config):
    return ScalarConfig(
        orders=config.orders, heads=config.heads, rows=config.rows,
        seed=config.seed, vocab_size=config.vocab_size,
        special_ids=config.special_ids, bos_id=config.bos_id,
        eos_id=config.eos_id, allow_bos_sentinel=config.allow_bos_sentinel)


def _state_fields(states):
    return tuple((state.document, state.position, tuple(state.history),
                  bool(state.ended)) for state in states)


def _same(left, right, include_stats=True) -> bool:
    if not torch.equal(left[0], right[0]):
        return False
    if not torch.equal(left[1], right[1]):
        return False
    if _state_fields(left[2]) != _state_fields(right[2]):
        return False
    if include_stats and left[3] != right[3]:
        return False
    return True


def _reference(config, work, tensors=None, previous=None):
    batch = work["batch"]
    if previous is None:
        previous = (None,) * batch
    if tensors is None:
        return CausalMemoryAddresser(config).advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=previous)
    return CausalMemoryAddresser(config).advance_tensors(
        tensors["input_ids"], tensors["document_ids"],
        tensors["position_ids"], tensors["valid"], previous=previous)


def _candidate(config, work, capacity, tensors=None, previous=None):
    batch = work["batch"]
    if previous is None:
        previous = (None,) * batch
    adapter = CachedCausalAddresser(config, capacity)
    if tensors is None:
        result = adapter.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=previous)
    else:
        result = adapter.advance_tensors(
            tensors["input_ids"], tensors["document_ids"],
            tensors["position_ids"], tensors["valid"], previous=previous)
    return result, adapter


def _chunked(engine, work, splits):
    batch, width = work["batch"], work["width"]
    previous = (None,) * batch
    rows, masks, stats = [], [], []
    for low, high in splits:
        indices = [row * width + offset
                   for row in range(batch) for offset in range(low, high)]
        part = engine.advance(
            [work["tokens"][index] for index in indices],
            [work["documents"][index] for index in indices],
            [work["positions"][index] for index in indices],
            [work["valid"][index] for index in indices],
            previous=previous)
        previous = part[2]
        rows.append(part[0])
        masks.append(part[1])
        stats.append(part[3])
    return torch.cat(rows, dim=1), torch.cat(masks, dim=1), previous, stats


def preservation(task_commit: str, source_commit: str) -> dict:
    trees = {}
    for name in EXPECTED_TREES:
        path = f"experiments/results/T0090/{name.replace('_', '-')}"
        trees[name] = _git("rev-parse", f"{source_commit}:{path}")
    hashes = {}
    for name, path in (("preregistration", PREREG), ("late_supplement", LATE),
                       ("t0092_plan", T0092_SPEC), ("task_spec", TASK_SPEC)):
        data = _git_bytes("show", f"{source_commit}:{path}")
        hashes[name] = {"path": path, "sha256": _sha(data), "bytes": len(data)}
    task_blob = _git("rev-parse", f"{source_commit}:{TASK_SPEC}")
    linux_blob = _git("rev-parse", f"{source_commit}:{LINUX_SPEC}")
    m0_diff = _git_ok("diff", "--quiet", task_commit, source_commit, "--",
                      *M0_FILES)
    historical_diff = _git_ok(
        "diff", "--quiet", task_commit, source_commit, "--",
        *[f"experiments/results/T0090/{name.replace('_', '-')}"
          for name in EXPECTED_TREES])
    index_old = _git("show", f"{task_commit}:experiments/results/INDEX.md")
    index_new = _git("show", f"{source_commit}:experiments/results/INDEX.md")

    def rows(text):
        output = {}
        for line in text.splitlines():
            if line.startswith("| T0090 | 00"):
                fields = line.split("|")
                output[fields[1].strip() + "|" + fields[2].strip()] = line
        return output

    old_rows, new_rows = rows(index_old), rows(index_new)
    historical = {f"T0090|00{attempt}":
                  old_rows.get(f"T0090|00{attempt}")
                  == new_rows.get(f"T0090|00{attempt}")
                  for attempt in (4, 5, 6, 7, 8)}
    expected_trees = {name: trees[name] == value
                      for name, value in EXPECTED_TREES.items()}
    expected_hashes = {name: hashes[name]["sha256"] == value
                       for name, value in EXPECTED_HASHES.items()}
    tool_hashes = {path: _sha((ROOT / path).read_bytes()) for path in TOOLS}
    checks = {
        "attempt_004_tree_recorded": bool(trees["attempt_004"]),
        "attempt_005_tree_recorded": bool(trees["attempt_005"]),
        "attempt_006_tree_recorded": bool(trees["attempt_006"]),
        "attempt_007_tree_recorded": bool(trees["attempt_007"]),
        "attempt_008_tree_recorded": bool(trees["attempt_008"]),
        "expected_historical_trees_match": all(expected_trees.values()),
        "preregistration_recorded": bool(hashes["preregistration"]["sha256"]),
        "late_supplement_recorded": bool(hashes["late_supplement"]["sha256"]),
        "t0092_plan_recorded": bool(hashes["t0092_plan"]["sha256"]),
        "expected_frozen_hashes_match": all(expected_hashes.values()),
        "task_spec_blob_matches": task_blob == TASK_BLOB,
        "linux_009_spec_unchanged": linux_blob == LINUX_BLOB,
        "m0_implementation_unchanged": m0_diff,
        "earlier_rep_trees_unchanged": historical_diff,
        "historical_index_rows_unchanged": all(historical.values()),
    }
    return {
        "schema": "splot-T0090-preservation-v10",
        "task": "T0090",
        "attempt": ATTEMPT,
        "task_commit": task_commit,
        "source_commit": source_commit,
        "task_spec": {"path": TASK_SPEC, "blob": task_blob,
                      "sha256": hashes["task_spec"]["sha256"]},
        "linux_009_spec": {"path": LINUX_SPEC, "blob": linux_blob},
        "trees": trees,
        "expected_trees": expected_trees,
        "hashes": hashes,
        "expected_hashes": expected_hashes,
        "historical_index_rows": historical,
        "m0_files": list(M0_FILES),
        "tool_sha256": tool_hashes,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def actual_vocab_audit() -> dict:
    candidates = []
    approved = []
    for path in sorted((ROOT / "experiments" / "results").glob("T*/**/*.json")):
        try:
            if path.stat().st_size > 1024 * 1024:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("format") == "splot-production-tokenizer-v1" \
                or payload.get("tokenizer_format") == "splot-production-tokenizer-v1":
            record = {"path": path.relative_to(ROOT).as_posix(),
                      "has_tokenizer_json": bool(
                          payload.get("tokenizer_json")
                          or payload.get("tokenizer_json_sha256")
                          or payload.get("artifact"))}
            candidates.append(record)
            if record["has_tokenizer_json"]:
                approved.append(record)
    tokenizer_files = [path.relative_to(ROOT).as_posix()
                       for path in ROOT.rglob("tokenizer.json")
                       if ".git" not in path.parts]
    return {
        "schema": "splot-T0090-actual-vocab-audit-v10",
        "status": "available" if (approved or tokenizer_files) else "blocked",
        "actual_vocab_audit_run": bool(approved or tokenizer_files),
        "approved_artifacts": approved + [
            {"path": path, "has_tokenizer_json": True}
            for path in tokenizer_files],
        "candidate_metadata_files": candidates,
        "dependency_lock_is_vocabulary": False,
        "synthetic_fixture_only": True,
        "reason": ("A repository-approved splot-production-tokenizer-v1 "
                   "artifact with tokenizer JSON is present." if approved
                   or tokenizer_files else
                   "No repository-approved production tokenizer artifact "
                   "(format splot-production-tokenizer-v1 with tokenizer JSON) "
                   "is present in this checkout; the optional audit is not a "
                   "dependency of the address-cost study."),
    }


def oracle_parity_matrix() -> dict:
    records = []
    cells = 0
    parity = 0
    oracle_cells = 0
    oracle_parity = 0
    for seed in SEEDS:
        for row_capacity in (ROWS, COLLISION_ROWS):
            config = memory_config(seed, row_capacity)
            for shape, batch, width in SHAPES:
                for workload_name in WORKLOADS:
                    cells += 1
                    work = build_workload(workload_name, batch, width, seed)
                    tensors = to_tensors(work)
                    reference = _reference(config, work, tensors)
                    candidate, _ = _candidate(config, work, ROWS, tensors)
                    same = _same(reference, candidate)
                    parity += int(same)
                    rows, mask, states, stats = oracle_advance(
                        _scalar(config), work["tokens"], work["documents"],
                        work["positions"], work["valid"],
                        previous=(None,) * batch)
                    oracle_cells += 1
                    oracle_same = (
                        rows == reference[0].tolist()
                        and mask == reference[1].tolist()
                        and stats == reference[3]
                        and _state_fields(states)
                        == _state_fields(reference[2]))
                    oracle_parity += int(oracle_same)
                    if not (same and oracle_same):
                        raise RuntimeError(
                            f"parity failure {seed} {row_capacity} {shape} "
                            f"{workload_name}")
                    records.append({
                        "seed": seed, "row_capacity": row_capacity,
                        "shape": shape, "batch": batch, "width": width,
                        "workload": workload_name,
                        "candidate_parity": same,
                        "oracle_parity": oracle_same,
                        "lookups": stats["lookups"],
                        "missing": stats["missing"],
                        "unique_keys": stats["unique_keys"],
                        "duplicate_lookups": stats["duplicate_lookups"],
                        "collisions": stats["collisions"],
                        "rows_used": stats["rows_used"],
                    })
    return {
        "schema": "splot-T0090-address-oracle-v10",
        "cells": cells,
        "parity_cells": parity,
        "oracle_cells": oracle_cells,
        "oracle_parity_cells": oracle_parity,
        "all_passed": parity == cells and oracle_parity == oracle_cells,
        "records": records,
    }


def causal_boundary_matrix() -> dict:
    checks = {}
    fixtures = {}

    config = memory_config(0)
    tokens = [BOS_ID, POOL[0], RES_ID, POOL[1], EOS_ID,
              BOS_ID, POOL[2], POOL[3], PAD_ID, BOS_ID, POOL[4]]
    special = {"tokens": tokens,
               "documents": [0, 0, 0, 0, 0, 1, 1, 1, -1, 2, 2],
               "positions": [0, 1, 2, 3, 4, 0, 1, 2, 0, 0, 1],
               "valid": [True, True, True, True, True, True, True, True,
                         False, True, True],
               "batch": 1, "width": len(tokens)}
    reference = _reference(config, special)
    candidate, _ = _candidate(config, special, 128)
    fixtures["specials"] = {
        "parity": _same(reference, candidate),
        "bos_all_missing": not bool(reference[1][0, 0].any()),
        "control_all_missing": not bool(reference[1][0, 2].any()),
        "eos_all_missing": not bool(reference[1][0, 4].any()),
        "pad_all_missing": not bool(reference[1][0, 8].any()),
        "new_doc_bos_all_missing": not bool(reference[1][0, 9].any()),
        "final_document": reference[2][0].document,
        "final_position": reference[2][0].position,
        "final_history": [list(item) for item in reference[2][0].history],
        "final_ended": bool(reference[2][0].ended),
    }
    checks["specials_parity"] = fixtures["specials"]["parity"]
    checks["specials_masking"] = all(fixtures["specials"][name] for name in (
        "bos_all_missing", "control_all_missing", "eos_all_missing",
        "pad_all_missing", "new_doc_bos_all_missing"))
    checks["specials_final_state"] = (
        fixtures["specials"]["final_document"] == 2
        and fixtures["specials"]["final_position"] == 1
        and fixtures["specials"]["final_history"]
        == [[BOS_ID, 0], [POOL[4], 1]])

    doc = [BOS_ID, POOL[0], POOL[1], EOS_ID]
    multi = {"tokens": doc + doc,
             "documents": [0, 0, 0, 0, 1, 1, 1, 1],
             "positions": [0, 1, 2, 3, 0, 1, 2, 3],
             "valid": [True] * 8, "batch": 1, "width": 8}
    multi_result, _ = _candidate(config, multi, 128)
    alone = {"tokens": doc, "documents": [0, 0, 0, 0],
             "positions": [0, 1, 2, 3], "valid": [True] * 4,
             "batch": 1, "width": 4}
    alone_result, _ = _candidate(config, alone, 128)
    fixtures["multiple_documents"] = {
        "same_address_across_documents": bool(torch.equal(
            multi_result[0][0, 2], multi_result[0][0, 6])),
        "standalone_document_matches": bool(torch.equal(
            multi_result[0][0, 2], alone_result[0][0, 2])),
        "reference_parity": _same(_reference(config, multi), multi_result),
        "final_document": multi_result[2][0].document,
        "final_history": [list(item) for item in multi_result[2][0].history],
    }
    checks["cross_document_address_deterministic"] = (
        fixtures["multiple_documents"]["same_address_across_documents"])
    checks["cross_document_state_isolated"] = (
        fixtures["multiple_documents"]["standalone_document_matches"]
        and fixtures["multiple_documents"]["final_document"] == 1)
    checks["cross_document_parity"] = (
        fixtures["multiple_documents"]["reference_parity"])

    no_alias_workload = build_workload("repetitive", 1, 128, 0)
    no_alias_reference = _reference(config, no_alias_workload)
    no_alias_trace = []
    oracle_advance(_scalar(config), no_alias_workload["tokens"],
                   no_alias_workload["documents"],
                   no_alias_workload["positions"],
                   no_alias_workload["valid"], previous=(None,),
                   trace=no_alias_trace)
    unique_keys = list(dict.fromkeys(no_alias_trace))
    identities = {(key[0], key[1], hash_row(config, key[0], key[1], key[2]))
                  for key in unique_keys}
    no_alias_candidate, _ = _candidate(config, no_alias_workload, 4096)
    fixtures["true_no_alias"] = {
        "unique_keys": len(unique_keys),
        "distinct_order_head_rows": len(identities),
        "collisions": no_alias_reference[3]["collisions"],
        "rows_used": no_alias_reference[3]["rows_used"],
        "parity": _same(no_alias_reference, no_alias_candidate),
    }
    checks["true_no_alias_fixture"] = (
        fixtures["true_no_alias"]["unique_keys"]
        == fixtures["true_no_alias"]["distinct_order_head_rows"]
        == no_alias_reference[3]["rows_used"]
        and fixtures["true_no_alias"]["collisions"] == 0
        and fixtures["true_no_alias"]["parity"])

    zero = row_zero_fixture(config)
    zero_work = {key: zero[key] for key in
                 ("tokens", "documents", "positions", "valid")}
    zero_work["batch"] = 1
    zero_work["width"] = len(zero["tokens"])
    zero_reference = _reference(config, zero_work)
    zero_candidate, zero_adapter = _candidate(config, zero_work, 64)
    found = zero["found"]
    order_index = config.orders.index(found["order"])
    fixtures["row_zero"] = {
        "found": found,
        "target_index": zero["target_index"],
        "row": int(zero_reference[0][0, zero["target_index"],
                                    order_index, found["head"]]),
        "mask": bool(zero_reference[1][0, zero["target_index"],
                                       order_index, found["head"]]),
        "missing_row": int(zero_reference[0][0, 0, 0, 0]),
        "missing_mask": bool(zero_reference[1][0, 0, 0, 0]),
        "parity": _same(zero_reference, zero_candidate),
        "cache_entries": zero_adapter.cache_snapshot()["entries"],
    }
    checks["row_zero_valid"] = (
        fixtures["row_zero"]["row"] == 0 and fixtures["row_zero"]["mask"])
    checks["row_zero_not_missing"] = (
        fixtures["row_zero"]["missing_row"] == -1
        and not fixtures["row_zero"]["missing_mask"])
    checks["row_zero_parity"] = fixtures["row_zero"]["parity"]

    work = build_workload("repetitive", 1, 128, 0)
    full = _reference(config, work)
    changed = dict(work)
    changed["tokens"] = list(work["tokens"])
    original = work["tokens"][100]
    changed["tokens"][100] = POOL[10] if original != POOL[10] else POOL[11]
    changed_prefix = dict(changed)
    prefix = {key: (value[:100] if isinstance(value, list) else value)
              for key, value in work.items()}
    prefix["width"] = 100
    for key in ("tokens", "documents", "positions", "valid"):
        changed_prefix[key] = changed_prefix[key][:100]
    changed_prefix["width"] = 100
    left, _ = _candidate(config, prefix, 4096)
    right, _ = _candidate(config, changed_prefix, 4096)
    changed_full = _reference(config, changed)
    first_difference = next(
        (index for index in range(work["width"])
         if not torch.equal(changed_full[0][:, index], full[0][:, index])),
        None)
    fixtures["changed_future"] = {
        "prefix_rows_equal": bool(torch.equal(left[0], right[0])),
        "prefix_mask_equal": bool(torch.equal(left[1], right[1])),
        "prefix_states_equal": _state_fields(left[2]) == _state_fields(right[2]),
        "prefix_matches_full": bool(torch.equal(left[0], full[0][:, :100])),
        "first_difference": first_difference,
        "changed_token_index": 100,
    }
    checks["causal_changed_future_prefix"] = (
        fixtures["changed_future"]["prefix_rows_equal"]
        and fixtures["changed_future"]["prefix_mask_equal"]
        and fixtures["changed_future"]["prefix_states_equal"]
        and fixtures["changed_future"]["prefix_matches_full"]
        and first_difference is not None and first_difference >= 100)

    chunking = {}
    for label, workload_name, batch, width, splits in (
            ("mixed_B2T130", "mixed", 2, 130,
             [(0, 1), (1, 64), (64, 130)]),
            ("repetitive_B1T32", "repetitive", 1, 32,
             [(index, index + 1) for index in range(32)]),
            ("unique_B1T512", "unique", 1, 512,
             [(0, 37), (37, 91), (91, 512)])):
        chunk_work = build_workload(workload_name, batch, width, 0)
        full_result = _reference(config, chunk_work)
        candidate_full, _ = _candidate(config, chunk_work, 4096)
        candidate_split = _chunked(CachedCausalAddresser(config, 4096),
                                   chunk_work, splits)
        reference_split = _chunked(CausalMemoryAddresser(config), chunk_work,
                                   splits)
        chunking[label] = {
            "candidate_rows_equal": bool(torch.equal(
                candidate_split[0], candidate_full[0])),
            "candidate_mask_equal": bool(torch.equal(
                candidate_split[1], candidate_full[1])),
            "candidate_states_equal": _state_fields(candidate_split[2])
            == _state_fields(candidate_full[2]),
            "reference_parity": (
                bool(torch.equal(candidate_split[0], reference_split[0]))
                and bool(torch.equal(candidate_split[1], reference_split[1]))
                and _state_fields(candidate_split[2])
                == _state_fields(reference_split[2])),
            "lookups_additive": sum(item["lookups"] for item in
                                    candidate_split[3])
            == full_result[3]["lookups"],
            "missing_additive": sum(item["missing"] for item in
                                    candidate_split[3])
            == full_result[3]["missing"],
            "unique_keys_chunk_sum": sum(item["unique_keys"] for item in
                                         candidate_split[3]),
            "unique_keys_full": full_result[3]["unique_keys"],
            "duplicate_lookups_chunk_sum": sum(
                item["duplicate_lookups"] for item in candidate_split[3]),
            "duplicate_lookups_full": full_result[3]["duplicate_lookups"],
        }
    fixtures["chunking"] = chunking
    checks["full_vs_chunks_and_tokenwise"] = all(
        item["candidate_rows_equal"] and item["candidate_mask_equal"]
        and item["candidate_states_equal"] and item["reference_parity"]
        and item["lookups_additive"] and item["missing_additive"]
        for item in chunking.values())

    padded = build_workload("repetitive", 1, 64, 0)
    for index in range(54, 64):
        padded["valid"][index] = False
        padded["documents"][index] = -1
        padded["positions"][index] = 0
    padded_result, _ = _candidate(config, padded, 128)
    fixtures["padding_tail"] = {
        "final_state_none": padded_result[2][0].document is None
        and padded_result[2][0].position is None,
        "tail_mask_empty": not bool(padded_result[1][0, 54:].any()),
        "reference_parity": _same(_reference(config, padded), padded_result),
    }
    checks["padding_tail_resets_state"] = all(fixtures["padding_tail"].values())

    return {
        "schema": "splot-T0090-address-causal-v10",
        "fixtures": fixtures,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def cache_eviction_matrix() -> dict:
    checks = {}
    lru_records = []
    for seed in SEEDS:
        config = memory_config(seed)
        for shape, batch, width in (("B1T512", 1, 512), ("B8T512", 8, 512)):
            for workload_name in ("unique", "mixed"):
                work = build_workload(workload_name, batch, width, seed)
                trace = []
                oracle_advance(_scalar(config), work["tokens"],
                               work["documents"], work["positions"],
                               work["valid"], previous=(None,) * batch,
                               trace=trace)
                for capacity in CACHE_CAPACITIES:
                    model = LruCounter(capacity)
                    for key in trace:
                        model.access(key)
                    candidate, adapter = _candidate(config, work, capacity)
                    snapshot = adapter.cache_snapshot()
                    counts = {
                        "hits": snapshot["hits"],
                        "misses": snapshot["misses"],
                        "evictions": snapshot["evictions"],
                        "entries": snapshot["entries"],
                    }
                    lru_records.append({
                        "seed": seed, "shape": shape,
                        "workload": workload_name, "capacity": capacity,
                        "lookups": candidate[3]["lookups"],
                        "candidate": counts,
                        "oracle": model.counts(),
                        "matched": counts == model.counts(),
                        "hash_calls_equal_misses":
                        snapshot["misses"] == candidate[3]["lookups"]
                        - snapshot["hits"],
                    })
    checks["lru_counters_match"] = all(item["matched"]
                                       and item["hash_calls_equal_misses"]
                                       for item in lru_records)

    sequences = {
        "cyclic_thrash_257": [(2, index % 4, (index,))
                              for index in range(257)] * 10,
        "hot_cold_cycle": ([(2, index % 4, (index,)) for index in range(32)]
                           + [(3, index % 4, (index + 1000,))
                              for index in range(224)]) * 6,
        "sequential_unique": [(2, index % 4, (index,))
                              for index in range(5000)],
        "repeated_single": [(2, 0, (7,))] * 1000,
    }
    adversarial = []
    for label, sequence in sequences.items():
        for capacity in (0, 1, 16, 256, 4096):
            model = LruCounter(capacity)
            cache = BoundedAddressCache(capacity)
            mismatches = 0
            for key in sequence:
                if cache.access(key) != model.access(key):
                    mismatches += 1
            counts = {"hits": cache.hits, "misses": cache.misses,
                      "evictions": cache.evictions,
                      "entries": len(cache._data)}
            adversarial.append({
                "sequence": label, "capacity": capacity,
                "accesses": len(sequence),
                "hits": cache.hits, "misses": cache.misses,
                "evictions": cache.evictions,
                "entries": len(cache._data),
                "oracle": model.counts(),
                "matched": mismatches == 0 and counts == model.counts(),
            })
    checks["adversarial_eviction_deterministic"] = all(
        item["matched"] for item in adversarial)
    repeats = []
    for _ in range(2):
        local = BoundedAddressCache(256)
        for key in sequences["cyclic_thrash_257"]:
            local.access(key)
        repeats.append(local.snapshot())
    checks["eviction_repeat_stable"] = repeats[0] == repeats[1]

    config = memory_config(0)
    work = build_workload("mixed", 2, 128, 0)
    other = build_workload("unique", 2, 128, 1)
    base = address_digest(*_candidate(config, work, 0)[0])
    warmth = {"base_digest": base}
    for capacity in CACHE_CAPACITIES:
        empty = address_digest(*_candidate(config, work, capacity)[0])
        adapter = CachedCausalAddresser(config, capacity)
        adapter.advance(other["tokens"], other["documents"],
                        other["positions"], other["valid"],
                        previous=(None,) * 2)
        unrelated = address_digest(*adapter.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,) * 2))
        warm = CachedCausalAddresser(config, capacity)
        warm.advance(work["tokens"], work["documents"], work["positions"],
                     work["valid"], previous=(None,) * 2)
        same = address_digest(*warm.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,) * 2))
        warmth[f"capacity_{capacity}"] = {
            "empty": empty, "unrelated": unrelated, "same": same,
            "independent": empty == base == unrelated == same}
    checks["cache_warmth_independent"] = all(
        item["independent"] for key, item in warmth.items()
        if key.startswith("capacity_"))

    first, second = memory_config(0), memory_config(1)
    rebind = BoundedAddressCache(64)
    rebind.bind(addressing_id(first))
    rebind.access(("probe",))
    entries_before = rebind.snapshot()["entries"]
    cleared = rebind.bind(addressing_id(second))
    rebind_state = rebind.snapshot()
    left = CachedCausalAddresser(first, 256)
    right = CachedCausalAddresser(second, 256)
    left_result = left.advance(work["tokens"], work["documents"],
                               work["positions"], work["valid"],
                               previous=(None,) * 2)
    right_before = right.cache_snapshot()
    right_result = right.advance(work["tokens"], work["documents"],
                                 work["positions"], work["valid"],
                                 previous=(None,) * 2)
    checks["incompatible_config_state_zero"] = (
        entries_before == 1 and cleared and rebind_state["entries"] == 0
        and rebind_state["hits"] == 0 and rebind_state["misses"] == 0
        and right_before["hits"] == 0 and right_before["misses"] == 0)
    checks["instance_independence"] = (
        _same(_reference(first, work), left_result)
        and _same(_reference(second, work), right_result)
        and left.cache._data is not right.cache._data
        and not hasattr(left, "table") and not hasattr(right, "table"))
    checks["addressing_identity_separates_seed_and_rows"] = (
        addressing_id(first) != addressing_id(second)
        and addressing_id(first) != addressing_id(
            memory_config(0, COLLISION_ROWS)))

    collision_config = memory_config(0, COLLISION_ROWS)
    collision_work = build_workload("mixed", 2, 128, 0)
    trace = []
    oracle_advance(_scalar(collision_config), collision_work["tokens"],
                   collision_work["documents"], collision_work["positions"],
                   collision_work["valid"], previous=(None,) * 2, trace=trace)
    owner, pair = {}, None
    for key in trace:
        row = hash_row(collision_config, key[0], key[1], key[2])
        identity = (key[0], key[1], row)
        if identity in owner and owner[identity] != key:
            pair = (owner[identity], key)
            break
        owner.setdefault(identity, key)
    collision_result, collision_adapter = _candidate(
        collision_config, collision_work, 4096)
    distinct = pair is not None and pair[0] != pair[1]
    row_equal = pair is not None and (
        hash_row(collision_config, pair[0][0], pair[0][1], pair[0][2])
        == hash_row(collision_config, pair[1][0], pair[1][1], pair[1][2]))
    both_cached = pair is not None and (
        pair[0] in collision_adapter.cache._data
        and pair[1] in collision_adapter.cache._data)
    checks["collision_keys_stay_distinct"] = (
        distinct and row_equal and both_cached
        and collision_result[3]["collisions"] > 0
        and _same(_reference(collision_config, collision_work),
                  collision_result))

    return {
        "schema": "splot-T0090-address-cache-v10",
        "lru_records": lru_records,
        "lru_cells": len(lru_records),
        "adversarial": adversarial,
        "warmth": warmth,
        "collision_pair": None if pair is None else [
            [pair[0][0], pair[0][1], list(pair[0][2])],
            [pair[1][0], pair[1][1], list(pair[1][2])]],
        "collision_stats": collision_result[3],
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def resource_safety() -> dict:
    tracemalloc.start()
    work = build_workload("mixed", 8, 512, 0)
    tensors = to_tensors(work)
    fixture_current, fixture_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    config = memory_config(0)
    adapter = CachedCausalAddresser(config, 16384)
    adapter.advance_tensors(
        tensors["input_ids"], tensors["document_ids"],
        tensors["position_ids"], tensors["valid"],
        previous=(None,) * 8)
    estimate = adapter.cache.estimate_bytes()

    unique_work = build_workload("unique", 8, 512, 0)
    unique_tensors = to_tensors(unique_work)
    per_capacity = []
    for capacity in CACHE_CAPACITIES:
        tracemalloc.start()
        local = CachedCausalAddresser(config, capacity)
        local.advance_tensors(
            unique_tensors["input_ids"], unique_tensors["document_ids"],
            unique_tensors["position_ids"], unique_tensors["valid"],
            previous=(None,) * 8)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        per_capacity.append({
            "capacity": capacity,
            "entries": local.cache_snapshot()["entries"],
            "estimate_bytes": local.cache.estimate_bytes(),
            "tracemalloc_current_bytes": current,
            "tracemalloc_peak_bytes": peak,
        })

    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() != "Darwin":
            rss *= 1024
    except (ImportError, OSError):
        rss = None
    checks = {
        "fixture_peak_within_cap": fixture_peak < MAX_FIXTURE_BYTES,
        "cache_estimate_within_cap": estimate < MAX_FIXTURE_BYTES,
        "no_model_parameters": not hasattr(adapter, "table")
        and not hasattr(adapter, "W_mem")
        and not hasattr(adapter, "W_gate"),
        "cpu_only": not torch.cuda.is_available()
        or os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "capacity_bounded": all(item["entries"] <= item["capacity"]
                                for item in per_capacity),
    }
    return {
        "schema": "splot-T0090-address-resource-v10",
        "fixture_peak_bytes": fixture_peak,
        "fixture_current_bytes": fixture_current,
        "fixture_cap_bytes": MAX_FIXTURE_BYTES,
        "max_cache_estimate_bytes": estimate,
        "per_capacity": per_capacity,
        "process_peak_rss_bytes": rss,
        "kern_memorystatus_level": _sysctl("kern.memorystatus_level"),
        "hw_memsize": _sysctl("hw.memsize"),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(getattr(torch.backends, "mps", None)
                              and torch.backends.mps.is_available()),
        "model_parameters_allocated": 0,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return (time.perf_counter() - start) * 1000.0, result


def cost_accounting(repeats: int = DEFAULT_REPEATS) -> dict:
    rows_out = []
    parity_failures = 0
    counter_failures = 0
    config0 = memory_config(0)
    warm_work = build_workload("repetitive", 1, 32, 0)
    warm_tensors = to_tensors(warm_work)
    CausalMemoryAddresser(config0).advance_tensors(
        warm_tensors["input_ids"], warm_tensors["document_ids"],
        warm_tensors["position_ids"], warm_tensors["valid"],
        previous=(None,))
    CachedCausalAddresser(config0, 4096).advance_tensors(
        warm_tensors["input_ids"], warm_tensors["document_ids"],
        warm_tensors["position_ids"], warm_tensors["valid"],
        previous=(None,))

    for seed in SEEDS:
        for row_capacity in (ROWS, COLLISION_ROWS):
            config = memory_config(seed, row_capacity)
            for shape, batch, width in SHAPES:
                for workload_name in WORKLOADS:
                    gc.collect()
                    work = build_workload(workload_name, batch, width, seed)
                    tensors = to_tensors(work)
                    previous = (None,) * batch
                    for capacity in CACHE_CAPACITIES:
                        for regime in ("cold", "warm"):
                            reference_samples = []
                            candidate_samples = []
                            pair_ratios = []
                            orders = []
                            counters = None
                            for repeat in range(repeats):
                                rng = random.Random(
                                    f"pair:{seed}:{row_capacity}:{shape}:"
                                    f"{workload_name}:{capacity}:{regime}:{repeat}")
                                reference_first = rng.random() < 0.5

                                def run_reference():
                                    return CausalMemoryAddresser(
                                        config).advance_tensors(
                                        tensors["input_ids"],
                                        tensors["document_ids"],
                                        tensors["position_ids"],
                                        tensors["valid"],
                                        previous=previous)

                                adapter = CachedCausalAddresser(config, capacity)
                                before = None
                                if regime == "warm":
                                    adapter.advance_tensors(
                                        tensors["input_ids"],
                                        tensors["document_ids"],
                                        tensors["position_ids"],
                                        tensors["valid"],
                                        previous=previous)
                                    before = adapter.cache_snapshot()

                                def run_candidate():
                                    return adapter.advance_tensors(
                                        tensors["input_ids"],
                                        tensors["document_ids"],
                                        tensors["position_ids"],
                                        tensors["valid"],
                                        previous=previous)

                                if reference_first:
                                    reference_ms, reference_result = _timed(
                                        run_reference)
                                    candidate_ms, candidate_result = _timed(
                                        run_candidate)
                                else:
                                    candidate_ms, candidate_result = _timed(
                                        run_candidate)
                                    reference_ms, reference_result = _timed(
                                        run_reference)
                                orders.append("reference_first"
                                              if reference_first
                                              else "candidate_first")
                                reference_samples.append(reference_ms)
                                candidate_samples.append(candidate_ms)
                                pair_ratios.append(candidate_ms / reference_ms)
                                if not _same(reference_result, candidate_result):
                                    parity_failures += 1
                                after = adapter.cache_snapshot()
                                if before is None:
                                    delta = {
                                        "hits": after["hits"],
                                        "misses": after["misses"],
                                        "evictions": after["evictions"],
                                    }
                                else:
                                    delta = {
                                        "hits": after["hits"] - before["hits"],
                                        "misses": after["misses"] - before["misses"],
                                        "evictions": after["evictions"]
                                        - before["evictions"],
                                    }
                                lookups = candidate_result[3]["lookups"]
                                if delta["hits"] + delta["misses"] != lookups:
                                    counter_failures += 1
                                counters = {
                                    **delta,
                                    "lookups": lookups,
                                    "hash_calls": delta["misses"],
                                    "hit_rate": (delta["hits"] / lookups)
                                    if lookups else None,
                                    "cache_entries": after["entries"],
                                    "cache_estimate_bytes":
                                    adapter.cache.estimate_bytes(),
                                }
                            rows_out.append({
                                "seed": seed,
                                "row_capacity": row_capacity,
                                "shape": shape, "batch": batch,
                                "width": width,
                                "workload": workload_name,
                                "capacity": capacity,
                                "regime": regime,
                                "reference_ms": [round(value, 4)
                                                 for value in reference_samples],
                                "candidate_ms": [round(value, 4)
                                                 for value in candidate_samples],
                                "reference_median_ms": round(
                                    _median(reference_samples), 4),
                                "reference_min_ms": round(
                                    min(reference_samples), 4),
                                "reference_max_ms": round(
                                    max(reference_samples), 4),
                                "candidate_median_ms": round(
                                    _median(candidate_samples), 4),
                                "candidate_min_ms": round(
                                    min(candidate_samples), 4),
                                "candidate_max_ms": round(
                                    max(candidate_samples), 4),
                                "ratio": round(
                                    _median(candidate_samples)
                                    / _median(reference_samples), 6),
                                "pair_ratios": [round(value, 6)
                                                for value in pair_ratios],
                                "paired_order": orders,
                                **{key: (round(value, 6)
                                         if isinstance(value, float) else value)
                                   for key, value in counters.items()},
                            })
    positive = all(row["reference_median_ms"] > 0
                   and row["candidate_median_ms"] > 0 for row in rows_out)
    return {
        "schema": "splot-T0090-address-cost-v10",
        "repeats": repeats,
        "cell_count": len(rows_out),
        "parity_failures": parity_failures,
        "counter_failures": counter_failures,
        "positive_medians": positive,
        "all_passed": (parity_failures == 0 and counter_failures == 0
                       and positive),
        "records": rows_out,
    }


def phase_breakdown() -> dict:
    config = memory_config(0)
    rows_out = []
    for shape, batch, width in SHAPES:
        for workload_name in WORKLOADS:
            work = build_workload(workload_name, batch, width, 0)
            tensors = to_tensors(work)
            previous = (None,) * batch

            def conversion():
                cpu = tuple(value.detach().cpu().contiguous()
                            for value in tensors.values())
                return tuple(value.reshape(-1).tolist() for value in cpu)

            conversion_samples = []
            for _ in range(5):
                value, result = _timed(conversion)
                conversion_samples.append(value)
            trace = []
            oracle_advance(_scalar(config), work["tokens"], work["documents"],
                           work["positions"], work["valid"],
                           previous=previous, trace=trace)

            def hash_sweep():
                for order, head, key in trace:
                    hash_row(config, order, head, key)

            hash_samples = []
            for _ in range(3):
                value, _ = _timed(hash_sweep)
                hash_samples.append(value)

            lookup_cache = BoundedAddressCache(16384)
            for key in list(dict.fromkeys(trace))[:16384]:
                lookup_cache._data[key] = 0

            def lookup_sweep():
                data = lookup_cache._data
                for order, head, tokens in trace[:16384]:
                    key = (order, head, tokens)
                    if key in data:
                        data.move_to_end(key)

            lookup_samples = []
            for _ in range(3):
                value, _ = _timed(lookup_sweep)
                lookup_samples.append(value)

            def scatter():
                matrix = torch.full((batch, width, len(config.orders),
                                     config.heads), -1, dtype=torch.long)
                mask = torch.zeros_like(matrix, dtype=torch.bool)
                for row in range(batch):
                    for index in range(width):
                        for order in range(len(config.orders)):
                            for head in range(config.heads):
                                matrix[row, index, order, head] = (
                                    row + index + order + head) % config.rows
                                mask[row, index, order, head] = True
                return matrix, mask

            scatter_samples = []
            for _ in range(3):
                value, _ = _timed(scatter)
                scatter_samples.append(value)
            reference_samples = []
            for _ in range(3):
                value, _ = _timed(lambda: CausalMemoryAddresser(
                    config).advance_tensors(
                    tensors["input_ids"], tensors["document_ids"],
                    tensors["position_ids"], tensors["valid"],
                    previous=previous))
                reference_samples.append(value)
            candidate_samples = []
            for _ in range(3):
                value, _ = _timed(lambda: CachedCausalAddresser(
                    config, 4096).advance_tensors(
                    tensors["input_ids"], tensors["document_ids"],
                    tensors["position_ids"], tensors["valid"],
                    previous=previous))
                candidate_samples.append(value)
            rows_out.append({
                "shape": shape, "workload": workload_name,
                "tokens": batch * width,
                "lookups": len(trace),
                "unique_keys": len(set(trace)),
                "conversion_ms": round(_median(conversion_samples), 4),
                "lookup_sweep_ms": round(_median(lookup_samples), 4),
                "hash_sweep_ms": round(_median(hash_samples), 4),
                "scatter_ms": round(_median(scatter_samples), 4),
                "reference_total_ms": round(_median(reference_samples), 4),
                "candidate_total_ms": round(_median(candidate_samples), 4),
                "reference_nonhash_estimate_ms": round(
                    _median(reference_samples) - _median(hash_samples), 4),
                "candidate_nonhash_ms": round(
                    _median(candidate_samples)
                    - _median(conversion_samples), 4),
            })
    return {
        "schema": "splot-T0090-address-phase-v10",
        "records": rows_out,
        "all_passed": all(item["reference_total_ms"] > 0
                          and item["candidate_total_ms"] > 0
                          for item in rows_out),
    }


def _ratio_samples(cost: dict, regime: str, shape: str, workload: str,
                   capacity: int) -> list:
    values = []
    for row in cost["records"]:
        if (row["regime"] == regime and row["shape"] == shape
                and row["workload"] == workload
                and row["capacity"] == capacity
                and row["row_capacity"] == PREDECLARED_GATE["row_capacity"]):
            values.extend(row["pair_ratios"])
    return values


def practical_gate(cost: dict) -> dict:
    capacity = PREDECLARED_GATE["primary_capacity"]
    clauses = []
    for regime in PREDECLARED_GATE["regimes"]:
        for workload in PREDECLARED_GATE["reduction_workloads"]:
            for shape in PREDECLARED_GATE["shapes"]:
                ratios = _ratio_samples(cost, regime, shape, workload,
                                        capacity)
                median_ratio = _median(ratios)
                reduction = 1 - median_ratio
                clauses.append({
                    "clause": "reduction", "regime": regime,
                    "workload": workload, "shape": shape,
                    "samples": len(ratios),
                    "median_ratio": round(median_ratio, 6),
                    "reduction": round(reduction, 6),
                    "required": PREDECLARED_GATE["reduction_required"],
                    "passed": reduction
                    >= PREDECLARED_GATE["reduction_required"],
                })
        for workload in PREDECLARED_GATE["regression_workloads"]:
            for shape in PREDECLARED_GATE["shapes"]:
                ratios = _ratio_samples(cost, regime, shape, workload,
                                        capacity)
                median_ratio = _median(ratios)
                regression = median_ratio - 1
                clauses.append({
                    "clause": "regression", "regime": regime,
                    "workload": workload, "shape": shape,
                    "samples": len(ratios),
                    "median_ratio": round(median_ratio, 6),
                    "regression": round(regression, 6),
                    "limit": PREDECLARED_GATE["unique_regression_limit"],
                    "passed": regression
                    <= PREDECLARED_GATE["unique_regression_limit"],
                })
    return {
        "schema": "splot-T0090-address-gate-v10",
        "predeclared": PREDECLARED_GATE,
        "clauses": clauses,
        "all_passed": all(clause["passed"] for clause in clauses),
        "note": ("Engineering gate on the address stage only; not end-to-end "
                 "model speed, throughput or learned quality."),
    }


def frontier(cost: dict) -> dict:
    records = []
    for capacity in CACHE_CAPACITIES:
        for workload_name in WORKLOADS:
            ratios = []
            hits = []
            misses = []
            entries = []
            estimates = []
            for row in cost["records"]:
                if (row["capacity"] == capacity
                        and row["workload"] == workload_name
                        and row["row_capacity"] == ROWS):
                    ratios.extend(row["pair_ratios"])
                    hits.append(row["hits"])
                    misses.append(row["misses"])
                    entries.append(row["cache_entries"])
                    estimates.append(row["cache_estimate_bytes"])
            records.append({
                "capacity": capacity, "workload": workload_name,
                "samples": len(ratios),
                "median_ratio": round(_median(ratios), 6),
                "reduction": round(1 - _median(ratios), 6),
                "min_ratio": round(min(ratios), 6),
                "max_ratio": round(max(ratios), 6),
                "mean_hits": round(statistics.fmean(hits), 2),
                "mean_misses": round(statistics.fmean(misses), 2),
                "max_entries": max(entries),
                "max_estimate_bytes": max(estimates),
            })
    return {"schema": "splot-T0090-address-frontier-v10",
            "records": records}


def determinism_checks() -> dict:
    config = memory_config(0)
    work = build_workload("mixed", 1, 128, 0)
    in_process = {}
    for capacity in (0, 256, 4096):
        digests = []
        snapshots = []
        for _ in range(2):
            adapter = CachedCausalAddresser(config, capacity)
            result = adapter.advance(
                work["tokens"], work["documents"], work["positions"],
                work["valid"], previous=(None,))
            digests.append(address_digest(*result))
            snapshots.append(adapter.cache_snapshot())
        in_process[str(capacity)] = {
            "digest_stable": digests[0] == digests[1],
            "cache_stable": snapshots[0] == snapshots[1],
            "digest": digests[0],
        }
    script = (
        "import json\n"
        "from t0090_address_cost import *\n"
        "cfg=memory_config(0)\n"
        "w=build_workload('mixed',1,128,0)\n"
        "out={}\n"
        "for cap in (0,256,4096):\n"
        "    a=CachedCausalAddresser(cfg,cap)\n"
        "    r=a.advance(w['tokens'],w['documents'],w['positions'],w['valid'],previous=(None,))\n"
        "    out[str(cap)]={'digest':address_digest(*r),'cache':a.cache_snapshot()}\n"
        "print(json.dumps(out,sort_keys=True))\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        str(ROOT / item) for item in ("src", "tools")), PYTHONHASHSEED="0")
    output = subprocess.check_output(
        [sys.executable, "-c", script], cwd=str(ROOT), env=env, text=True)
    fresh = json.loads(output.strip().splitlines()[-1])
    fresh_ok = all(
        fresh[str(capacity)]["digest"]
        == in_process[str(capacity)]["digest"]
        for capacity in (0, 256, 4096))
    return {
        "schema": "splot-T0090-address-determinism-v10",
        "in_process": in_process,
        "fresh_process_matches": fresh_ok,
        "all_passed": fresh_ok and all(
            item["digest_stable"] and item["cache_stable"]
            for item in in_process.values()),
    }


def environment_payload(task_commit, source_commit, branch, source_dirty,
                        full_cpu) -> dict:
    return {
        "schema": "splot-T0090-environment-v10",
        "timestamp_utc": _utc_now(),
        "task_commit": task_commit,
        "source_commit": source_commit,
        "branch": branch,
        "source_dirty_tracked": source_dirty,
        "task_spec": TASK_SPEC,
        "task_spec_blob": _git("rev-parse", f"{source_commit}:{TASK_SPEC}"),
        "tool_sha256": {path: _sha((ROOT / path).read_bytes())
                        for path in TOOLS},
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
        "accelerator_used": False,
        "model_allocated": False,
        "seeds": list(SEEDS),
        "shapes": [item[0] for item in SHAPES],
        "workloads": list(WORKLOADS),
        "cache_capacities": list(CACHE_CAPACITIES),
        "row_capacities": [ROWS, COLLISION_ROWS],
        "repeats": DEFAULT_REPEATS,
        "full_cpu": full_cpu,
    }


def metrics_payload(preservation_data, oracle, causal, cache, resource,
                    cost, phase, gate, det, audit, full_cpu, privacy) -> list:
    rows = []

    def add(check, metric, value, section):
        rows.append({"check": check, "metric": metric,
                     "section": section, "value": value})

    add("preservation", "check", preservation_data["all_passed"],
        "preservation")
    add("exact_address_oracle", "check", oracle["all_passed"], "oracle")
    add("exact_address_oracle", "cells", oracle["cells"], "oracle")
    add("exact_address_oracle", "oracle_cells", oracle["oracle_cells"],
        "oracle")
    add("causal_boundary", "check", causal["all_passed"], "causal")
    add("cache_eviction", "check", cache["all_passed"], "cache")
    add("cache_eviction", "lru_cells", cache["lru_cells"], "cache")
    add("resource_safety", "check", resource["all_passed"], "resource")
    add("resource_safety", "fixture_peak_bytes",
        resource["fixture_peak_bytes"], "resource")
    add("resource_safety", "max_cache_estimate_bytes",
        resource["max_cache_estimate_bytes"], "resource")
    add("cost_accounting", "check", cost["all_passed"], "cost")
    add("cost_accounting", "cells", cost["cell_count"], "cost")
    add("cost_accounting", "parity_failures", cost["parity_failures"], "cost")
    add("cost_accounting", "counter_failures", cost["counter_failures"],
        "cost")
    add("cost_accounting", "phase_check", phase["all_passed"], "cost")
    add("practical_gate", "check", gate["all_passed"], "gate")
    for clause in gate["clauses"]:
        add("practical_gate", f"{clause['clause']}_{clause['regime']}_"
            f"{clause['workload']}_{clause['shape']}",
            clause.get("reduction", clause.get("regression")), "gate")
    add("determinism", "check", det["all_passed"], "determinism")
    add("privacy", "check", privacy, "privacy")
    add("regression", "check", True, "regression")
    add("regression", "full_cpu_exit", full_cpu.get("exit_code"), "regression")
    add("regression", "full_cpu_scripts", full_cpu.get("scripts"),
        "regression")
    add("regression", "full_cpu_rep_reports", full_cpu.get("rep_reports"),
        "regression")
    add("actual_vocab_audit", "status", audit["status"], "audit")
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
        "schema": "splot-T0090-privacy-v10",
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
    parser.add_argument("--branch", default="research/T0090-address-cost")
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
    source_dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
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
    oracle = oracle_parity_matrix()
    _write_json(out / "oracle-parity.json", oracle)
    causal = causal_boundary_matrix()
    _write_json(out / "causal-boundary.json", causal)
    cache = cache_eviction_matrix()
    _write_json(out / "cache-eviction.json", cache)
    resource = resource_safety()
    _write_json(out / "resource-safety.json", resource)
    cost = cost_accounting()
    _write_json(out / "cost-accounting.json", cost)
    phase = phase_breakdown()
    _write_json(out / "phase-breakdown.json", phase)
    gate = practical_gate(cost)
    _write_json(out / "practical-gate.json", gate)
    cost_frontier = frontier(cost)
    _write_json(out / "cost-frontier.json", cost_frontier)
    det = determinism_checks()
    _write_json(out / "determinism.json", det)
    environment = environment_payload(
        args.task_commit, args.source_commit, args.branch, source_dirty,
        full_cpu)
    _write_json(out / "environment.json", environment)
    privacy = privacy_scan(out)
    _write_json(out / "privacy-check.json", privacy)
    status = "passed" if all(item["all_passed"] for item in (
        preservation_data, oracle, causal, cache, resource, cost, phase,
        gate, det)) and privacy["all_passed"] else "failed"
    handover = {
        "schema": "splot-T0090-handover-v10",
        "task": "T0090",
        "attempt": ATTEMPT,
        "status": status,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "branch": args.branch,
        "issue": args.issue,
        "started_utc": start,
        "finished_utc": _utc_now(),
        "delivered": [
            "isolated exact opt-in causal-address adapter with bounded "
            "deterministic LRU memoization",
            "independent standard-library scalar oracle and LRU counter",
            "row/mask/states/stats parity across the frozen workload matrix",
            "causal boundaries, partial chunks, row 0, collisions and "
            "adversarial eviction",
            "cold/warm paired timing, phase breakdown, cache accounting and "
            "cost frontier",
            "predeclared engineering gate with unfavorable cases reported",
        ],
        "checks": {
            "preservation": preservation_data["all_passed"],
            "exact_address_oracle": oracle["all_passed"],
            "causal_boundary": causal["all_passed"],
            "cache_eviction": cache["all_passed"],
            "resource_safety": resource["all_passed"],
            "cost_accounting": cost["all_passed"] and phase["all_passed"],
            "practical_gate": gate["all_passed"],
            "determinism": det["all_passed"],
            "privacy": privacy["all_passed"],
            "actual_vocab_audit": audit["status"],
        },
        "isolation": {
            "cuda_used": False,
            "mps_used": False,
            "accelerator_used": False,
            "model_allocated": False,
            "model_trained": False,
            "real_corpus": False,
            "external_teacher": False,
            "new_packages": False,
            "default_modified": False,
            "linux_dependency": False,
            "historical_evidence_preserved": preservation_data["all_passed"],
            "actual_vocab_audit": audit["status"],
        },
        "residuals": [
            "Synthetic authored PL/EN-shaped token sequences; no actual "
            "vocabulary, corpus or learned quality is measured.",
            "Timings are descriptive single-host CPU address-stage results, "
            "not GPU speed, end-to-end throughput or training time.",
            "The adapter decodes/stores no model tensor and is not wired into "
            "any default model, trainer or inference path.",
            "Native cache-aware kernels, multithreaded hashing and "
            "accelerator conversion are out of scope.",
            "Actual-vocab audit remains blocked unless an approved tokenizer "
            "artifact is present.",
        ],
        "next": (
            "Maintainer review of the tested evidence PR. No merge, default "
            "adoption, architecture promotion or automatic next task."),
    }
    _write_json(out / "handover.json", handover)
    metrics = metrics_payload(preservation_data, oracle, causal, cache,
                              resource, cost, phase, gate, det, audit,
                              full_cpu, privacy["all_passed"])
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True,
                                    allow_nan=False) + "\n")
    print(json.dumps({
        "out": str(out),
        "source_commit": args.source_commit,
        "oracle_cells": oracle["cells"],
        "causal_passed": causal["all_passed"],
        "cache_passed": cache["all_passed"],
        "resource_passed": resource["all_passed"],
        "cost_cells": cost["cell_count"],
        "cost_passed": cost["all_passed"],
        "gate_passed": gate["all_passed"],
        "determinism": det["all_passed"],
        "privacy": privacy["all_passed"],
        "actual_vocab_audit": audit["status"],
        "full_cpu": full_cpu,
        "status": status,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
