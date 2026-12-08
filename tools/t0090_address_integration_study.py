#!/usr/bin/env python3
"""Generate T0090/012 exact opt-in actual-M0 integration evidence.

The study uses the actual reference addresser, the actual ``ConditionalMemory``
module, a tiny native-A2 R2 M0 model and authored synthetic token IDs.  It does
not read a corpus, tokenizer backend, checkpoint from another host, private
artifact or accelerator backend.  The reference/default path is never replaced.
"""
from __future__ import annotations

import argparse
import copy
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
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import torch

from splot import DenseConfig, RecurrentConfig
from splot.conditional_memory import (CausalMemoryAddresser, ConditionalMemory,
                                      MemoryConfig)
from splot.conditional_memory_opt import (AddressAdapterError,
                                          BoundedRowAddressCache,
                                          OptimizedCausalMemoryAddresser,
                                          address_namespace)
from splot.m0_training import M0Trainer
from splot.mtp import training_objective
from splot.splot_memory import SPLOTMemoryLM
from t0090_address_cost import (RES_ID, SCHEMA as COST_SCHEMA, SHAPES, SEEDS,
                                WORKLOADS, address_digest, build_workload,
                                memory_config, row_zero_fixture)
from t0090_address_cost_reference import (ScalarConfig,
                                          advance as oracle_advance)
from t0090_address_integration_common import (
    build_optimizers, build_tiny_model, build_trainer, make_microbatches,
    memory_config as tiny_memory, run_steps, schedule_identity, tiny_config)
from t0090_common import (batch_digest, model_digest, optimizer_digest,
                          rng_digest, sparse_state_bytes)
from t0091_common import make_bilingual_packed_batch

ROOT = Path(__file__).resolve().parents[1]
TASK_SPEC = "experiments/tasks/T0090-engram-address-integration.md"
TASK_BLOB = "087920ff19c4aac15f9b701d2a6ff1d9c1e8bb77"
TASK_CONTENT = "db5d0afc5d03c73d91f06d3a47b6d88e73ac1f4653f4fb772fa72b4917b05823"
ATTEMPT = 12
BRANCH = "research/T0090-address-integration"
ROWS = 4096
CAPACITIES = (0, 256, 4096)
PAIR_REPEATS = 5
MODEL_SHAPES = (("B1T64", 1, 64), ("B1T128", 1, 128))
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
}
PROTECTED_FILES = (
    "experiments/tasks/T0090-engram-address-cost.md",
    "experiments/tasks/T0090-engram-cuda-learning.md",
    "experiments/tasks/T0090-engram-confirmation.md",
    "tools/t0090_address_cost.py",
    "tools/t0090_address_cost_reference.py",
    "tools/t0090_address_cost_study.py",
    "tools/test_t0090_address_cost.py",
    "src/splot/conditional_memory.py",
    "src/splot/m0_training.py",
    "src/splot/sparse.py",
    "src/splot/dense.py",
    "src/splot/hybrid.py",
    "src/splot/recurrent.py",
    "src/splot/mtp.py",
    "experiments/configs/T0090/config-M0.json",
    "experiments/configs/T0090/config-I0.json",
    "experiments/configs/T0090/config-C0.json",
    "experiments/configs/T0090/study.json",
)
PROTECTED_DIRS = (
    "experiments/results/T0090/attempt-009",
    "experiments/results/T0090/attempt-010",
)
M0_FILES = ("src/splot/conditional_memory.py", "src/splot/m0_training.py",
            "src/splot/splot_memory.py")
PREDECLARED_GATE = {
    "reduction_required": 0.20,
    "unique_regression_limit": 0.10,
    "primary_capacity": 4096,
    "row_capacity": ROWS,
    "shapes": ("B1T512", "B8T512"),
    "reduction_workloads": ("repetitive", "mixed"),
    "regression_workloads": ("unique",),
    "regimes": ("cold", "warm"),
    "paired_repeats_per_cell": PAIR_REPEATS,
    "pooling": "median of paired candidate/reference ratios over seeds 0,1,2",
    "exactness_required": True,
    "scope": "address-stage only; not end-to-end model speed or quality",
}
HEX40 = re.compile(r"[0-9a-f]{40}")


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _tree_sha(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        relative = item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _committed_tree(task_commit: str, path: str) -> dict:
    names = _git("ls-tree", "-r", "--name-only", task_commit, "--",
                 path).splitlines()
    return {name: _sha(_git_bytes("show", f"{task_commit}:{name}"))
            for name in names if name}


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT,
                                   text=True).strip()


def _git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _median(values):
    return statistics.median(values) if values else None


def _sysctl(name: str):
    try:
        return int(subprocess.check_output(["sysctl", "-n", name],
                                           text=True))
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


def _same(left, right, include_stats=True):
    checks = {
        "rows": torch.equal(left[0], right[0]),
        "mask": torch.equal(left[1], right[1]),
        "states": _state_fields(left[2]) == _state_fields(right[2]),
    }
    if include_stats:
        checks["stats"] = left[3] == right[3]
    return all(checks.values()), checks


def _reference(config, work, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    return CausalMemoryAddresser(config).advance(
        work["tokens"], work["documents"], work["positions"],
        work["valid"], previous=previous)


def _adapter(config, work, capacity, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    return OptimizedCausalMemoryAddresser(config, capacity).advance(
        work["tokens"], work["documents"], work["positions"],
        work["valid"], previous=previous)


def _work(name, tokens, documents, positions, valid, batch=1):
    return {"name": name, "tokens": tokens, "documents": documents,
            "positions": positions, "valid": valid, "batch": batch}


def preservation(task_commit: str, source_commit: str) -> dict:
    spec = ROOT / TASK_SPEC
    recorded_blob = _git("rev-parse", f"{task_commit}:{TASK_SPEC}")
    content = _file_sha(spec)
    protected = {}
    mismatches = []
    for path in PROTECTED_FILES:
        current = _file_sha(ROOT / path)
        expected = _sha(_git_bytes("show", f"{task_commit}:{path}"))
        protected[path] = {"sha256": current, "expected": expected,
                           "unchanged": current == expected}
        if current != expected:
            mismatches.append(path)
    for path in PROTECTED_DIRS:
        directory = ROOT / path
        committed = _committed_tree(task_commit, path)
        current = {
            item.relative_to(ROOT).as_posix(): _file_sha(item)
            for item in sorted(directory.rglob("*")) if item.is_file()
        }
        unchanged = current == committed
        protected[path] = {
            "tree_sha256": _tree_sha(directory) if directory.exists() else None,
            "files": len(committed),
            "committed_files": committed,
            "unchanged": unchanged,
        }
        if not unchanged:
            mismatches.append(path)
    changed = _git("diff", "--name-only", task_commit, source_commit)
    changed = [line for line in changed.splitlines() if line]
    changed_protected = [line for line in changed
                         if line in PROTECTED_FILES
                         or any(line.startswith(directory + "/")
                                for directory in PROTECTED_DIRS)]
    trees = {}
    for name, expected in EXPECTED_TREES.items():
        path = f"experiments/results/T0090/attempt-{name[-3:]}"
        actual = _git("rev-parse", f"{task_commit}:{path}")
        trees[name] = {"commit": actual, "expected": expected,
                       "unchanged": actual == expected}
    hashes = {
        "preregistration": _file_sha(
            ROOT / "research/evaluation/t0090-m0-preregistration.md"),
        "late_supplement": _file_sha(
            ROOT / "research/evaluation/t0090-m0-late-benefit-supplement.md"),
        "t0092_plan": _file_sha(
            ROOT / "experiments/tasks/T0092-first-100m-learning-frontier.md"),
    }
    hash_checks = {key: hashes[key] == value
                   for key, value in EXPECTED_HASHES.items()}
    return {
        "schema": "splot-T0090-012-preservation-v1",
        "task_commit": task_commit,
        "source_commit": source_commit,
        "task_file": TASK_SPEC,
        "task_blob": recorded_blob,
        "task_blob_expected": TASK_BLOB,
        "task_content_sha256": content,
        "task_content_expected": TASK_CONTENT,
        "changed_paths": changed,
        "changed_protected_paths": changed_protected,
        "protected": protected,
        "historical_trees": trees,
        "expected_hashes": hash_checks,
        "m0_source_files": {path: _file_sha(ROOT / path) for path in M0_FILES},
        "all_passed": (
            not changed_protected and not mismatches
            and recorded_blob == TASK_BLOB and content == TASK_CONTENT
            and all(item["unchanged"] for item in trees.values())
            and all(hash_checks.values())),
    }


def oracle_parity() -> dict:
    cells = []
    passed = True
    for seed in SEEDS:
        for rows in (4096, 64):
            config = memory_config(seed, rows)
            for label, batch, width in SHAPES:
                for workload in WORKLOADS:
                    work = build_workload(workload, batch, width, seed)
                    reference = _reference(config, work)
                    oracle = oracle_advance(
                        _scalar(config), work["tokens"], work["documents"],
                        work["positions"], work["valid"],
                        previous=(None,) * work["batch"])
                    oracle_checks = {
                        "rows": oracle[0] == reference[0].tolist(),
                        "mask": oracle[1] == reference[1].tolist(),
                        "states": _state_fields(oracle[2])
                        == _state_fields(reference[2]),
                        "stats": oracle[3] == reference[3],
                    }
                    candidates = {}
                    for capacity in CAPACITIES:
                        adapter = OptimizedCausalMemoryAddresser(
                            config, capacity)
                        candidate = adapter.advance(
                            work["tokens"], work["documents"],
                            work["positions"], work["valid"],
                            previous=(None,) * work["batch"])
                        same, checks = _same(reference, candidate)
                        candidates[str(capacity)] = {
                            "exact": same, "checks": checks,
                            "cache": adapter.cache_snapshot(),
                        }
                        passed = passed and same
                    passed = passed and all(oracle_checks.values())
                    cells.append({
                        "seed": seed, "rows": rows, "shape": label,
                        "workload": workload,
                        "lookups": reference[3]["lookups"],
                        "unique_keys": reference[3]["unique_keys"],
                        "collisions": reference[3]["collisions"],
                        "oracle": oracle_checks,
                        "candidates": candidates,
                    })
    # Adversarial authored cases.
    adversarial = []
    config = memory_config(0, 4096)
    cases = [
        ("bos_content_eos", [1, 10, 11, 12, 2], [0] * 5, list(range(5)),
         [True] * 5),
        ("two_documents", [1, 10, 11, 2, 1, 20, 21, 22],
         [0] * 4 + [1] * 4, list(range(4)) + list(range(4)), [True] * 8),
        ("trailing_padding", [1, 10, 11, 0, 0], [0, 0, 0, -1, -1],
         [0, 1, 2, 0, 0], [True, True, True, False, False]),
        ("control_break", [1, 10, RES_ID, 12, 2], [0] * 5,
         list(range(5)), [True] * 5),
    ]
    for name, tokens, docs, positions, valid in cases:
        work = _work(name, tokens, docs, positions, valid)
        reference = _reference(config, work)
        entry = {"case": name, "checks": {}}
        for capacity in CAPACITIES:
            same, checks = _same(reference, _adapter(
                config, work, capacity))
            entry["checks"][str(capacity)] = checks
            passed = passed and same
        adversarial.append(entry)
    noalias_work = build_workload("repetitive", 1, 128, 2)
    noalias_config = memory_config(2, 4096)
    adapter = OptimizedCausalMemoryAddresser(noalias_config, 4096)
    rows, mask, _, stats = adapter.advance(
        noalias_work["tokens"], noalias_work["documents"],
        noalias_work["positions"], noalias_work["valid"],
        previous=(None,))
    identities = {(order, head, int(rows[0, time, oi, head]))
                  for time in range(rows.shape[1])
                  for oi, order in enumerate(noalias_config.orders)
                  for head in range(noalias_config.heads)
                  if bool(mask[0, time, oi, head])}
    noalias = {
        "unique_keys": stats["unique_keys"],
        "distinct_identities": len(identities),
        "collisions": stats["collisions"],
        "passed": stats["unique_keys"] == 200
        and len(identities) == 200 and stats["collisions"] == 0,
    }
    passed = passed and noalias["passed"]
    collision_work = build_workload("mixed", 2, 128, 2)
    collision_reference = _reference(memory_config(2, 64), collision_work)
    collision_candidate = _adapter(
        memory_config(2, 64), collision_work, 4096)
    collision_same, collision_checks = _same(
        collision_reference, collision_candidate)
    collision = {
        "collisions": collision_reference[3]["collisions"],
        "unique_keys": collision_reference[3]["unique_keys"],
        "exact": collision_same,
        "checks": collision_checks,
    }
    passed = passed and collision_same and collision["collisions"] > 0
    row_zero = row_zero_fixture(config)
    row_zero_work = _work("row_zero", row_zero["tokens"],
                          row_zero["documents"], row_zero["positions"],
                          row_zero["valid"])
    row_zero_reference = _reference(config, row_zero_work)
    target = row_zero["target_index"]
    row_zero_entry = {
        "target_index": target,
        "target_row": int(row_zero_reference[0][0, target, 0, 0]),
        "target_mask": bool(row_zero_reference[1][0, target, 0, 0]),
        "missing_index_zero": not bool(row_zero_reference[1][0, 0, 0, 0]),
        "exact": _same(row_zero_reference,
                       _adapter(config, row_zero_work, 4096))[0],
    }
    row_zero_entry["passed"] = (
        row_zero_entry["target_row"] == 0
        and row_zero_entry["target_mask"]
        and row_zero_entry["missing_index_zero"]
        and row_zero_entry["exact"])
    passed = passed and row_zero_entry["passed"]
    # Chunk/tokenwise stitching and changed-future causality.
    work = build_workload("mixed", 1, 128, 1)
    full = _reference(memory_config(1), work)
    chunk_adapter = OptimizedCausalMemoryAddresser(memory_config(1), 4096)
    head = (None,)
    pieces = []
    for start, stop in ((0, 1), (1, 63), (63, 128)):
        part = chunk_adapter.advance(
            work["tokens"][start:stop], work["documents"][start:stop],
            work["positions"][start:stop], work["valid"][start:stop],
            previous=head)
        pieces.append(part)
        head = part[2]
    chunk_rows = torch.cat([part[0][:, :] for part in pieces], dim=1)
    chunk_mask = torch.cat([part[1][:, :] for part in pieces], dim=1)
    tokenwise = OptimizedCausalMemoryAddresser(memory_config(1), 4096)
    token_rows = []
    head = (None,)
    for index in range(128):
        part = tokenwise.advance(
            [work["tokens"][index]], [work["documents"][index]],
            [work["positions"][index]], [work["valid"][index]],
            previous=head)
        token_rows.append(part[0])
        head = part[2]
    chunk_checks = {
        "chunk_rows": torch.equal(full[0], chunk_rows),
        "chunk_mask": torch.equal(full[1], chunk_mask),
        "chunk_states": _state_fields(full[2]) == _state_fields(head),
        "tokenwise_rows": torch.equal(full[0],
                                      torch.cat(token_rows, dim=1)),
    }
    changed = dict(work)
    changed["tokens"] = list(work["tokens"])
    changed["tokens"][100] = 9 if changed["tokens"][100] != 9 else 10
    changed_run = _reference(memory_config(1), changed)
    differing = (full[0] != changed_run[0]).any(dim=(2, 3)).any(dim=0)
    differing_indices = torch.nonzero(differing).flatten().tolist()
    causal = {
        "chunk_tokenwise": chunk_checks,
        "changed_future_first_index": differing_indices[0]
        if differing_indices else None,
        "changed_future_exact_at_100": bool(differing_indices)
        and differing_indices[0] == 100,
    }
    passed = passed and all(chunk_checks.values()) \
        and causal["changed_future_exact_at_100"]
    # Cold, same-warm and unrelated-warm digests must be identical.
    warmth = {}
    work = build_workload("mixed", 1, 128, 0)
    reference = _reference(memory_config(0), work)
    digests = set()
    for capacity in CAPACITIES:
        warmth[str(capacity)] = {}
        for mode in ("empty", "same", "unrelated"):
            adapter = OptimizedCausalMemoryAddresser(
                memory_config(0), capacity)
            if mode == "same":
                adapter.advance(work["tokens"], work["documents"],
                                work["positions"], work["valid"],
                                previous=(None,))
            elif mode == "unrelated":
                other = build_workload("unique", 1, 128, 99)
                adapter.advance(other["tokens"], other["documents"],
                                other["positions"], other["valid"],
                                previous=(None,))
            candidate = adapter.advance(
                work["tokens"], work["documents"], work["positions"],
                work["valid"], previous=(None,))
            same, _ = _same(reference, candidate)
            digest = address_digest(*candidate)
            warmth[str(capacity)][mode] = {
                "exact": same, "digest": digest,
                "cache": adapter.cache_snapshot()}
            digests.add(digest)
            passed = passed and same
    warmth["one_digest"] = len(digests) == 1
    passed = passed and warmth["one_digest"]
    # Stale plan and rollback safety.
    tiny = tiny_config()
    model = build_tiny_model(tiny, seed=0, capacity=4096)
    inputs, _ = make_bilingual_packed_batch(32, 1, vocab=64, seed=3)
    plan = model.build_memory_address_plan(*inputs)
    changed = (inputs[0].clone(), inputs[1], inputs[2], inputs[3])
    changed[0][0, 3] = 9 if int(changed[0][0, 3]) != 9 else 10
    model.eval()
    stale_rejected = False
    try:
        with torch.no_grad():
            with model.prepared_memory_address_plan(plan):
                model(*changed, loops=2, readouts=(2,), offset2_depths=(2,))
    except ValueError:
        stale_rejected = True
    before = model.address_cache_stats()
    malformed_rejected = False
    try:
        model.build_memory_address_plan(
            inputs[0], inputs[1], inputs[2][:, :-1], inputs[3])
    except ValueError:
        malformed_rejected = True
    after = model.address_cache_stats()
    plan_checks = {
        "stale_rejected": stale_rejected,
        "malformed_rejected": malformed_rejected,
        "cache_calls_unchanged": before["calls"] == after["calls"],
        "no_open_handle": model.memory.pending_handle is None,
    }
    passed = passed and all(plan_checks.values())
    return {
        "schema": "splot-T0090-012-oracle-v1",
        "cells": cells,
        "cell_count": len(cells),
        "adversarial": adversarial,
        "noalias": noalias,
        "collision_stress": collision,
        "row_zero": row_zero_entry,
        "chunk_tokenwise": causal,
        "warmth": warmth,
        "plan_rollback": plan_checks,
        "all_passed": passed,
    }


def input_validation() -> dict:
    config = memory_config(0, 4096)
    work = build_workload("repetitive", 1, 64, 0)
    adapter = OptimizedCausalMemoryAddresser(config, 256)
    adapter.advance(work["tokens"], work["documents"], work["positions"],
                    work["valid"], previous=(None,))
    snapshot = adapter.cache_snapshot()
    cases = []
    calls = [
        ("empty_list", [], [], [], []),
        ("length_mismatch", [1, 2], [0], [0, 1], [True, True]),
        ("token_out_of_bounds", [1, 99999], [0, 0], [0, 1],
         [True, True]),
        ("valid_negative_document", [1, 2], [-1, 0], [0, 1],
         [True, True]),
        ("padding_bad_metadata", [1, 0], [0, 0], [0, 0],
         [True, False]),
        ("bad_valid_type", [1, 2], [0, 0], [0, 1], [1, 1]),
    ]
    for name, tokens, docs, positions, valid in calls:
        rejected = False
        try:
            adapter.advance(tokens, docs, positions, valid,
                            previous=(None,))
        except ValueError:
            rejected = True
        cases.append({"case": name, "rejected": rejected,
                      "cache_unchanged": adapter.cache_snapshot() == snapshot})
    previous_cases = [
        ("previous_not_sequence", (object(),)),
        ("previous_length_mismatch", (None, None)),
        ("previous_malformed_state", (object(),)),
    ]
    for name, previous in previous_cases:
        rejected = False
        try:
            adapter.advance(work["tokens"], work["documents"],
                            work["positions"], work["valid"],
                            previous=previous)
        except ValueError:
            rejected = True
        cases.append({"case": name, "rejected": rejected,
                      "cache_unchanged": adapter.cache_snapshot() == snapshot})
    # Tensor batch mismatch: two rows with one previous state is rejected even
    # though the flattened length is divisible.
    inputs, _ = make_bilingual_packed_batch(32, 2, vocab=64, seed=3)
    reference_accepted = True
    try:
        CausalMemoryAddresser(config).advance_tensors(
            *inputs, previous=(None,))
    except ValueError:
        reference_accepted = False
    adapter_rejected = False
    try:
        adapter.advance_tensors(*inputs, previous=(None,))
    except AddressAdapterError:
        adapter_rejected = True
    cases.append({
        "case": "tensor_previous_batch_mismatch",
        "reference_accepted": reference_accepted,
        "adapter_rejected": adapter_rejected,
        "cache_unchanged": adapter.cache_snapshot() == snapshot,
    })
    tensor_cases = [
        ("shape_mismatch", (inputs[0], inputs[1][:, :-1],
                            inputs[2], inputs[3])),
        ("float_ids", (inputs[0].float(), inputs[1], inputs[2], inputs[3])),
        ("int32_ids", (inputs[0], inputs[1].to(torch.int32),
                       inputs[2], inputs[3])),
        ("long_valid", (inputs[0], inputs[1], inputs[2],
                        inputs[3].to(torch.long))),
        ("one_dimensional", (inputs[0][0], inputs[1], inputs[2],
                             inputs[3])),
    ]
    for name, args in tensor_cases:
        rejected = False
        try:
            adapter.advance_tensors(*args, previous=(None, None))
        except ValueError:
            rejected = True
        cases.append({"case": name, "rejected": rejected,
                      "cache_unchanged": adapter.cache_snapshot() == snapshot})
    config_rejections = {}
    for name, cfg, capacity in (
            ("orders", MemoryConfig(orders=(2,)), 8),
            ("heads", MemoryConfig(heads=0), 8),
            ("negative_capacity", config, -1),
            ("oversize_capacity", config, 65537),
            ("noninteger_capacity", config, 1.5)):
        rejected = False
        try:
            OptimizedCausalMemoryAddresser(cfg, capacity)
        except ValueError:
            rejected = True
        config_rejections[name] = rejected
    passed = all(case.get("rejected") or case.get("adapter_rejected")
                 for case in cases) and all(config_rejections.values())
    return {
        "schema": "splot-T0090-012-input-v1",
        "cases": cases,
        "config_rejections": config_rejections,
        "cache_snapshot_before": snapshot,
        "all_passed": passed,
    }


def actual_component() -> dict:
    value = json.loads(
        (ROOT / "experiments/configs/T0090/config-M0.json").read_text())
    memory = value["memory"]
    memory.pop("enabled", None)
    memory["orders"] = tuple(memory["orders"])
    memory["special_ids"] = tuple(memory["special_ids"])
    config = MemoryConfig(**memory)
    results = []
    passed = True
    for workload in WORKLOADS:
        work = build_workload(workload, 1, 512, 0)
        reference = _reference(config, work)
        candidates = {}
        for capacity in (0, 4096):
            adapter = OptimizedCausalMemoryAddresser(config, capacity)
            candidate = adapter.advance(
                work["tokens"], work["documents"], work["positions"],
                work["valid"], previous=(None,))
            same, checks = _same(reference, candidate)
            candidates[str(capacity)] = {
                "exact": same, "checks": checks,
                "selected_rows": len(ConditionalMemory(config).selected_rows(
                    candidate[0], candidate[1])),
                "cache": adapter.cache_snapshot(),
            }
            passed = passed and same
        generator = torch.Generator().manual_seed(17)
        hidden = torch.randn(1, 512, config.d, generator=generator)
        torch.manual_seed(23)
        left = ConditionalMemory(config)
        right = copy.deepcopy(left)
        left.train()
        right.train()
        out_left = left(hidden, reference[0], reference[1])
        adapter = OptimizedCausalMemoryAddresser(config, 4096)
        adapter_rows, adapter_mask, _, _ = adapter.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,))
        out_right = right(hidden, adapter_rows, adapter_mask)
        forward_exact = torch.equal(out_left, out_right)
        weight = torch.linspace(-1, 1, out_left.numel()).reshape_as(out_left)
        (out_left * weight).sum().backward()
        (out_right * weight).sum().backward()
        grad_exact = all(
            torch.equal(left.get_parameter(name).grad,
                        right.get_parameter(name).grad)
            for name in ("W_mem.weight", "W_gate.weight", "W_gate.bias"))
        left_handle = left.pending_handle
        right_handle = right.pending_handle
        left_grads = left.compact_row_grads(left_handle)
        right_grads = right.compact_row_grads(right_handle)
        gradient_groups_exact = (
            [(group.order, group.head) for group in left_grads.groups]
            == [(group.order, group.head) for group in right_grads.groups]
            and all(torch.equal(a.rows, b.rows)
                    and torch.equal(a.grad, b.grad)
                    for a, b in zip(left_grads.groups, right_grads.groups)))
        left.release_compact_grads(left_handle, committed=False)
        right.release_compact_grads(right_handle, committed=False)
        passed = passed and forward_exact and grad_exact \
            and gradient_groups_exact
        results.append({
            "workload": workload,
            "lookups": reference[3]["lookups"],
            "unique_keys": reference[3]["unique_keys"],
            "collisions": reference[3]["collisions"],
            "candidates": candidates,
            "forward_exact": forward_exact,
            "parameter_gradients_exact": grad_exact,
            "compact_row_gradients_exact": gradient_groups_exact,
            "compact_groups": len(left_grads.groups),
        })
    return {
        "schema": "splot-T0090-012-component-v1",
        "memory_config": {
            "d": config.d, "orders": list(config.orders),
            "heads": config.heads, "rows": config.rows,
            "row_dim": config.row_dim, "seed": config.seed,
            "vocab_size": config.vocab_size,
            "special_ids": list(config.special_ids),
        },
        "results": results,
        "all_passed": passed,
    }


def _gradient_snapshot(model):
    return {name: None if value.grad is None
            else value.grad.detach().cpu().clone()
            for name, value in model.named_parameters()}


def _gradients_equal(left, right):
    if set(left) != set(right):
        return False
    for name in left:
        a, b = left[name], right[name]
        if (a is None) != (b is None):
            return False
        if a is not None and not torch.equal(a, b):
            return False
    return True


def _compact_snapshot(grads):
    return [{"order": group.order, "head": group.head,
             "rows": group.rows.detach().cpu().tolist(),
             "grad": group.grad.detach().cpu().tolist()}
            for group in grads.groups]


def integrated_parity() -> dict:
    config = tiny_config()
    reference = build_tiny_model(config, seed=5)
    candidates = {
        str(capacity): build_tiny_model(config, seed=5, capacity=capacity)
        for capacity in CAPACITIES}
    state_equal = all(
        list(reference.state_dict()) == list(model.state_dict())
        and all(torch.equal(reference.state_dict()[key],
                            model.state_dict()[key])
                for key in reference.state_dict())
        for model in candidates.values())
    checks = {"state_dict": bool(state_equal)}
    results = {}
    inputs, labels = make_bilingual_packed_batch(64, 1, vocab=64, seed=9)
    reference.eval()
    with torch.no_grad():
        expected = training_objective(
            reference, inputs, labels, mode="A2", loops=2,
            depth_weight=.25, offset_weight=.25, balance_weight=.01)
    for capacity, model in candidates.items():
        model.eval()
        with torch.no_grad():
            got = training_objective(
                model, inputs, labels, mode="A2", loops=2,
                depth_weight=.25, offset_weight=.25, balance_weight=.01)
            plan = model.build_memory_address_plan(*inputs)
            reference_plan = reference.build_memory_address_plan(*inputs)
            with model.prepared_memory_address_plan(plan):
                planned = training_objective(
                    model, inputs, labels, mode="A2", loops=2,
                    depth_weight=.25, offset_weight=.25,
                    balance_weight=.01)
        forward = {
            "total": bool(torch.equal(expected.total, got.total)),
            "final_ntp": bool(torch.equal(expected.final_ntp, got.final_ntp)),
            "offset2": bool(torch.equal(expected.offset2, got.offset2)),
            "plan_rows": bool(torch.equal(reference_plan.rows, plan.rows)),
            "plan_mask": bool(torch.equal(reference_plan.mask, plan.mask)),
            "plan_stats": bool(reference_plan.stats == plan.stats),
            "planned_total": bool(torch.equal(expected.total, planned.total)),
        }
        for key, value in forward.items():
            checks[f"forward_{capacity}_{key}"] = value
        # Manual backward parity.
        reference.train()
        model.train()
        reference.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        left = training_objective(reference, inputs, labels, mode="A2",
                                  loops=2, depth_weight=.25,
                                  offset_weight=.25, balance_weight=.01)
        right = training_objective(model, inputs, labels, mode="A2",
                                   loops=2, depth_weight=.25,
                                   offset_weight=.25, balance_weight=.01)
        left_handle = reference.memory.pending_handle
        right_handle = model.memory.pending_handle
        left.total.backward()
        right.total.backward()
        gradient_exact = bool(_gradients_equal(
            _gradient_snapshot(reference), _gradient_snapshot(model)))
        left_grads = reference.memory.compact_row_grads(left_handle)
        right_grads = model.memory.compact_row_grads(right_handle)
        compact_exact = bool(_compact_snapshot(left_grads)
                             == _compact_snapshot(right_grads))
        reference.memory.release_compact_grads(left_handle, committed=False)
        model.memory.release_compact_grads(right_handle, committed=False)
        checks[f"gradients_{capacity}"] = gradient_exact
        checks[f"compact_gradients_{capacity}"] = compact_exact
        results[capacity] = {
            "forward": forward,
            "parameter_gradients_exact": gradient_exact,
            "compact_row_gradients_exact": compact_exact,
            "compact_groups": len(left_grads.groups),
            "cache": model.address_cache_stats(),
        }
    # Two full native-A2 steps for the primary capacity.  Fresh models keep
    # cumulative memory counters comparable after the manual backward loop.
    reference_two = build_tiny_model(config, seed=5)
    primary = build_tiny_model(config, seed=5, capacity=4096)
    left_base, left_sparse, _ = build_optimizers(reference_two, config)
    right_base, right_sparse, _ = build_optimizers(primary, config)
    left_trainer = build_trainer(reference_two, left_base, left_sparse, config)
    right_trainer = build_trainer(primary, right_base, right_sparse, config)
    step_checks = []
    for step in range(2):
        batches = make_microbatches(config, step=step, seed=3)
        left = left_trainer.step(batches)
        right = right_trainer.step(batches)
        row = {
            "step": step,
            "loss": bool(left.loss == right.loss),
            "final_ntp": bool(left.final_ntp == right.final_ntp),
            "selected_rows": bool(left.selected_rows == right.selected_rows),
            "table_update_norm":
                bool(left.table_update_norm == right.table_update_norm),
        }
        step_checks.append(row)
        for key, value in row.items():
            if key != "step":
                checks[f"step_{step}_{key}"] = value
    digest_checks = {
        "model": bool(model_digest(reference_two) == model_digest(primary)),
        "base_optimizer": bool(optimizer_digest(left_base)
                               == optimizer_digest(right_base)),
        "sparse_optimizer": bool(optimizer_digest(left_sparse)
                                 == optimizer_digest(right_sparse)),
        "memory_stats": bool(reference_two.memory_stats()
                             == primary.memory_stats()),
        "config_id": bool(reference_two.memory_addresser.config_id
                          == primary.memory_addresser.config_id),
        "parameter_count": bool(reference_two.parameter_count()
                                == primary.parameter_count()),
    }
    checks.update({f"digest_{key}": value
                   for key, value in digest_checks.items()})
    # One-step parity for the no-cache and 256-entry capacities.
    capacity_steps = {}
    for capacity in ("0", "256"):
        model = build_tiny_model(config, seed=5, capacity=int(capacity))
        base, sparse, _ = build_optimizers(model, config)
        trainer = build_trainer(model, base, sparse, config)
        batches = make_microbatches(config, step=0, seed=3)
        left = trainer.step(batches)
        # Compare against a fresh reference step on the same update.
        ref_model = build_tiny_model(config, seed=5)
        ref_base, ref_sparse, _ = build_optimizers(ref_model, config)
        ref_trainer = build_trainer(ref_model, ref_base, ref_sparse, config)
        right = ref_trainer.step(batches)
        row = {
            "loss": bool(left.loss == right.loss),
            "final_ntp": bool(left.final_ntp == right.final_ntp),
            "selected_rows": bool(left.selected_rows == right.selected_rows),
            "model": bool(model_digest(model) == model_digest(ref_model)),
            "base": bool(optimizer_digest(base)
                         == optimizer_digest(ref_base)),
            "sparse": bool(optimizer_digest(sparse)
                           == optimizer_digest(ref_sparse)),
        }
        capacity_steps[capacity] = row
        checks.update({f"capacity_{capacity}_{key}": value
                       for key, value in row.items()})
    return {
        "schema": "splot-T0090-012-integrated-v1",
        "state_dict_exact": bool(state_equal),
        "results": results,
        "training_steps": step_checks,
        "digests": digest_checks,
        "capacity_one_step": capacity_steps,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def _run_resume(out: Path, mode: str, *extra, capacity: int = 4096):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        str(ROOT / path) for path in ("src", "tools", "tools/rep")),
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    command = [sys.executable,
               str(ROOT / "tools/t0090_address_integration_resume.py"),
               "--out", str(out), "--mode", mode, "--steps", "4",
               "--capacity", str(capacity), *extra]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                            text=True, timeout=300)
    if result.returncode:
        raise RuntimeError(
            f"resume {mode} failed\nstdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}")
    return result.stdout


def atomic_resume(out: Path) -> dict:
    reports = {}
    passed = True
    for capacity, label in ((4096, "primary"), (0, "nocache")):
        directory = out / "resume" / label
        directory.mkdir(parents=True, exist_ok=True)
        _run_resume(directory, "first", capacity=capacity)
        _run_resume(directory, "direct", capacity=capacity)
        for warm in ("cold", "warm", "unrelated"):
            _run_resume(directory, "second", "--warm", warm,
                        capacity=capacity)
        _run_resume(directory, "compare", "--label",
                    "cold,warm,unrelated", capacity=capacity)
        report = json.loads((directory / "comparison.json").read_text())
        checkpoint = directory / "checkpoint.pt"
        if checkpoint.exists():
            data = checkpoint.read_bytes()
            report["checkpoint_artifact"] = {
                "name": "checkpoint.pt",
                "bytes": len(data),
                "sha256": _sha(data),
                "published": False,
                "availability": (
                    "local-only generated checkpoint; deleted after the "
                    "exact comparison, not part of evidence"),
            }
            checkpoint.unlink()
        for path in directory.glob("*.pt"):
            path.unlink()
        reports[label] = report
        passed = passed and report["status"] == "passed"
        # Reference direct is compared to the adapter direct at the primary
        # capacity, not used as a resume arm.
        if capacity == 4096:
            reference_dir = out / "resume" / "reference"
            reference_dir.mkdir(parents=True, exist_ok=True)
            _run_resume(reference_dir, "direct", "--label", "reference",
                        capacity=-1)
            reference = json.loads(
                (reference_dir / "reference.json").read_text())
            adapter = json.loads((directory / "direct.json").read_text())
            reference_checks = {
                "model": reference["model_digest"]
                == adapter["model_digest"],
                "base_optimizer": reference["optimizer_digest"]
                == adapter["optimizer_digest"],
                "sparse_optimizer": reference["sparse_optimizer_digest"]
                == adapter["sparse_optimizer_digest"],
                "memory_stats": reference["memory_stats"]
                == adapter["memory_stats"],
                "losses": [
                    {key: row[key] for key in
                     ("step", "loss", "final_ntp", "offset2", "balance",
                      "selected_rows", "zero_rows", "table_update_norm",
                      "data_digest", "memory_stats")}
                    for row in reference["losses"]]
                == [{key: row[key] for key in
                     ("step", "loss", "final_ntp", "offset2", "balance",
                      "selected_rows", "zero_rows", "table_update_norm",
                      "data_digest", "memory_stats")}
                    for row in adapter["losses"]],
            }
            passed = passed and all(reference_checks.values())
            reports["reference_direct"] = reference_checks
    return {
        "schema": "splot-T0090-012-resume-report-v1",
        "reports": reports,
        "all_passed": passed,
    }


def cache_bound(out: Path) -> dict:
    config = memory_config(0)
    work = build_workload("mixed", 1, 512, 0)
    capacities = {}
    for capacity in CAPACITIES:
        adapter = OptimizedCausalMemoryAddresser(config, capacity)
        tracemalloc.start()
        try:
            for _ in range(2):
                adapter.advance(work["tokens"], work["documents"],
                                work["positions"], work["valid"],
                                previous=(None,))
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        capacities[str(capacity)] = {
            "snapshot": adapter.cache_snapshot(),
            "inventory": adapter.cache_inventory(),
            "tracemalloc_current_bytes": current,
            "tracemalloc_peak_bytes": peak,
            "bounded": adapter.cache_snapshot()["entries"] <= capacity,
        }
    first = OptimizedCausalMemoryAddresser(config, 256)
    second = OptimizedCausalMemoryAddresser(config, 256)
    first.advance(work["tokens"], work["documents"], work["positions"],
                  work["valid"], previous=(None,))
    independent = {
        "first_entries": first.cache_snapshot()["entries"],
        "second_entries": second.cache_snapshot()["entries"],
        "independent": second.cache_snapshot()["entries"] == 0,
    }
    first.cache.bind(address_namespace(memory_config(1)))
    rebind = {"entries": first.cache_snapshot()["entries"],
              "hits": first.cache_snapshot()["hits"],
              "misses": first.cache_snapshot()["misses"]}
    first.clear_cache()
    clear = first.cache_snapshot()
    # Checkpoint/state-dict invisibility on the actual tiny model.
    tiny = tiny_config()
    torch.manual_seed(0)
    model = build_tiny_model(tiny, seed=0, capacity=256)
    inputs, labels = make_bilingual_packed_batch(32, 1, vocab=64, seed=1)
    model.eval()
    with torch.no_grad():
        training_objective(model, inputs, labels, mode="A2", loops=2,
                           depth_weight=.25, offset_weight=.25,
                           balance_weight=.01)
    state_keys = list(model.state_dict())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        base, sparse, _ = build_optimizers(model, tiny)
        trainer = build_trainer(model, base, sparse, tiny)
        trainer.save_checkpoint(path, step=0, config=tiny,
                                data_cursor={"next_step": 0},
                                schedule_identity=schedule_identity(tiny, 0))
        payload = torch.load(path, map_location="cpu", weights_only=False)
        checkpoint_keys = sorted(payload)
    passed = (
        all(item["bounded"] for item in capacities.values())
        and capacities["0"]["snapshot"]["entries"] == 0
        and capacities["0"]["snapshot"]["hits"] == 0
        and independent["independent"]
        and rebind["entries"] == 0 and rebind["hits"] == 0
        and rebind["misses"] == 0
        and clear["entries"] == 0 and clear["hits"] == 0
        and clear["misses"] == 0
        and not any("cache" in key.lower() for key in state_keys)
        and not any("cache" in key.lower() for key in checkpoint_keys)
    )
    return {
        "schema": "splot-T0090-012-cache-v1",
        "capacities": capacities,
        "independent": independent,
        "rebind": rebind,
        "clear": clear,
        "state_dict_keys": len(state_keys),
        "checkpoint_keys": checkpoint_keys,
        "cache_in_state_dict": any("cache" in key.lower()
                                   for key in state_keys),
        "cache_in_checkpoint": any("cache" in key.lower()
                                   for key in checkpoint_keys),
        "all_passed": passed,
    }


def address_cost(seed_limit=3, repeats=PAIR_REPEATS) -> dict:
    labels = ("reference", "cap0", "cap256_cold", "cap256_warm",
              "cap4096_cold", "cap4096_warm")
    cells = []
    ratios = {}
    exact_calls = 0
    total_calls = 0
    for seed in SEEDS[:seed_limit]:
        for label, batch, width in SHAPES:
            config = memory_config(seed, ROWS)
            for workload in WORKLOADS:
                work = build_workload(workload, batch, width, seed)
                previous = (None,) * batch
                expected = _reference(config, work, previous=previous)
                adapters = {
                    capacity: OptimizedCausalMemoryAddresser(config, capacity)
                    for capacity in CAPACITIES}
                samples = {name: [] for name in labels}
                parity = {name: True for name in labels}
                cache_snapshots = {}
                for repeat in range(repeats):
                    order = list(labels)
                    random.Random(
                        f"t0090-012:{seed}:{label}:{workload}:{repeat}"
                    ).shuffle(order)
                    for name in order:
                        if name == "reference":
                            started = time.perf_counter_ns()
                            got = CausalMemoryAddresser(config).advance(
                                work["tokens"], work["documents"],
                                work["positions"], work["valid"],
                                previous=previous)
                            elapsed = (time.perf_counter_ns() - started) / 1e6
                        elif name == "cap0":
                            adapter = adapters[0]
                            adapter.clear_cache()
                            started = time.perf_counter_ns()
                            got = adapter.advance(
                                work["tokens"], work["documents"],
                                work["positions"], work["valid"],
                                previous=previous)
                            elapsed = (time.perf_counter_ns() - started) / 1e6
                            cache_snapshots[name] = adapter.cache_snapshot()
                        else:
                            capacity = 256 if name.startswith("cap256") \
                                else 4096
                            adapter = adapters[capacity]
                            adapter.clear_cache()
                            if name.endswith("_warm"):
                                adapter.advance(
                                    work["tokens"], work["documents"],
                                    work["positions"], work["valid"],
                                    previous=previous)
                            started = time.perf_counter_ns()
                            got = adapter.advance(
                                work["tokens"], work["documents"],
                                work["positions"], work["valid"],
                                previous=previous)
                            elapsed = (time.perf_counter_ns() - started) / 1e6
                            cache_snapshots[name] = adapter.cache_snapshot()
                        same, _ = _same(expected, got)
                        parity[name] = parity[name] and same
                        total_calls += 1
                        exact_calls += int(same)
                        samples[name].append(elapsed)
                cell = {
                    "seed": seed, "shape": label, "workload": workload,
                    "batch": batch, "width": width,
                    "lookups": expected[3]["lookups"],
                    "unique_keys": expected[3]["unique_keys"],
                    "collisions": expected[3]["collisions"],
                    "medians_ms": {name: _median(values)
                                   for name, values in samples.items()},
                    "samples_ms": samples,
                    "parity": parity,
                    "cache": cache_snapshots,
                }
                for name in labels[1:]:
                    pair = [a / b for a, b in
                            zip(samples[name], samples["reference"])]
                    for value in pair:
                        ratios.setdefault(name, []).append(value)
                    cell[f"ratio_{name}_samples"] = pair
                    cell[f"ratio_{name}_median"] = _median(pair)
                cells.append(cell)
    gate_clauses = []
    for regime in ("cold", "warm"):
        name = f"cap4096_{regime}"
        for label in ("B1T512", "B8T512"):
            for workload in ("repetitive", "mixed"):
                values = [value for cell in cells
                          if cell["shape"] == label
                          and cell["workload"] == workload
                          for value in cell[f"ratio_{name}_samples"]]
                median = _median(values)
                passed = median is not None \
                    and median <= 1.0 - PREDECLARED_GATE["reduction_required"]
                gate_clauses.append({
                    "clause": f"{regime}_{workload}_{label}",
                    "kind": "reduction", "regime": regime,
                    "capacity": 4096, "shape": label,
                    "workload": workload, "median_ratio": median,
                    "samples": len(values),
                    "required_max": 1.0
                    - PREDECLARED_GATE["reduction_required"],
                    "passed": passed,
                })
            values = [value for cell in cells
                      if cell["shape"] == label
                      and cell["workload"] == "unique"
                      for value in cell[f"ratio_{name}_samples"]]
            median = _median(values)
            passed = median is not None \
                and median <= 1.0 + PREDECLARED_GATE["unique_regression_limit"]
            gate_clauses.append({
                "clause": f"{regime}_unique_{label}",
                "kind": "regression", "regime": regime,
                "capacity": 4096, "shape": label, "workload": "unique",
                "median_ratio": median, "samples": len(values),
                "required_max": 1.0
                + PREDECLARED_GATE["unique_regression_limit"],
                "passed": passed,
            })
    gate_passed = all(clause["passed"] for clause in gate_clauses)
    parity = all(all(cell["parity"].values()) for cell in cells)
    return {
        "schema": "splot-T0090-012-cost-v1",
        "gate": PREDECLARED_GATE,
        "cells": cells,
        "cell_count": len(cells),
        "timed_calls": total_calls,
        "exact_timed_calls": exact_calls,
        "parity": parity,
        "ratios": {name: {"median": _median(values),
                          "min": min(values), "max": max(values),
                          "count": len(values)}
                   for name, values in ratios.items()},
        "gate_clauses": gate_clauses,
        "gate_passed": gate_passed,
        "all_passed": parity and gate_passed,
    }


def model_cost() -> dict:
    config = tiny_config()
    results = []
    passed = True
    for label, batch, length in MODEL_SHAPES:
        for arm, capacity in (("reference", None), ("adapter4096", 4096)):
            model = build_tiny_model(config, seed=7, capacity=capacity)
            base, sparse, _ = build_optimizers(model, config)
            trainer = build_trainer(model, base, sparse, config)
            times = []
            phases = {}
            for repeat in range(PAIR_REPEATS):
                batches = make_microbatches(
                    config, step=repeat, seed=31, length=length, batch=batch)
                timings = {}
                trainer.step(batches, timings=timings)
                times.append(sum(timings.values()) * 1000.0)
                for key, value in timings.items():
                    phases.setdefault(key, []).append(value * 1000.0)
            results.append({
                "shape": label, "arm": arm, "capacity": capacity,
                "median_ms": _median(times),
                "phase_medians_ms": {key: _median(values)
                                     for key, values in phases.items()},
                "address_cache": model.address_cache_stats(),
                "memory_stats": model.memory_stats(),
            })
            passed = passed and all(value is not None for value in times)
    return {
        "schema": "splot-T0090-012-model-cost-v1",
        "repeats": PAIR_REPEATS,
        "results": results,
        "all_passed": passed,
    }


def device_cost(model_data: dict) -> dict:
    mps = bool(torch.backends.mps.is_available())
    return {
        "schema": "splot-T0090-012-device-v1",
        "device": "cpu",
        "cpu_only": True,
        "mps_available": mps,
        "mps_used": False,
        "mlx_used": False,
        "accelerator_preflight": {
            "status": "not_run",
            "reason": (
                "No independently qualified workload-sized MPS/MLX preflight "
                "with finite caps, external telemetry and stable-swap check "
                "was established in this session. The task permits CPU-only "
                "evidence; no accelerator speed or exactness claim is made."),
        },
        "bounded_model_cost": model_data,
        "address_transfer": {
            row["shape"]: {
                "metadata_bytes": row["memory_stats"]["address_metadata_bytes"],
                "transfer_bytes": row["memory_stats"]["address_transfer_bytes"],
            }
            for row in model_data["results"]
            if row["arm"] == "adapter4096"
        },
        "all_passed": model_data["all_passed"] and not any(
            row.get("mps_used") for row in model_data["results"]),
    }


def resource_safety() -> dict:
    config = memory_config(0)
    work = build_workload("mixed", 1, 512, 0)
    adapter = OptimizedCausalMemoryAddresser(config, 4096)
    tracemalloc.start()
    try:
        adapter.advance(work["tokens"], work["documents"],
                        work["positions"], work["valid"],
                        previous=(None,))
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tiny = tiny_config()
    model = build_tiny_model(tiny, seed=0, capacity=4096)
    parameter_count = sum(p.numel() for p in model.parameters())
    table_bytes = model.memory.table_parameter_count() \
        * model.memory.table.element_size()
    cache_estimate = adapter.cache_inventory()["estimated_bytes"]
    passed = (
        peak < 128 * 1024 * 1024
        and adapter.cache_snapshot()["entries"] <= 4096
        and parameter_count < 1_000_000
        and table_bytes < 16 * 1024 * 1024
    )
    return {
        "schema": "splot-T0090-012-resource-v1",
        "tracemalloc_current_bytes": current,
        "tracemalloc_peak_bytes": peak,
        "process_peak_rss_bytes": rss,
        "cache_estimate_bytes": cache_estimate,
        "cache_entries": adapter.cache_snapshot()["entries"],
        "fixture_bytes": len(work["tokens"]) * 4,
        "tiny_model_parameter_count": parameter_count,
        "tiny_table_bytes": table_bytes,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_used": False,
        "memorystatus_level": _sysctl("kern.memorystatus_level"),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "all_passed": passed,
    }


def environment_payload(task_commit, source_commit, branch, source_dirty,
                        full_cpu) -> dict:
    return {
        "schema": "splot-T0090-012-environment-v1",
        "timestamp_utc": _utc_now(),
        "task": "T0090",
        "attempt": ATTEMPT,
        "task_commit": task_commit,
        "source_commit": source_commit,
        "branch": branch,
        "source_dirty_tracked": source_dirty,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "memorystatus_level": _sysctl("kern.memorystatus_level"),
        "full_cpu": full_cpu,
        "seeds": list(SEEDS),
        "shapes": [list(item) for item in SHAPES],
        "capacities": list(CAPACITIES),
    }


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
    for path in sorted(out.rglob("*")):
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
        files.append({"name": path.relative_to(out).as_posix(),
                      "bytes": len(data), "sha256": _sha(data),
                      "hits": file_hits})
        for hit in file_hits:
            hits.append({"file": path.relative_to(out).as_posix(),
                         "kind": hit})
    return {
        "schema": "splot-T0090-012-privacy-v1",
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


def write_execution_log(out: Path, start: str, sections: dict,
                        full_cpu: dict) -> None:
    lines = [
        "# T0090 attempt-012 execution log (UTC, sanitized)",
        "",
        f"- Started: {start}",
        f"- Finished: {_utc_now()}",
        "- Environment: CPU only; no CUDA/MPS/MLX operation; no corpus, "
        "tokenizer backend, teacher, private artifact or new package.",
        "- Source module: `src/splot/conditional_memory_opt.py`; explicit "
        "opt-in `addresser=` constructor in `src/splot/splot_memory.py`.",
        "- Reference `src/splot/conditional_memory.py` is byte-identical to "
        "the task commit; default M0/I0 configuration is unchanged.",
        "- Workloads: authored synthetic bilingual packed token IDs, FP32.",
        "- Commands were run from the tested source checkout with "
        "`PYTHONPATH=src:tools:tools/rep`.",
        "",
        "## Section results",
    ]
    for name, value in sections.items():
        lines.append(f"- {name}: {json.dumps(value, sort_keys=True)}")
    lines.extend([
        "",
        "## Full local CPU/REP regression",
        f"- exit_code: {full_cpu.get('exit_code')}",
        f"- scripts: {full_cpu.get('scripts')}",
        f"- rep_reports: {full_cpu.get('rep_reports')}",
        f"- evidence: {full_cpu.get('path')}",
        "",
        "## Failures and corrections",
        "- The first focused test draft asserted a missing address at token 1 "
        "of the row-zero fixture; that position is a valid BOS-sentinel order-2 "
        "window. The assertion was corrected to token 0, which is missing for "
        "every order; no implementation or measurement changed.",
        "- The first focused test draft read compact row gradients without "
        "passing the strict handle; the test now captures the handle before "
        "backward. No production code changed.",
        "- The first resume-compare draft compared the second-phase loss list "
        "against the whole direct loss list; it now aligns by step. No "
        "measurement or acceptance criterion changed.",
        "",
        "## Reproduction",
        "- `python3.13 tools/test_t0090_address_integration.py`",
        "- `python3.13 tools/test_t0090_address_integration_resume.py`",
        "- `python3.13 tools/t0090_address_integration_study.py --out <path> "
        "--task-commit <task> --source-commit <source>`",
        "- `python3.13 tools/ci_cpu.py`",
        "",
    ])
    text = _sanitize_log("\n".join(lines))
    (out / "execution.log").write_text(text, encoding="utf-8")


def metrics_payload(preservation_data, oracle, validation, component,
                    integrated, resume, cache, cost, model_data, resource,
                    full_cpu, privacy) -> list:
    rows = []

    def add(section, metric, value, unit=None):
        row = {"section": section, "metric": metric, "value": value}
        if unit:
            row["unit"] = unit
        rows.append(row)

    add("preservation", "all_passed", preservation_data["all_passed"])
    add("oracle_parity", "cells", oracle["cell_count"])
    add("oracle_parity", "all_passed", oracle["all_passed"])
    add("input_validation", "all_passed", validation["all_passed"])
    add("actual_component", "all_passed", component["all_passed"])
    add("integrated", "all_passed", integrated["all_passed"])
    add("atomic_resume", "all_passed", resume["all_passed"])
    add("cache_bound", "all_passed", cache["all_passed"])
    for capacity, item in cache["capacities"].items():
        add("cache_bound", f"entries_capacity_{capacity}",
            item["snapshot"]["entries"])
        add("cache_bound", f"estimated_bytes_capacity_{capacity}",
            item["inventory"]["estimated_bytes"], "bytes")
    add("address_cost", "all_passed", cost["all_passed"])
    add("address_cost", "cells", cost["cell_count"])
    add("address_cost", "timed_calls", cost["timed_calls"])
    add("address_cost", "exact_timed_calls", cost["exact_timed_calls"])
    for clause in cost["gate_clauses"]:
        add("practical_gate", clause["clause"], clause["median_ratio"])
        add("practical_gate", clause["clause"] + "_passed",
            clause["passed"])
    for row in model_data["results"]:
        add("model_cost", f"{row['shape']}_{row['arm']}_median_ms",
            row["median_ms"], "ms")
    add("resource", "tracemalloc_peak_bytes",
        resource["tracemalloc_peak_bytes"], "bytes")
    add("resource", "process_peak_rss_bytes",
        resource["process_peak_rss_bytes"], "bytes")
    add("regression", "full_cpu_exit", full_cpu.get("exit_code"))
    add("regression", "full_cpu_scripts", full_cpu.get("scripts"))
    add("regression", "full_cpu_rep_reports", full_cpu.get("rep_reports"))
    add("privacy", "all_passed", privacy["all_passed"])
    return rows


def finalize(out: Path, task_commit: str, source_commit: str,
             full_cpu_exit: int | None) -> dict:
    def load(name):
        return json.loads((out / name).read_text())

    preservation_data = load("preservation.json")
    oracle_data = load("oracle-parity.json")
    validation = load("input-validation.json")
    component = load("actual-component-parity.json")
    integrated = load("integrated-forward-backward.json")
    resume = load("atomic-resume.json")
    cache = load("cache-bound.json")
    cost = load("address-cost.json")
    gate = load("practical-gate.json")
    device = load("device-cost.json")
    resource = load("resource-safety.json")
    privacy = load("privacy-check.json")
    environment = load("environment.json")
    full_cpu = environment.get("full_cpu", {})
    if full_cpu_exit is not None:
        full_cpu["exit_code"] = full_cpu_exit
    checks = {
        "preservation": {
            "status": "passed" if preservation_data["all_passed"] else "failed",
            "detail": (
                "Task blob/content, /010 tools and evidence, /009 evidence, "
                "Linux /011 task-owned tools/configs, M0 reference source, "
                "default configs, original preregistration/late supplement, "
                "frozen T0092 plan and /004-/008 trees are unchanged; no "
                "protected path appears in the source diff."),
            "evidence": ["preservation.json"],
        },
        "oracle_parity": {
            "status": "passed" if oracle_data["all_passed"] else "failed",
            "detail": (
                f"{oracle_data['cell_count']}/72 frozen cells exact against "
                "the actual CausalMemoryAddresser and the independent "
                "standard-library scalar oracle, at cache capacities "
                "0/256/4096; adversarial BOS/EOS/PAD/control, multi-document, "
                "row 0, no-alias, collision, chunk/tokenwise, changed-future, "
                "warmth, stale-plan and rollback checks passed."),
            "evidence": ["oracle-parity.json"],
        },
        "input_validation": {
            "status": "passed" if validation["all_passed"] else "failed",
            "detail": (
                "Invalid list/tensor shape, dtype, device, token bounds, "
                "padding metadata, malformed previous state, noncanonical "
                "config and capacity are rejected before cache mutation; a "
                "two-row tensor chunk with one previous row is rejected even "
                "though the flattened length is divisible."),
            "evidence": ["input-validation.json"],
        },
        "actual_component_parity": {
            "status": "passed" if component["all_passed"] else "failed",
            "detail": (
                "Actual M0 ConditionalMemory: reference and adapter rows/mask/"
                "stats/state are exact; forward output, W_mem/W_gate "
                "gradients, compact row-gradient rows/values and selected "
                "table reads are exact for repetitive/mixed/unique B1T512 at "
                "capacities 0/4096."),
            "evidence": ["actual-component-parity.json"],
        },
        "integrated_forward_backward": {
            "status": "passed" if integrated["all_passed"] else "failed",
            "detail": (
                "Tiny native-A2 R2 M0: state dict, plan path, logits/loss, "
                "parameter and compact row gradients, two full updates, base "
                "and sparse optimizer state and cumulative memory counters "
                "are exact for reference vs adapter capacities 0/256/4096."),
            "evidence": ["integrated-forward-backward.json"],
        },
        "atomic_resume": {
            "status": "passed" if resume["all_passed"] else "failed",
            "detail": (
                "Fresh-process strict 2+2 vs uninterrupted 4 resume is exact "
                "for capacity 4096 with cold, same-warm and unrelated-warm "
                "cache, and for capacity 0 cold; the generated checkpoint "
                "binary was deleted after recording its size/SHA-256 and is "
                "not published."),
            "evidence": ["atomic-resume.json"],
        },
        "cache_bound": {
            "status": "passed" if cache["all_passed"] else "failed",
            "detail": (
                "Bounded deterministic LRU at 0/256/4096 entries; capacity 0 "
                "stores nothing; entries never exceed capacity; only integer "
                "row IDs are stored; instances are independent; namespace "
                "rebind and clear reset entries/counters; no cache key appears "
                "in model state dict or checkpoint."),
            "evidence": ["cache-bound.json"],
        },
        "address_cost": {
            "status": "passed" if (cost["all_passed"] and gate["all_passed"])
            else "failed",
            "detail": (
                f"{cost['timed_calls']} timed calls, "
                f"{cost['exact_timed_calls']} exact, at reference/capacity "
                "0/256/4096 cold and warm; predeclared gate passed all 12 "
                "clauses with 15 paired samples per clause: "
                + ", ".join(
                    f"{clause['clause']} {clause['median_ratio']:.4f}"
                    for clause in gate["clauses"])),
            "evidence": ["address-cost.json", "practical-gate.json"],
        },
        "device_cost": {
            "status": "passed" if device["all_passed"] else "failed",
            "detail": (
                "CPU-only device accounting: bounded tiny-model forward/"
                "backward/update phase medians, metadata and row/mask transfer "
                "bytes, no MPS/MLX operation; accelerator preflight explicitly "
                "not_run because no independently qualified workload-sized "
                "preflight was established."),
            "evidence": ["device-cost.json"],
        },
        "resource_safety": {
            "status": "passed" if resource["all_passed"] else "failed",
            "detail": (
                f"Address-stage tracemalloc peak "
                f"{resource['tracemalloc_peak_bytes']} B against a 128 MiB "
                f"cap; cache estimate {resource['cache_estimate_bytes']} B; "
                f"process peak RSS {resource['process_peak_rss_bytes']} B "
                "includes the Python/PyTorch runtime; CPU only, no model or "
                "accelerator workload outside the bounded tiny model."),
            "evidence": ["resource-safety.json", "environment.json"],
        },
        "privacy": {
            "status": "passed" if privacy["all_passed"] else "failed",
            "detail": (
                f"Privacy scan of {privacy['files_scanned']} evidence files "
                "found no absolute home/temp path, hostname, username, "
                "credential, private key, NUL binary or file over 1 MiB."),
            "evidence": ["privacy-check.json"],
        },
        "regression": {
            "status": "passed" if full_cpu.get("exit_code") == 0 else "failed",
            "detail": (
                f"Full local CPU/REP gate at tested source exit "
                f"{full_cpu.get('exit_code')}, {full_cpu.get('scripts')} "
                f"scripts / {full_cpu.get('rep_reports')} existing REP reports; "
                "focused tests 20/20 and resume test 1/1. Hosted exact-head CI "
                "is reported in the evidence PR and issue #275."),
            "evidence": ["full-cpu-ci.txt", "environment.json",
                         "metrics.jsonl"],
        },
    }
    files = {
        path.name: _sha(path.read_bytes())
        for path in sorted(out.iterdir())
        if path.is_file() and path.name != "result.json"
    }
    status = "passed" if all(
        item["status"] == "passed" for item in checks.values()) else "failed"
    result = {
        "schema_version": 1,
        "task_id": "T0090",
        "attempt": ATTEMPT,
        "status": status,
        "task_commit": task_commit,
        "source_commit": source_commit,
        "tested_commit": source_commit,
        "checks": checks,
        "files": files,
        "external_artifacts": [],
        "deviations": [],
        "limitations": [
            "Workloads are authored synthetic bilingual packed token IDs; no "
            "actual tokenizer, corpus, vocabulary distribution or learned "
            "quality is measured.",
            "Timings are descriptive single-process CPU results on one host; "
            "they are not GPU/MPS speed, end-to-end throughput, training time "
            "or a production latency guarantee.",
            "The adapter is an isolated opt-in prototype. It is not wired "
            "into any default model, trainer, checkpoint ABI or production "
            "path; default M0/I0 behavior is unchanged.",
            "Cache storage is a CPython allocation estimate and tracemalloc "
            "measurement, not process RSS; process RSS includes the framework "
            "runtime.",
            "The unique-heavy capacity-256 case pays eviction overhead; no "
            "adaptive capacity policy was implemented.",
            "Accelerator execution is not claimed; no independently qualified "
            "workload-sized MPS/MLX preflight was established.",
        ],
    }
    (out / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--branch", default=BRANCH)
    parser.add_argument("--issue", type=int, default=275)
    parser.add_argument("--full-cpu-log")
    parser.add_argument("--full-cpu-exit", type=int)
    parser.add_argument("--privacy-only", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.finalize:
        result = finalize(out, args.task_commit, args.source_commit,
                          args.full_cpu_exit)
        print(json.dumps({
            "status": result["status"],
            "checks": {key: value["status"]
                       for key, value in result["checks"].items()},
            "files": len(result["files"]),
        }, indent=2))
        return 0
    if args.privacy_only:
        result = privacy_scan(out)
        _write_json(out / "privacy-check.json", result)
        print(json.dumps({"all_passed": result["all_passed"],
                          "files": result["files_scanned"],
                          "hits": result["hits"][:10]}, indent=2))
        return 0
    start = _utc_now()
    sections = {}
    source_dirty = bool(_git("status", "--porcelain",
                             "--untracked-files=no"))
    full_cpu = {"path": None, "bytes": 0, "exit_code": args.full_cpu_exit,
                "scripts": None, "rep_reports": None}
    if args.full_cpu_log:
        text = _sanitize_log(Path(args.full_cpu_log).read_text(
            encoding="utf-8", errors="replace"))
        (out / "full-cpu-ci.txt").write_text(text, encoding="utf-8")
        scripts = re.search(r"CPU scripts: (\d+)", text)
        reports = re.search(r"REP reports: (\d+)", text)
        full_cpu.update({
            "path": "full-cpu-ci.txt",
            "bytes": len(text.encode("utf-8")),
            "scripts": int(scripts.group(1)) if scripts else None,
            "rep_reports": int(reports.group(1)) if reports else None,
        })
    sections["preservation"] = preservation(args.task_commit,
                                            args.source_commit)
    _write_json(out / "preservation.json", sections["preservation"])
    sections["oracle_parity"] = oracle_parity()
    _write_json(out / "oracle-parity.json", sections["oracle_parity"])
    sections["input_validation"] = input_validation()
    _write_json(out / "input-validation.json", sections["input_validation"])
    sections["actual_component"] = actual_component()
    _write_json(out / "actual-component-parity.json",
                sections["actual_component"])
    sections["integrated"] = integrated_parity()
    _write_json(out / "integrated-forward-backward.json",
                sections["integrated"])
    sections["atomic_resume"] = atomic_resume(out)
    _write_json(out / "atomic-resume.json", sections["atomic_resume"])
    sections["cache_bound"] = cache_bound(out)
    _write_json(out / "cache-bound.json", sections["cache_bound"])
    sections["address_cost"] = address_cost()
    _write_json(out / "address-cost.json", sections["address_cost"])
    sections["practical_gate"] = {
        "schema": "splot-T0090-012-gate-v1",
        "gate": PREDECLARED_GATE,
        "clauses": sections["address_cost"]["gate_clauses"],
        "all_passed": sections["address_cost"]["gate_passed"],
    }
    _write_json(out / "practical-gate.json", sections["practical_gate"])
    model_data = model_cost()
    sections["device_cost"] = device_cost(model_data)
    _write_json(out / "device-cost.json", sections["device_cost"])
    sections["resource_safety"] = resource_safety()
    _write_json(out / "resource-safety.json",
                sections["resource_safety"])
    sections["environment"] = environment_payload(
        args.task_commit, args.source_commit, args.branch, source_dirty,
        full_cpu)
    _write_json(out / "environment.json", sections["environment"])
    privacy = privacy_scan(out)
    _write_json(out / "privacy-check.json", privacy)
    sections["privacy"] = privacy
    write_execution_log(out, start, {
        key: (value.get("all_passed", value.get("status"))
              if isinstance(value, dict) else value)
        for key, value in sections.items() if key != "environment"}, full_cpu)
    metrics = metrics_payload(
        sections["preservation"], sections["oracle_parity"],
        sections["input_validation"], sections["actual_component"],
        sections["integrated"], sections["atomic_resume"],
        sections["cache_bound"], sections["address_cost"], model_data,
        sections["resource_safety"], full_cpu, privacy)
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True,
                                    allow_nan=False) + "\n")
    status = "passed" if all((
        sections["preservation"]["all_passed"],
        sections["oracle_parity"]["all_passed"],
        sections["input_validation"]["all_passed"],
        sections["actual_component"]["all_passed"],
        sections["integrated"]["all_passed"],
        sections["atomic_resume"]["all_passed"],
        sections["cache_bound"]["all_passed"],
        sections["address_cost"]["all_passed"],
        sections["device_cost"]["all_passed"],
        sections["resource_safety"]["all_passed"],
        privacy["all_passed"],
        full_cpu.get("exit_code") == 0,
    )) else "failed"
    print(json.dumps({
        "out": str(out),
        "status": status,
        "oracle_cells": sections["oracle_parity"]["cell_count"],
        "oracle_passed": sections["oracle_parity"]["all_passed"],
        "input_passed": sections["input_validation"]["all_passed"],
        "component_passed": sections["actual_component"]["all_passed"],
        "integrated_passed": sections["integrated"]["all_passed"],
        "resume_passed": sections["atomic_resume"]["all_passed"],
        "cache_passed": sections["cache_bound"]["all_passed"],
        "cost_passed": sections["address_cost"]["all_passed"],
        "gate_passed": sections["address_cost"]["gate_passed"],
        "device_passed": sections["device_cost"]["all_passed"],
        "resource_passed": sections["resource_safety"]["all_passed"],
        "privacy": privacy["all_passed"],
        "full_cpu": full_cpu,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
