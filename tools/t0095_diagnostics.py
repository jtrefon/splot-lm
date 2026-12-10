"""T0095 pooled validation, capability and expert-utilization diagnostics."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0086_production_adapter as production
import t0092_capability as capability
import t0092_eval as evaluation
import t0095_common as common
from splot.moe import routing_summary

LN2 = math.log(2)
EXPERT_RE = re.compile(r"^(?P<layer>.*)\.experts\.(?P<expert>[0-9]+)\.")


def evaluate_stream(model, root, manifest_sha, config, *, device,
                    oracle_samples=0, routing_blocks=8, split="validation"):
    dataset = bridge.V4Dataset.open(root, manifest_sha)
    report = evaluation.evaluate_validation(
        model, dataset, config, device=device, batch_size=4,
        oracle_samples=oracle_samples, routing_blocks=routing_blocks)
    report["split"] = split
    report["manifest_sha256"] = manifest_sha
    return report


def _merge_counts(target, source):
    for key, value in source.items():
        if isinstance(value, (int, float)) and key not in (
                "mean_nll", "content_bpb", "eos_mean_nll", "accuracy"):
            target[key] = target.get(key, 0) + value


def _finish(entity):
    value = dict(entity)
    value["mean_nll"] = (value["content_nll"] / value["content_labels"]
                         if value.get("content_labels") else None)
    value["content_bpb"] = (value["content_nll"]
                            / (LN2 * value["content_bytes"])
                            if value.get("content_bytes") else None)
    value["eos_mean_nll"] = (value["eos_nll"] / value["eos_labels"]
                             if value.get("eos_labels") else None)
    value["accuracy"] = (value["correct"] / value["content_labels"]
                         if value.get("content_labels") else None)
    return value


def pool_reports(reports):
    totals = {}
    by_domain_language = {}
    oracle = {"checked": True, "passed": True, "samples": 0,
              "failures": []}
    seconds = 0.0
    for report in reports:
        _merge_counts(totals, report["total"])
        for key, value in report.get("by_domain_language", {}).items():
            entry = by_domain_language.setdefault(key, {})
            _merge_counts(entry, value)
        current = report.get("oracle", {})
        oracle["samples"] += int(current.get("samples", 0) or 0)
        if not current.get("checked", False):
            oracle["checked"] = oracle["checked"] and False
        if not current.get("passed", True):
            oracle["passed"] = False
            oracle["failures"].extend(current.get("failures", []))
        seconds += float(report.get("seconds", 0.0))
    result = {
        "total": _finish(totals),
        "by_domain_language": {key: _finish(value)
                               for key, value in sorted(
                                   by_domain_language.items())},
        "oracle": oracle,
        "seconds": seconds,
        "streams": [{"manifest_sha256": report["manifest_sha256"],
                     "blocks": report["blocks"],
                     "content_bpb": report["total"]["content_bpb"],
                     "content_labels": report["total"]["content_labels"],
                     "content_bytes": report["total"]["content_bytes"]}
                    for report in reports],
    }
    return result


def capability_reports(model, config, tokenizer_path, cases, cases_sha,
                       checkpoint, source_commit):
    cpu_model, _, _ = common.build_model(config, "cpu")
    cpu_model.load_state_dict({key: value.detach().cpu()
                               for key, value in model.state_dict().items()})
    tokenizer = production.ProductionTokenizer(tokenizer_path)
    checkpoint_sha = common.sha_file(checkpoint)
    checkpoint_bytes = Path(checkpoint).stat().st_size
    result = {}
    for split in ("dev", "held"):
        report = capability.score_checkpoint(
            cpu_model, config, tokenizer, cases, cases_sha, split=split,
            source_commit=source_commit,
            checkpoint_sha256=checkpoint_sha,
            checkpoint_bytes=checkpoint_bytes, device="cpu")
        result[split] = {
            "case_count": report["case_count"],
            "correct": report["correct"],
            "accuracy": report["accuracy"],
            "coverage": report["coverage"],
            "by_cell": report.get("by_cell", {}),
        }
    del cpu_model
    return result


def _changed_experts(current, reference, layers):
    changed = {}
    for layer, experts in sorted(layers.items()):
        values = []
        for expert in sorted(experts):
            prefix = f"{layer}.experts.{expert}."
            if reference is None:
                values.append(expert)
                continue
            touched = False
            for name, value in current.items():
                if not name.startswith(prefix):
                    continue
                old = reference.get(name)
                if old is None or not torch.equal(old, value):
                    touched = True
                    break
            if touched:
                values.append(expert)
        changed[layer] = values
    return changed


def expert_update_audit(model, previous_checkpoint, initial_checkpoint=None):
    current = {key: value.detach().cpu()
               for key, value in model.state_dict().items()}
    layers = defaultdict(set)
    for name in current:
        match = EXPERT_RE.match(name)
        if match:
            layers[match.group("layer")].add(int(match.group("expert")))
    previous = None
    if previous_checkpoint is not None and Path(previous_checkpoint).is_file():
        previous = common.atomic_load(previous_checkpoint)["model"]
    initial = None
    if initial_checkpoint is not None and Path(initial_checkpoint).is_file():
        initial = common.atomic_load(initial_checkpoint)["model"]
    changed_previous = _changed_experts(current, previous, layers)
    changed_initial = _changed_experts(current, initial, layers)
    result = {"layers": {}, "previous_checkpoint": bool(previous),
              "initial_checkpoint": bool(initial),
              "initial_digest_reference": "checkpoint-000000000.pt"}
    for layer, experts in sorted(layers.items()):
        result["layers"][layer] = {
            "physical_experts": len(experts),
            "changed_since_previous": len(changed_previous[layer]),
            "changed_since_initial": len(changed_initial[layer]),
            "changed_ids_since_initial": changed_initial[layer],
            "policy": "physical parameter change only; no semantic labels",
        }
    return result


def _routing_batches(dataset, block_limit, per_cell):
    selected = defaultdict(int)
    buffer = defaultdict(list)
    batches = []
    for block in dataset.iter_blocks("validation"):
        cell = f"{block['domain']}|{block['language']}"
        if selected[cell] >= per_cell:
            continue
        selected[cell] += 1
        buffer[cell].append(block)
        if len(buffer[cell]) >= 4:
            batches.append((cell, list(buffer[cell])))
            buffer[cell] = []
        if len(batches) >= block_limit:
            return batches
    for cell, blocks in sorted(buffer.items()):
        if blocks:
            batches.append((cell, blocks))
    return batches


def routing_by_domain(model, streams, config, *, device, per_cell=16,
                      block_limit=256):
    """Aggregate routing by validation cell for each physical pass/pool."""
    model.eval()
    cells = {}
    totals = {"blocks": 0, "tokens": 0, "assignments": 0}
    with torch.no_grad():
        for root, manifest_sha in streams:
            dataset = bridge.V4Dataset.open(root, manifest_sha)
            for cell, blocks in _routing_batches(dataset, block_limit, per_cell):
                inputs, _ = common.collate(blocks, device)
                out = model(*inputs, loops=2, readouts=(1, 2),
                            offset2_depths=(1, 2))
                summary = routing_summary(out.routing or [], inputs[1], inputs[2])
                entry = cells.setdefault(cell, {"passes": {}})
                for key, value in summary.items():
                    key = "|".join(str(part) for part in key)
                    pass_entry = entry["passes"].setdefault(key, {
                        "tokens": 0, "assignments": 0, "entropy_sum": 0.0,
                        "load": []})
                    pass_entry["tokens"] += value["tokens"]
                    pass_entry["assignments"] += sum(value["assignments"])
                    if value["entropy"] is not None:
                        pass_entry["entropy_sum"] += (
                            value["entropy"] * value["tokens"])
                    if not pass_entry["load"]:
                        pass_entry["load"] = list(value["assignments"])
                    else:
                        for index, count in enumerate(value["assignments"]):
                            pass_entry["load"][index] += count
                    totals["tokens"] += value["tokens"]
                    totals["assignments"] += sum(value["assignments"])
                totals["blocks"] += len(blocks)
    for entry in cells.values():
        for pass_entry in entry["passes"].values():
            tokens = max(1, pass_entry["tokens"])
            assignments = max(1, pass_entry["assignments"])
            load = pass_entry["load"]
            pass_entry["entropy"] = pass_entry.pop("entropy_sum") / tokens
            pass_entry["fraction_tokens"] = [round(value / assignments, 9)
                                              for value in load]
            pass_entry["dead_experts"] = sum(1 for value in load if value == 0)
            pass_entry["topk"] = (assignments // tokens if tokens else None)
            pass_entry["capacity_policy"] = "all_resident_no_drop"
            pass_entry["overflow_tokens"] = 0
    result = {"cells": cells, "totals": totals,
              "policy": "deterministic top-k routing, all experts resident, "
                        "no token dropping or capacity overflow",
              "per_cell_block_cap": per_cell}
    model.train()
    return result
