"""T0090/009 full development validation, offset-specific oracles and routes.

This task-owned evaluator fixes two T0092 auxiliary-diagnostic limitations
called out by C0045:

* offset-2 NLL now uses offset-2 target positions and offset-2 target bytes,
  not the NTP label denominator;
* routing diagnostics count actual valid tokens and assignments, with an
  independent valid-index/top-k oracle, instead of only batch calls.

It also records a frozen long-document validation subset (>=256 valid tokens
in one document) for the preregistered long-probe regression gate.  Only
aggregates and hashed group records are retained; no text or token values are
published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0090_learning_common as common
from pretraining_stream import IGNORE

LN2 = math.log(2)
EOS = 2
LONG_MIN_TOKENS = common.LONG_PROBE_MIN_DOCUMENT_TOKENS


def _empty():
    return {
        "blocks": 0,
        "valid_tokens": 0,
        "ntp_labels": 0,
        "content_labels": 0,
        "content_nll": 0.0,
        "content_bytes": 0,
        "eos_labels": 0,
        "eos_nll": 0.0,
        "correct": 0,
    }


def _add(target, row):
    for key in target:
        target[key] += row[key]


def _finish(entity):
    value = dict(entity)
    value["mean_nll"] = (value["content_nll"] / value["content_labels"]
                         if value["content_labels"] else None)
    value["content_bpb"] = (value["content_nll"]
                            / (LN2 * value["content_bytes"])
                            if value["content_bytes"] else None)
    value["eos_mean_nll"] = (value["eos_nll"] / value["eos_labels"]
                             if value["eos_labels"] else None)
    value["accuracy"] = (value["correct"] / value["content_labels"]
                         if value["content_labels"] else None)
    return value


def _targets(block, labels, offset):
    """Independent target metadata for offset-1 NTP or offset-2 labels."""
    mask = labels.ne(IGNORE)
    positions = mask.nonzero(as_tuple=False).flatten().tolist()
    content = []
    byte_count = 0
    eos = []
    for position in positions:
        target = position + offset
        if target >= common.SEQUENCE_LENGTH:
            continue
        if not block["control_mask"][target]:
            content.append(position)
            byte_count += int(block["token_byte_lengths"][target])
        elif block["input_ids"][target] == EOS:
            eos.append(position)
    return positions, content, byte_count, eos


def _nll(logits, labels):
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
        reduction="none", ignore_index=IGNORE).reshape(labels.shape)


def _forward(model, config, inputs, *, aux=True):
    if config.get("model_family") == "dense-ntp":
        logits, _ = model(*inputs)
        return {"final": logits, "early": None, "offset2": None,
                "routing": None}
    if aux:
        out = model(*inputs, loops=2, readouts=(1, 2),
                    offset2_depths=(1, 2))
        return {"final": out.logits[2], "early": out.logits[1],
                "offset2": out.offset2, "routing": out.routing}
    out = model(*inputs, loops=2, readouts=(2,), offset2_depths=())
    return {"final": out.logits[2], "early": None, "offset2": None,
            "routing": None}


def _routing_aggregate(records, inputs):
    """Count valid tokens/assignments with an independent index oracle."""
    valid = inputs[3].reshape(-1)
    expected_indices = valid.nonzero(as_tuple=False).flatten()
    ordered_expected = expected_indices.tolist()
    by_pass = {}
    checks = {"records": 0, "index_identity": 0, "assignment_identity": 0,
              "topk_identity": 0}
    for (stage, logical_pass, pool), route in records:
        if route.selected.numel() == 0:
            continue
        key = f"{stage}{logical_pass}|{pool}"
        entry = by_pass.setdefault(key, {
            "tokens": 0, "assignments": 0, "entropy": 0.0, "load": {}})
        tokens = int(route.probabilities.shape[0])
        topk = int(route.selected.shape[-1])
        entry["tokens"] += tokens
        entry["assignments"] += int(route.selected.numel())
        entry["entropy"] += float(
            -torch.special.xlogy(route.probabilities,
                                 route.probabilities).sum(-1).sum())
        for value, count in zip(*torch.unique(route.selected,
                                              return_counts=True)):
            entry["load"][int(value)] = (entry["load"].get(int(value), 0)
                                         + int(count))
        checks["records"] += 1
        checks["index_identity"] += int(
            route.indices.tolist() == ordered_expected)
        checks["assignment_identity"] += int(
            route.selected.numel() == tokens * topk)
        checks["topk_identity"] += int(
            route.selected.shape == (tokens, topk))
    result = {}
    for key, entry in by_pass.items():
        width = max(entry["load"]) + 1 if entry["load"] else 0
        result[key] = {
            "tokens": entry["tokens"],
            "assignments": entry["assignments"],
            "entropy": entry["entropy"] / max(1, entry["tokens"]),
            "load": [entry["load"].get(index, 0) for index in range(width)],
        }
    return result, checks


def evaluate_validation(model, dataset, config, *, device, batch_size=4,
                        limit=None, oracle_samples=256, routing_blocks=8,
                        aux_blocks=512, return_groups=False):
    model.eval()
    totals = _empty()
    early = _empty()
    offset2 = {1: _empty(), 2: _empty()}
    long_probe = _empty()
    entities = {"domain_language": {}, "source": {}, "group": {},
                "language": {}, "domain": {}}
    group_meta = {}
    order = hashlib.sha256()
    oracle = {"checked": False}
    offset_oracle = {"checked": False}
    oracle_rows = []
    offset_oracle_rows = []
    routing_rows = []
    routing_checks = {"records": 0, "index_identity": 0,
                      "assignment_identity": 0, "topk_identity": 0}
    started = time.perf_counter()
    seen = 0
    aux_done = 0
    total_blocks = 0
    with torch.no_grad():
        buffer = []

        def flush():
            nonlocal buffer, aux_done, total_blocks
            if not buffer:
                return
            aux_rows = min(len(buffer), max(0, aux_blocks - aux_done))
            inputs, labels = common.collate(buffer, device)
            outputs = _forward(model, config, inputs, aux=aux_rows > 0)
            final_nll = _nll(outputs["final"], labels[1])
            early_nll = (_nll(outputs["early"], labels[1])
                         if outputs["early"] is not None else None)
            off_nll = ({depth: _nll(logits, labels[2])
                        for depth, logits in (outputs["offset2"] or {}).items()})
            mask = labels[1].ne(IGNORE)
            for row, block in enumerate(buffer):
                positions, content, content_bytes, eos = _targets(
                    block, labels[1][row].detach().cpu(), 1)
                ordinary = int(mask[row].sum())
                content_nll = (float(final_nll[row][content].sum())
                               if content else 0.0)
                row_data = {
                    "blocks": 1,
                    "valid_tokens": int(inputs[3][row].sum()),
                    "ntp_labels": ordinary,
                    "content_labels": len(content),
                    "content_nll": content_nll,
                    "content_bytes": content_bytes,
                    "eos_labels": len(eos),
                    "eos_nll": (float(final_nll[row][eos].sum())
                                if eos else 0.0),
                    "correct": (int((outputs["final"][row].argmax(-1)[content]
                                     == labels[1][row][content]).sum())
                                if content else 0),
                }
                _add(totals, row_data)
                spans = {}
                for document, flag in zip(
                        block["document_ids"], block["valid"]):
                    if flag:
                        spans[int(document)] = spans.get(int(document), 0) + 1
                if spans and max(spans.values()) >= LONG_MIN_TOKENS:
                    _add(long_probe, row_data)
                for kind, key in (
                        ("domain_language",
                         f"{block['domain']}|{block['language']}"),
                        ("source", block["source_id"]),
                        ("group", block["group_id"]),
                        ("language", block["language"]),
                        ("domain", block["domain"])):
                    entity = entities[kind].setdefault(key, _empty())
                    if kind == "group":
                        group_meta.setdefault(key, {
                            "language": block["language"],
                            "domain": block["domain"],
                            "source": block["source_id"]})
                    _add(entity, row_data)
                order.update(common.canonical(
                    labels[1][row].detach().cpu().tolist()).encode("utf-8"))
                total_blocks += 1
                if row >= aux_rows:
                    continue
                if early_nll is not None and content:
                    _add(early, {
                        **row_data,
                        "content_nll": float(early_nll[row][content].sum()),
                        "eos_nll": 0.0,
                        "eos_labels": 0,
                        "correct": int(
                            (outputs["early"][row].argmax(-1)[content]
                             == labels[1][row][content]).sum()),
                    })
                for depth, nll in off_nll.items():
                    off_positions, off_content, off_bytes, off_eos = _targets(
                        block, labels[2][row].detach().cpu(), 2)
                    if off_content:
                        _add(offset2[depth], {
                            "blocks": 1,
                            "valid_tokens": int(inputs[3][row].sum()),
                            "ntp_labels": len(off_positions),
                            "content_labels": len(off_content),
                            "content_nll": float(
                                nll[row][off_content].sum()),
                            "content_bytes": off_bytes,
                            "eos_labels": len(off_eos),
                            "eos_nll": (float(nll[row][off_eos].sum())
                                        if off_eos else 0.0),
                            "correct": int(
                                (outputs["offset2"][depth][row].argmax(-1)
                                 [off_content]
                                 == labels[2][row][off_content]).sum()),
                        })
                aux_done += 1
            if oracle_samples and len(oracle_rows) < oracle_samples:
                flat_mask = mask.reshape(-1)
                flat_nll = final_nll.reshape(-1)
                flat_logits = outputs["final"].reshape(
                    -1, outputs["final"].shape[-1])
                flat_labels = labels[1].reshape(-1)
                rows = flat_mask.nonzero(as_tuple=False).flatten()
                take = rows[:oracle_samples - len(oracle_rows)]
                for index in take.tolist():
                    oracle_rows.append((
                        float(flat_logits[index].double().logsumexp(-1)
                              - flat_logits[index].double()[flat_labels[index]]),
                        float(flat_nll[index])))
            if (outputs["offset2"] and oracle_samples
                    and len(offset_oracle_rows) < oracle_samples):
                flat_labels = labels[2].reshape(-1)
                flat_mask = flat_labels.ne(IGNORE)
                flat_index = flat_mask.nonzero(as_tuple=False).flatten()
                take = flat_index[:oracle_samples - len(offset_oracle_rows)]
                logits = outputs["offset2"][1]
                flat_logits = logits.reshape(-1, logits.shape[-1])
                flat_nll = _nll(logits, labels[2]).reshape(-1)
                for index in take.tolist():
                    offset_oracle_rows.append((
                        float(flat_logits[index].double().logsumexp(-1)
                              - flat_logits[index].double()[flat_labels[index]]),
                        float(flat_nll[index])))
            if (routing_blocks and outputs["routing"]
                    and len(routing_rows) < routing_blocks):
                aggregate, checks = _routing_aggregate(
                    outputs["routing"], inputs)
                routing_rows.append({
                    "blocks": len(buffer), "passes": aggregate,
                    "checks": checks})
                for key, value in checks.items():
                    routing_checks[key] += value
            buffer = []

        for block in dataset.iter_blocks("validation"):
            if limit is not None and seen >= limit:
                break
            seen += 1
            buffer.append(block)
            if len(buffer) >= batch_size:
                flush()
        flush()
    if oracle_rows:
        differences = [abs(a - b) for a, b in oracle_rows]
        oracle = {
            "checked": True,
            "samples": len(differences),
            "max_abs_diff": max(differences),
            "mean_abs_diff": sum(differences) / len(differences),
            "passed": max(differences) <= 1e-5,
            "method": "direct FP64 logsumexp minus gathered target logit",
        }
    if offset_oracle_rows:
        differences = [abs(a - b) for a, b in offset_oracle_rows]
        offset_oracle = {
            "checked": True,
            "samples": len(differences),
            "max_abs_diff": max(differences),
            "mean_abs_diff": sum(differences) / len(differences),
            "passed": max(differences) <= 1e-5,
            "method": "direct FP64 logsumexp minus gathered offset-2 target "
                      "logit at depth 1",
        }
    routing = None
    if routing_rows:
        routing = {
            "blocks": sum(row["blocks"] for row in routing_rows),
            "batches": len(routing_rows),
            "passes": {},
            "oracle": routing_checks,
            "oracle_passed": all(
                routing_checks[key] == routing_checks["records"]
                for key in ("index_identity", "assignment_identity",
                            "topk_identity")),
            "no_per_token_routes_public": True,
            "no_text_or_tensors_public": True,
        }
        for row in routing_rows:
            for key, value in row["passes"].items():
                entry = routing["passes"].setdefault(key, {
                    "tokens": 0, "assignments": 0, "entropy_sum": 0.0,
                    "load": [0] * len(value["load"])})
                entry["tokens"] += value["tokens"]
                entry["assignments"] += value["assignments"]
                entry["entropy_sum"] += value["entropy"]
                entry["load"] = [a + b for a, b in zip(entry["load"],
                                                       value["load"])]
        for entry in routing["passes"].values():
            entry["entropy"] = (entry["entropy_sum"] / entry["tokens"]
                                if entry["tokens"] else None)
            del entry["entropy_sum"]
    result = {
        "schema": "splot-t0090-learning-validation-v1",
        "split": "validation",
        "blocks": totals["blocks"],
        "total": _finish(totals),
        "readout1": _finish(early) if early["blocks"] else None,
        "offset2": ({str(depth): _finish(value)
                     for depth, value in offset2.items()}
                    if any(value["blocks"] for value in offset2.values())
                    else None),
        "long_document_probe": {
            "min_document_tokens": LONG_MIN_TOKENS,
            "rule": common.long_document_probe_name(),
            "total": _finish(long_probe) if long_probe["blocks"] else None,
        },
        "by_domain_language": {key: _finish(value)
                               for key, value in sorted(
                                   entities["domain_language"].items())},
        "by_language": {key: _finish(value)
                        for key, value in sorted(
                            entities["language"].items())},
        "by_domain": {key: _finish(value)
                      for key, value in sorted(
                          entities["domain"].items())},
        "by_source": {key: _finish(value)
                      for key, value in sorted(entities["source"].items())},
        "by_group_digest": hashlib.sha256(common.canonical(
            {key: _finish(value) for key, value in sorted(
                entities["group"].items())}).encode()).hexdigest(),
        "group_count": len(entities["group"]),
        "target_order_sha256": order.hexdigest(),
        "oracle": oracle,
        "offset2_oracle": offset_oracle,
        "routing": routing,
        "aux_blocks": aux_done,
        "aux_fraction": (aux_done / totals["blocks"]
                         if totals["blocks"] else None),
        "test_blocks_read": False,
        "raw_text_published": False,
        "per_token_values_retained": False,
        "seconds": time.perf_counter() - started,
    }
    if return_groups:
        groups = {}
        for key, value in sorted(entities["group"].items()):
            digest = hashlib.sha256(
                f"T0090/009|{key}".encode("utf-8")).hexdigest()
            groups[digest] = {**_finish(value), **group_meta.get(key, {})}
        result["groups"] = groups
        result["group_ids_published"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=common.ARMS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--groups", action="store_true")
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    config = common.load_config(args.config)
    dataset = bridge.V4Dataset.open(args.stream, common.MANIFEST)
    model = common.build_model(config, args.arm, args.device)
    payload = torch.load(args.checkpoint, map_location="cpu",
                         weights_only=True)
    if "model" not in payload:
        raise common.T0090LearningError("checkpoint has no model state")
    model.load_state_dict(payload["model"])
    report = evaluate_validation(
        model, dataset, config, device=args.device,
        batch_size=args.batch_size, limit=args.limit,
        return_groups=args.groups)
    report["arm"] = args.arm
    report["checkpoint_sha256"] = common.sha_file(args.checkpoint)
    report["source_commit"] = args.source_commit
    common.write(args.out, report)
    print(json.dumps({key: report[key] for key in (
        "blocks", "total", "long_document_probe", "offset2",
        "oracle", "offset2_oracle", "routing")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
