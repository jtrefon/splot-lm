#!/usr/bin/env python3
"""T0099 actual-trained checkpoint evaluation.

Uses the frozen local tokenizer and dev inventory.  NTP and native-A2 BPB are
reported separately with exact target-byte denominators; capability probes reuse
the T0098 authored PL/EN retrieval/multihop/counterfactual/copy panels and the
T0097 candidate-log-probability contract.  No random-weight quality claim is
made: the evaluator only runs on an actual trained checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_eval as t97e  # noqa: E402
import t0098_eval as t98e  # noqa: E402
import t0099_pack as pack  # noqa: E402
import t0099_tokenizer as tk  # noqa: E402
import t0099_train as tr  # noqa: E402

INVENTORY_SCHEMA = "splot-T0099-eval-inventory-v1"
REPORT_SCHEMA = "splot-T0099-eval-report-v1"
PROBE_REPORT_SCHEMA = "splot-T0099-probe-report-v1"
EOS = 2
IGNORE = -100
MAX_PROMPT_TOKENS = 4096
LENGTHS = (512, 1024, 2048)
TASKS = ("retrieval", "multihop", "counterfactual", "copy")
FILLERS = (3, 24)
DISTANCE_BUCKETS = ((0, 192), (192, 512), (512, 1024), (1024, 2048),
                    (2048, 4096))


class EvalError(RuntimeError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


# ---------------------------------------------------------------------------
# Frozen inventory


def build_inventory(token_root, out_path, *, per_cell_tokens=100_000,
                    lengths=LENGTHS, max_windows_per_doc=4):
    store = pack.TokenStore(token_root)
    entries = [entry for entry in store.index["entries"]
               if entry["split"] == "dev"]
    if not entries:
        raise EvalError("no dev documents")
    offsets = (0, 512, 1024, 2048, 4096)
    cells = {}
    windows = []
    for language in ("en", "pl"):
        for domain in ("prose", "technical", "reference"):
            cell_entries = [entry for entry in entries
                            if entry["language"] == language
                            and entry["domain"] == domain]
            for length in lengths:
                key = f"{language}:{domain}:{length}"
                total = 0
                for entry in sorted(cell_entries,
                                    key=lambda item: item["doc_id"]):
                    if total >= per_cell_tokens:
                        break
                    tokens = store.doc_tokens(entry["doc_id"])
                    byte_lengths = store.doc_bytes(entry["doc_id"])
                    selected = 0
                    for offset in offsets:
                        if total >= per_cell_tokens:
                            break
                        if offset + length > len(tokens):
                            continue
                        window = pack.build_window(
                            tokens, byte_lengths, stage_index=0,
                            window_index=len(windows), doc_id=entry["doc_id"],
                            source_offset=offset, target_tokens=length,
                            length=length, source_length=len(tokens))
                        if window.content_bytes <= 0:
                            continue
                        windows.append({
                            "doc_id": entry["doc_id"],
                            "source_offset": offset,
                            "length": length,
                            "language": language,
                            "domain": domain,
                            "target_tokens": window.content_tokens,
                            "target_bytes": window.content_bytes,
                            "ntp_labels": window.ntp_labels,
                            "a2_labels": window.a2_labels,
                            "first": window.first,
                        })
                        total += window.content_tokens
                        selected += 1
                        if selected >= max_windows_per_doc:
                            break
                cells[key] = {"tokens": total}
    inventory = {
        "schema": INVENTORY_SCHEMA,
        "tokenizer_artifact_sha256":
            store.index["tokenizer_artifact_sha256"],
        "corpus_manifest_sha256": store.index["corpus_manifest_sha256"],
        "lengths": list(lengths),
        "per_cell_tokens": per_cell_tokens,
        "cells": cells,
        "windows": windows,
        "total_tokens": sum(window["target_tokens"] for window in windows),
        "total_bytes": sum(window["target_bytes"] for window in windows),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    inventory["inventory_sha256"] = digest({
        key: inventory[key] for key in
        ("schema", "tokenizer_artifact_sha256", "corpus_manifest_sha256",
         "lengths", "per_cell_tokens", "cells", "windows")})
    write_json(out_path, inventory)
    return inventory


# ---------------------------------------------------------------------------
# Model and forward helpers


def load_model(checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location="cpu",
                       weights_only=True)
    if "config" not in state or "model" not in state:
        raise EvalError("checkpoint lacks config/model")
    config = state["config"]
    model, family, _dense = tr.build_model(
        config, device, activation_checkpointing=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    model.activation_checkpointing = False
    identity = {
        "checkpoint_sha256": sha_file(checkpoint_path),
        "checkpoint_bytes": Path(checkpoint_path).stat().st_size,
        "config_sha256": state.get("config_sha256"),
        "model_digest": state.get("model_digest"),
        "update_index": state.get("update_index"),
        "cumulative_content_tokens": state.get("cumulative_content_tokens"),
        "stage_index": state.get("stage_index"),
        "device": str(device),
        "family": family,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    return model, config, identity


def byte_lookup(tokenizer):
    table = np.zeros(tk.VOCAB_SIZE, dtype=np.int64)
    for token, length in tokenizer.token_lengths.items():
        if token < tk.VOCAB_SIZE:
            table[token] = int(length)
    table[EOS] = 0
    return torch.from_numpy(table)


def nll_and_bytes(logits, labels, lookup):
    logits = logits.float()
    labels = labels.long()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                          labels.reshape(-1), ignore_index=IGNORE,
                          reduction="sum")
    valid = labels.ne(IGNORE)
    safe = labels.clamp(min=0)
    target_bytes = int((lookup[safe] * valid).sum())
    return float(nll.detach()), int(valid.sum()), target_bytes


def evaluate_bpb(model, store, inventory, tokenizer, device, *, batch_size=4):
    lookup = byte_lookup(tokenizer).to(device)
    started = time.time()
    groups = {}
    for index, window in enumerate(inventory["windows"]):
        key = (window["length"], window["language"], window["domain"])
        groups.setdefault(key, []).append(window)
    by_length = {}
    all_routing = []
    for (length, language, domain), descriptors in sorted(groups.items()):
        ntp_nll = ntp_bytes = ntp_labels = 0
        a2_nll = a2_bytes = a2_labels = 0
        content_tokens = 0
        for start in range(0, len(descriptors), batch_size):
            batch = descriptors[start:start + batch_size]
            windows = []
            for descriptor in batch:
                tokens = store.doc_tokens(descriptor["doc_id"])
                byte_lengths = store.doc_bytes(descriptor["doc_id"])
                windows.append(pack.build_window(
                    tokens, byte_lengths, stage_index=0,
                    window_index=0, doc_id=descriptor["doc_id"],
                    source_offset=descriptor["source_offset"],
                    target_tokens=descriptor["target_tokens"],
                    length=length, source_length=len(tokens)))
            tensors = pack.batch_tensors(windows, pad_to=length + 4)
            inputs = tuple(item.to(device) for item in tensors["inputs"])
            labels = {key: value.to(device)
                      for key, value in tensors["labels"].items()}
            with torch.no_grad():
                output = model(*inputs, loops=2, readouts=(2,),
                               offset2_depths=(2,))
            all_routing.extend(output.routing)
            lane_ntp = nll_and_bytes(output.logits[2], labels[1], lookup)
            lane_a2 = nll_and_bytes(output.offset2[2], labels[2], lookup)
            ntp_nll += lane_ntp[0]
            ntp_labels += lane_ntp[1]
            ntp_bytes += lane_ntp[2]
            a2_nll += lane_a2[0]
            a2_labels += lane_a2[1]
            a2_bytes += lane_a2[2]
            content_tokens += sum(window.content_tokens for window in windows)
        cell = {
            "length": length, "language": language, "domain": domain,
            "windows": len(descriptors), "content_tokens": content_tokens,
            "target_tokens": sum(item["target_tokens"]
                                 for item in descriptors),
            "target_bytes": sum(item["target_bytes"]
                                for item in descriptors),
            "ntp_nll": ntp_nll, "ntp_labels": ntp_labels,
            "ntp_bytes": ntp_bytes,
            "ntp_bpb": ntp_nll / (math.log(2.0) * ntp_bytes)
            if ntp_bytes else None,
            "a2_nll": a2_nll, "a2_labels": a2_labels,
            "a2_bytes": a2_bytes,
            "a2_bpb": a2_nll / (math.log(2.0) * a2_bytes)
            if a2_bytes else None,
        }
        by_length.setdefault(length, {"length": length, "by_cell": {},
                                      "ntp_nll": 0.0, "ntp_bytes": 0,
                                      "ntp_labels": 0, "a2_nll": 0.0,
                                      "a2_bytes": 0, "a2_labels": 0,
                                      "windows": 0, "content_tokens": 0})
        lane = by_length[length]
        lane["by_cell"][f"{language}:{domain}"] = cell
        for key in ("ntp_nll", "ntp_bytes", "ntp_labels", "a2_nll",
                    "a2_bytes", "a2_labels", "windows", "content_tokens"):
            lane[key] += cell[key]
    for lane in by_length.values():
        lane["ntp_bpb"] = (lane["ntp_nll"]
                           / (math.log(2.0) * lane["ntp_bytes"])
                           if lane["ntp_bytes"] else None)
        lane["a2_bpb"] = (lane["a2_nll"]
                          / (math.log(2.0) * lane["a2_bytes"])
                          if lane["a2_bytes"] else None)
    for key in list(by_length):
        by_length[str(key)] = by_length.pop(key)
    return {"by_length": by_length, "routing": all_routing,
            "elapsed_seconds": time.time() - started}


def routing_summary(records):
    pools = {}
    for key, route in records:
        experts = int(route.probabilities.shape[-1])
        pools.setdefault(key, {"tokens": 0, "assignments": [],
                               "entropy_sum": 0.0, "experts": experts})
        pool = pools[key]
        pool["tokens"] += int(route.probabilities.shape[0])
        pool["assignments"].append(route.selected)
        probs = route.probabilities
        pool["entropy_sum"] += float(
            (-torch.special.xlogy(probs, probs).sum(-1)).sum())
    summary = {}
    for key, pool in pools.items():
        selected = torch.cat(pool["assignments"], 0)
        loads = torch.bincount(selected.flatten(),
                               minlength=pool["experts"])
        summary[str(key)] = {
            "pass": key[1], "block": key[2], "tokens": pool["tokens"],
            "assignments": int(selected.numel()),
            "loads": [int(value) for value in loads],
            "dead_experts": int((loads == 0).sum()),
            "entropy": pool["entropy_sum"] / max(1, pool["tokens"]),
        }
    return summary


# ---------------------------------------------------------------------------
# Authored probes


def probe_prompt(tokenizer, language, task, filler):
    probe = t98e._probe(language, task)
    support = tokenizer.encode(probe["support"])
    neutral = tokenizer.encode(t97e._neutral(language, filler))
    query = tokenizer.encode(probe["query"])
    ids = support + [EOS] + neutral + [EOS] + query
    if len(ids) > MAX_PROMPT_TOKENS:
        raise EvalError("probe exceeds prompt cap")
    support_end = len(support)
    query_start = len(support) + 1 + len(neutral) + 1
    distance = query_start - support_end
    bucket = next(f"{low}-{high}" for low, high in DISTANCE_BUCKETS
                  if low <= distance < high)
    return {
        "language": language, "task": task, "filler": filler,
        "choices": list(probe["choices"]),
        "correct": probe["correct"],
        "input_ids": ids,
        "support_to_query_distance_tokens": distance,
        "distance_bucket": bucket,
        "support": probe["support"], "query": probe["query"],
    }


def score_choice(model, prompt, choice, tokenizer, device):
    choice_ids = tokenizer.encode(choice)
    if not choice_ids:
        raise EvalError("empty choice")
    ids = list(prompt["input_ids"]) + [EOS]
    targets = choice_ids + [EOS]
    ids.extend(targets)
    if len(ids) > MAX_PROMPT_TOKENS:
        raise EvalError("choice exceeds prompt cap")
    tensors = (
        torch.tensor([ids], dtype=torch.long, device=device),
        torch.zeros((1, len(ids)), dtype=torch.long, device=device),
        torch.arange(len(ids), device=device)[None, :],
        torch.ones((1, len(ids)), dtype=torch.bool, device=device),
    )
    with torch.no_grad():
        output = model(*tensors, loops=2)
    logits = output.logits[2].float()
    log_probs = torch.log_softmax(logits, dim=-1)[0]
    start = len(prompt["input_ids"])
    values = [float(log_probs[start + index, token])
              for index, token in enumerate(targets)]
    return {
        "choice": choice,
        "candidate_tokens": len(choice_ids),
        "sum_logprob": math.fsum(values),
        "mean_logprob": math.fsum(values) / len(values),
        "eos_logprob": values[-1],
    }


def evaluate_probes(model, tokenizer, device):
    rows = []
    for language in ("en", "pl"):
        for task in TASKS:
            for filler in FILLERS:
                prompt = probe_prompt(tokenizer, language, task, filler)
                scored = {choice: score_choice(model, prompt, choice,
                                               tokenizer, device)
                          for choice in prompt["choices"]}
                selected = max(sorted(scored),
                               key=lambda choice:
                               scored[choice]["mean_logprob"])
                margin = (scored[selected]["mean_logprob"]
                          - max(value["mean_logprob"]
                                for choice, value in scored.items()
                                if choice != selected))
                rows.append({
                    "language": language, "task": task,
                    "filler": filler,
                    "distance": prompt["support_to_query_distance_tokens"],
                    "distance_bucket": prompt["distance_bucket"],
                    "selected": selected, "correct": prompt["correct"],
                    "correct_selected": selected == prompt["correct"],
                    "margin": margin,
                    "candidates": scored,
                })
    buckets = {}
    for row in rows:
        cell = buckets.setdefault(row["distance_bucket"], {
            "probes": 0, "correct": 0, "margin_sum": 0.0})
        cell["probes"] += 1
        cell["correct"] += int(row["correct_selected"])
        cell["margin_sum"] += row["margin"]
    for cell in buckets.values():
        cell["accuracy"] = cell["correct"] / cell["probes"]
        cell["mean_margin"] = cell["margin_sum"] / cell["probes"]
    return {
        "schema": PROBE_REPORT_SCHEMA,
        "probes": len(rows),
        "correct": sum(int(row["correct_selected"]) for row in rows),
        "accuracy": (sum(int(row["correct_selected"]) for row in rows)
                     / len(rows)) if rows else None,
        "by_distance_bucket": buckets,
        "rows": rows,
        "chance": 0.25,
    }


# ---------------------------------------------------------------------------
# Evaluation entry point


def evaluate(checkpoint_path, token_root, inventory_path, out_path, *,
             device="cpu", batch_size=4, lengths=None, run_probes=True):
    inventory = read_json(inventory_path)
    if lengths is not None:
        inventory = dict(inventory)
        inventory["windows"] = [window for window in inventory["windows"]
                                if int(window["length"]) in set(lengths)]
    store = pack.TokenStore(token_root)
    if inventory["tokenizer_artifact_sha256"] \
            != store.index["tokenizer_artifact_sha256"]:
        raise EvalError("inventory tokenizer does not match token store")
    if inventory["corpus_manifest_sha256"] \
            != store.index["corpus_manifest_sha256"]:
        raise EvalError("inventory corpus does not match token store")
    artifact_path = Path(inventory_path).parent / "tokenizer-v1.json"
    if not artifact_path.is_file():
        raise EvalError("tokenizer artifact not found beside inventory")
    artifact, artifact_sha = tk.load_artifact(artifact_path)
    tokenizer = tk.ByteBPE(artifact)
    model, config, identity = load_model(checkpoint_path, device)
    started = time.time()
    bpb = evaluate_bpb(model, store, inventory, tokenizer, device,
                       batch_size=batch_size)
    probes = (evaluate_probes(model, tokenizer, device)
              if run_probes else {"status": "skipped",
                                  "reason": "length-split evaluation"})
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "checkpoint": identity,
        "tokenizer_artifact_sha256": artifact_sha,
        "inventory_sha256": inventory.get("inventory_sha256"),
        "lengths_evaluated": sorted({int(window["length"])
                                     for window in inventory["windows"]}),
        "device": str(device),
        "bpb": bpb,
        "routing": routing_summary(bpb.pop("routing")),
        "probes": probes,
        "elapsed_seconds": time.time() - started,
        "max_rss_bytes": rss_bytes(),
        "device_memory": tr.device_memory(device),
        "limitations": [
            "BPB is pooled by exact target bytes and grouped by language and "
            "domain; NTP and native-A2 lanes are reported separately.",
            "Authored probes are diagnostic; chance is 0.25.",
            "Window positions restart at 0 (sliding_local_positions_v1); "
            "probe distance is measured inside the prompt.",
        ],
    }
    write_json(out_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory")
    inv.add_argument("--tokens", required=True)
    inv.add_argument("--out", required=True)
    inv.add_argument("--per-cell-tokens", type=int, default=100_000)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--tokens", required=True)
    ev.add_argument("--inventory", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--device", default="mps")
    ev.add_argument("--batch-size", type=int, default=4)
    ev.add_argument("--lengths", type=int, nargs="+", default=None)
    ev.add_argument("--no-probes", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "inventory":
        report = build_inventory(args.tokens, args.out,
                                 per_cell_tokens=args.per_cell_tokens)
        print(json.dumps({"schema": report["schema"],
                          "windows": len(report["windows"]),
                          "tokens": report["total_tokens"],
                          "bytes": report["total_bytes"],
                          "inventory_sha256":
                              report["inventory_sha256"]}, indent=1))
    else:
        report = evaluate(args.checkpoint, args.tokens, args.inventory,
                          args.out, device=args.device,
                          batch_size=args.batch_size, lengths=args.lengths,
                          run_probes=not args.no_probes)
        print(json.dumps({
            "status": report["status"],
            "ntp_bpb": {key: value["ntp_bpb"] for key, value
                        in report["bpb"]["by_length"].items()},
            "a2_bpb": {key: value["a2_bpb"] for key, value
                       in report["bpb"]["by_length"].items()},
            "probes": report["probes"].get("accuracy"),
            "elapsed_seconds": report["elapsed_seconds"],
        }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
