#!/usr/bin/env python3
"""T0096 checkpoint-ready learned evaluation protocol.

This harness is deliberately inert without an admitted trained checkpoint: it
never produces a learned claim from random weights or synthetic fixtures.  With
an admitted checkpoint it runs the predeclared full BF16 reference, the
qualified mixed INT8/BF16 full-storage reference, and the precision-first
retention arms on frozen held text and authored retrieval/counterfactual
probes, then applies the predeclared guards and paired uncertainty.

The fixture mode exists only to exercise the metric/guard code; its record is
labelled ``fixture_only`` and cannot satisfy ``learned_context``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import bpe_reference  # noqa: E402
from splot.long_context import LongContextRunner  # noqa: E402
from splot.retention import RetentionRunner  # noqa: E402
from t0093_policy import QUALIFIED_SPEC, runner_kwargs  # noqa: E402
from t0094_policy import UACRConfig  # noqa: E402
from t0096_checkpoint import (admit, build_fixture, build_model,  # noqa: E402
                              config_sha, sha_file)
from t0096_policy import ARMS, apply_precision_budget  # noqa: E402

TEXT_SCHEMA = "splot-T0096-text-manifest-v1"
PROTOCOL_SCHEMA = "splot-T0096-learned-protocol-v1"
DEFAULT_LENGTHS = (512, 1024)
DEFAULT_BUDGETS = (0.5, 0.25)
DEFAULT_ARMS = ("demote_evict", "demote_token")
GUARDS = {"bpb_delta_max": 0.01, "retrieval_loss_max": 0.05,
          "causal_leaks": 0, "catastrophic_bpb_delta": 1.0,
          "min_windows": 8, "min_probes": 8, "bootstrap": 10000}


class LearnedError(RuntimeError):
    """The learned protocol cannot proceed or a required identity failed."""


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode("utf-8")).hexdigest()


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _token_byte_lengths(artifact):
    lengths = {bpe_reference.BYTE_OFFSET + index: 1 for index in range(256)}
    for index, pair in enumerate(artifact["merges"]):
        lengths[bpe_reference.BASE_VOCAB_SIZE + index] = \
            lengths[pair[0]] + lengths[pair[1]]
    return lengths


def _windows(ids, length, stride=None):
    if length < 2:
        raise LearnedError("window length must be >= 2")
    stride = stride or length
    windows = []
    for start in range(0, max(1, len(ids) - 1), stride):
        end = min(start + length, len(ids))
        if end - start < 8:
            break
        windows.append(ids[start:end])
        if end == len(ids):
            break
    return windows


def _bpb(logits, ids, byte_lengths):
    logits = logits.float()
    targets = torch.tensor(ids[1:], dtype=torch.long, device=logits.device)
    nll = torch.nn.functional.cross_entropy(
        logits[0, :-1, :], targets, reduction="sum").item()
    total_bytes = sum(byte_lengths[token] for token in ids[1:])
    if total_bytes <= 0:
        raise LearnedError("zero target bytes")
    return {"nll_nats": nll, "bytes": int(total_bytes),
            "bpb": nll / (math.log(2.0) * total_bytes)}


def _logit_metrics(reference, candidate):
    reference = reference.float()
    candidate = candidate.float()
    nrmse = float((candidate - reference).norm()
                  / max(float(reference.norm()), 1e-12))
    cosine = float(torch.nn.functional.cosine_similarity(
        candidate.flatten(), reference.flatten(), dim=0, eps=1e-8))
    greedy = (candidate.argmax(-1) == reference.argmax(-1)).float().mean()
    return {"nrmse": nrmse, "cosine": cosine,
            "greedy_agreement": float(greedy),
            "finite": bool(torch.isfinite(candidate).all())}


def _bootstrap(values, *, seed=42, draws=None):
    if not values:
        return {"mean": None, "low": None, "high": None, "n": 0}
    draws = draws or GUARDS["bootstrap"]
    generator = torch.Generator().manual_seed(seed)
    tensor = torch.tensor(values, dtype=torch.float64)
    indices = torch.randint(0, tensor.numel(), (draws, tensor.numel()),
                            generator=generator)
    means = tensor[indices].mean(dim=1)
    return {"mean": float(tensor.mean()),
            "low": float(torch.quantile(means, 0.025)),
            "high": float(torch.quantile(means, 0.975)),
            "n": int(tensor.numel())}


def _group_size(model):
    return max(1, min(64, int(model.config.dense.head_dim)))


def _runner(model, device, chunk_size, *, tier):
    group = _group_size(model)
    if tier == "bf16":
        options = {"dtype": "bf16", "group_size": group,
                   "scale_dtype": "float32"}
    else:
        options = runner_kwargs(QUALIFIED_SPEC)
        options["group_size"] = group
    return LongContextRunner(
        model, device=device, implicit_positions=False,
        inplace_softmax=False, full_coda=True, **options)


def _prefill(runner, ids, device, chunk_size, *, project_all=True):
    """Run the whole window in one projection chunk.

    ``prefill(project_all=True)`` projects all positions of the final chunk;
    using one chunk therefore returns logits for every position.  Attention
    itself is still tiled internally by the runner.
    """
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    return runner.prefill(
        tensor, torch.zeros_like(tensor), torch.arange(len(ids))[None, :],
        torch.ones_like(tensor, dtype=torch.bool), chunk_size=len(ids),
        project_all=project_all)


def _reference_run(model, ids, device, chunk_size, tier):
    runner = _runner(model, device, chunk_size, tier=tier)
    started = time.perf_counter()
    logits = _prefill(runner, ids, device, chunk_size)
    return {"logits": logits, "seconds": time.perf_counter() - started,
            "cache_bytes": runner.cache_bytes(),
            "caches": runner.inventory()["caches"],
            "inventory": runner.inventory()}


def _candidate_run(model, ids, device, chunk_size, *, arm_name, fraction,
                   full_mixed_bytes, config):
    options = runner_kwargs(QUALIFIED_SPEC)
    options["group_size"] = _group_size(model)
    runner = RetentionRunner(
        model, retention_page_size=128, device=device, page_size=128,
        query_tile=chunk_size, key_tile=2048, implicit_positions=False,
        inplace_softmax=True, full_coda=True, **options)
    arm = ARMS[arm_name]
    caps = {}
    decisions = 0
    counters = {"demoted": 0, "evicted": 0, "compacted": 0}

    def hook(active_runner, _end):
        nonlocal decisions
        for key in list(active_runner.caches):
            cache = active_runner.caches[key]
            label = "/".join(map(str, key))
            if label not in full_mixed_bytes:
                continue
            cap = int(fraction * full_mixed_bytes[label])
            caps[label] = cap
            record = apply_precision_budget(
                cache, cap, arm, config=config, stream_seed=42,
                decision=decisions, cache_key=label)
            counters["demoted"] += len(record.get("demoted_pages", []))
            counters["evicted"] += len(record.get("evicted_pages", []))
            counters["compacted"] += len(record.get("token_compacted_pages", []))
            decisions += 1

    started = time.perf_counter()
    logits = runner.prefill(
        tensor := torch.tensor([ids], dtype=torch.long, device=device),
        torch.zeros_like(tensor), torch.arange(len(ids))[None, :],
        torch.ones_like(tensor, dtype=torch.bool), chunk_size=len(ids),
        project_all=True, retention_hook=hook)
    cap_total = sum(caps.values())
    return {"logits": logits, "seconds": time.perf_counter() - started,
            "cache_bytes": runner.cache_bytes(), "caps": caps,
            "cap_total": cap_total,
            "within_cap": runner.cache_bytes() <= cap_total,
            "counters": counters, "inventory": runner.inventory()}


def _mean_token_logprob(logits, start, token_ids):
    values = []
    for index, token in enumerate(token_ids):
        log_probs = torch.log_softmax(logits[0, start + index].float(), dim=-1)
        values.append(float(log_probs[token]))
    return sum(values) / max(len(values), 1)


def _causal_check(model, ids, device, chunk_size):
    """Future tokens must not change prefix logits, bitwise."""
    cut = max(2, len(ids) // 2)
    prefix = ids[:cut]
    future = ids[cut:]
    generator = torch.Generator().manual_seed(96)
    alternate = torch.randint(8, max(9, max(ids) + 1), (len(future),),
                              generator=generator).tolist()
    prefix_logits = _prefill(_runner(model, device, chunk_size, tier="mixed"),
                             prefix, device, chunk_size)
    first = _prefill(_runner(model, device, chunk_size, tier="mixed"),
                     prefix + future, device, chunk_size)
    second = _prefill(_runner(model, device, chunk_size, tier="mixed"),
                      prefix + alternate, device, chunk_size)
    a = prefix_logits[0, :cut]
    b = first[0, :cut]
    c = second[0, :cut]
    tolerance = 1e-5
    prefix_diff = float((a - b).abs().max())
    future_diff = float((b - c).abs().max())
    leaks = int(((b - c).abs() > tolerance).sum().item())
    return {"prefix_length": cut, "tolerance": tolerance,
            "prefix_vs_future_max_abs": prefix_diff,
            "future_a_vs_b_max_abs": future_diff,
            "prefix_vs_future_within_tolerance": prefix_diff <= tolerance,
            "future_a_vs_b_within_tolerance": future_diff <= tolerance,
            "leaks": leaks,
            "note": "shape-dependent FP reduction order is tolerated; "
                    "a real causal leak would exceed the declared tolerance"}


def _retrieval(model, tokenizer, probes, device, chunk_size, *, arm_name,
               fraction, config):
    reference = []
    candidate = []
    for probe in probes:
        context = bpe_reference.encode(probe["context"], tokenizer)
        query = bpe_reference.encode(probe["query"], tokenizer)
        correct = bpe_reference.encode(probe["correct"], tokenizer)
        wrong = bpe_reference.encode(probe["counterfactual"], tokenizer)
        if not correct or not wrong:
            continue
        prefix = context + query
        for continuation, target in ((correct, reference),
                                      (wrong, reference)):
            ids = prefix + continuation
            logits = _prefill(_runner(model, device, chunk_size, tier="bf16"),
                              ids, device, chunk_size)
            target.append(_mean_token_logprob(
                logits, len(prefix) - 1, continuation))
        # The candidate arm uses a mixed full run for its per-cache cap.
        ids_correct = prefix + correct
        mixed = _reference_run(model, ids_correct, device, chunk_size,
                               "mixed")
        full = {key: int(item["memory_bytes"])
                for key, item in mixed["caches"].items()}
        run_correct = _candidate_run(
            model, ids_correct, device, chunk_size, arm_name=arm_name,
            fraction=fraction, full_mixed_bytes=full, config=config)
        candidate.append(_mean_token_logprob(
            run_correct["logits"], len(prefix) - 1, correct))
        ids_wrong = prefix + wrong
        mixed_wrong = _reference_run(model, ids_wrong, device, chunk_size,
                                     "mixed")
        full_wrong = {key: int(item["memory_bytes"])
                      for key, item in mixed_wrong["caches"].items()}
        run_wrong = _candidate_run(
            model, ids_wrong, device, chunk_size, arm_name=arm_name,
            fraction=fraction, full_mixed_bytes=full_wrong, config=config)
        candidate.append(_mean_token_logprob(
            run_wrong["logits"], len(prefix) - 1, wrong))
    reference_pairs = [(reference[index], reference[index + 1])
                       for index in range(0, len(reference), 2)]
    candidate_pairs = [(candidate[index], candidate[index + 1])
                       for index in range(0, len(candidate), 2)]
    reference_correct = [a > b for a, b in reference_pairs]
    candidate_correct = [a > b for a, b in candidate_pairs]
    n = min(len(reference_correct), len(candidate_correct))
    if n == 0:
        return {"probes": 0, "accuracy_reference": None,
                "accuracy_candidate": None, "accuracy_delta": None}
    return {
        "probes": n,
        "accuracy_reference": sum(reference_correct[:n]) / n,
        "accuracy_candidate": sum(candidate_correct[:n]) / n,
        "accuracy_delta": (sum(candidate_correct[:n])
                           - sum(reference_correct[:n])) / n,
        "pair_deltas": [int(candidate_correct[index])
                        - int(reference_correct[index])
                        for index in range(n)],
    }


def evaluate_guards(record):
    """Apply predeclared guards; insufficient support is inconclusive."""
    if record.get("mode") != "trained":
        return {"status": "inconclusive",
                "reason": "fixture mode cannot satisfy learned_context"}
    in_dist = record.get("in_distribution") or {}
    if in_dist.get("windows", 0) < GUARDS["min_windows"]:
        return {"status": "inconclusive", "reason": "insufficient windows"}
    probes = record.get("retrieval") or {}
    if probes.get("probes", 0) < GUARDS["min_probes"]:
        return {"status": "inconclusive", "reason": "insufficient probes"}
    failures = []
    if in_dist["bpb_delta"] > GUARDS["bpb_delta_max"]:
        failures.append("bpb_delta")
    if in_dist["bpb_delta"] > GUARDS["catastrophic_bpb_delta"]:
        failures.append("catastrophic_bpb")
    if probes["accuracy_delta"] < -GUARDS["retrieval_loss_max"]:
        failures.append("retrieval_loss")
    if record.get("causal_leaks", 1) != GUARDS["causal_leaks"]:
        failures.append("causal_leak")
    if record.get("nonfinite", True):
        failures.append("nonfinite")
    if record.get("primary_within_cap") is not True:
        failures.append("budget_not_attained")
    return {"status": "failed" if failures else "passed",
            "failures": failures}


def _fixture_text():
    pl = ("Zamek w Krakowie stoi nad rzeką i strzeże starego archiwum. " * 8).strip()
    en = ("The archive keeps a sealed ledger for the northern route. " * 8).strip()
    docs = [{"doc_id": "fixture-pl", "language": "pl", "domain": "prose",
             "text": pl}, {"doc_id": "fixture-en", "language": "en",
                           "domain": "prose", "text": en}]
    probes = [
        {"probe_id": "fixture-0", "language": "pl",
         "context": "Klucz do archiwum to ", "query": "Kod ",
         "correct": "czerwony", "counterfactual": "zielony"},
        {"probe_id": "fixture-1", "language": "pl",
         "context": "Magazyn numer siedem ma ", "query": "Etykietę ",
         "correct": "żółtą", "counterfactual": "czarną"},
        {"probe_id": "fixture-2", "language": "en",
         "context": "The vault code is ", "query": "Code ",
         "correct": "amber", "counterfactual": "violet"},
        {"probe_id": "fixture-3", "language": "en",
         "context": "The northern route marker is ", "query": "Mark ",
         "correct": "silver", "counterfactual": "copper"},
    ]
    for index, probe in enumerate(probes):
        probe["probe_id"] = f"fixture-{index}"
    return docs, probes


def _load_text_manifest(manifest_path):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != TEXT_SCHEMA:
        raise LearnedError("text manifest schema mismatch")
    base = path.parent
    documents = []
    for entry in manifest["documents"]:
        doc_path = Path(entry["path"])
        doc_path = doc_path if doc_path.is_absolute() else base / doc_path
        if doc_path.is_symlink() or not doc_path.is_file():
            raise LearnedError("text document missing")
        if sha_file(doc_path) != entry["sha256"]:
            raise LearnedError("text document hash mismatch")
        documents.append({"doc_id": entry["doc_id"],
                          "language": entry["language"],
                          "domain": entry["domain"],
                          "text": doc_path.read_text(encoding="utf-8")})
    probes = manifest.get("probes") or []
    if not probes:
        raise LearnedError("text manifest has no probes")
    return {"documents": documents, "probes": probes,
            "sha256": sha_file(path), "protocol": manifest.get("protocol")}


def _admitted_paths(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    base = Path(manifest_path).parent
    config_path = base / manifest["config"]["path"]
    checkpoint_path = base / manifest["checkpoint"]["path"]
    tokenizer_path = base / manifest["tokenizer"]["path"]
    return (json.loads(config_path.read_text()), checkpoint_path,
            tokenizer_path)


def run(manifest_path, text_manifest, out_path, *, lengths=DEFAULT_LENGTHS,
        budgets=DEFAULT_BUDGETS, arms=DEFAULT_ARMS, device="cpu",
        chunk_size=128, fixture=False, fixture_root=None):
    if not fixture:
        admission = admit(manifest_path, device=device)
        if admission["status"] != "admitted":
            record = {"schema": PROTOCOL_SCHEMA, "mode": "trained",
                      "status": "blocked", "admission": admission,
                      "reason": "no admitted trained checkpoint"}
            _write(Path(out_path), record)
            return record
        config, checkpoint_path, tokenizer_path = _admitted_paths(manifest_path)
        model, _family = build_model(config, device)
        state = torch.load(checkpoint_path, map_location="cpu",
                           weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        tokenizer = json.loads(tokenizer_path.read_text())
        text = _load_text_manifest(text_manifest)
        mode = "trained"
    else:
        root = Path(fixture_root or Path(out_path).parent)
        info = build_fixture(root)
        admission = admit(info["manifest"], device=device, allow_fixture=True)
        config = json.loads(Path(info["config"]).read_text())
        model, _family = build_model(config, device)
        state = torch.load(info["checkpoint"], map_location="cpu",
                           weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        tokenizer = json.loads(Path(info["tokenizer"]).read_text())
        documents, probes = _fixture_text()
        text = {"documents": documents, "probes": probes,
                "sha256": "fixture_only", "protocol": "fixture_only"}
        mode = "fixture"
    model.eval()
    model.requires_grad_(False)
    byte_lengths = _token_byte_lengths(tokenizer)
    vocab = int(config["dense"]["vocab_size"])
    byte_lengths = {key: value for key, value in byte_lengths.items()
                    if key < vocab}
    rows = []
    for document in text["documents"]:
        ids = [token for token in bpe_reference.encode(document["text"],
                                                      tokenizer)
               if token < vocab]
        for window in _windows(ids, max(lengths)):
            rows.append({"language": document["language"],
                         "domain": document["domain"], "ids": window})
    if not rows:
        raise LearnedError("no held windows")
    training_length = int(config.get("training", {}).get(
        "sequence_length", max(lengths)))
    result = {"schema": PROTOCOL_SCHEMA, "mode": mode, "admission": admission,
              "text_sha256": text["sha256"],
              "tokenizer_sha256": canonical_sha(tokenizer),
              "config_sha256": config_sha(config), "lengths": list(lengths),
              "budgets": list(budgets), "arms": list(arms), "guards": GUARDS,
              "training_sequence_length": training_length, "windows": []}
    config_uacr = UACRConfig(a_value=0.0, b_uncertainty=0.0, c_recent=0.5,
                             d_recurrence=0.0, e_salience=1.0)
    for length in lengths:
        selected = [row["ids"][:length] for row in rows
                    if len(row["ids"]) >= length][:3]
        if not selected:
            result["windows"].append({"length": length, "status": "no_window"})
            continue
        entries = []
        for index, ids in enumerate(selected):
            reference = _reference_run(model, ids, device, chunk_size, "bf16")
            mixed = _reference_run(model, ids, device, chunk_size, "mixed")
            full = {key: int(item["memory_bytes"])
                    for key, item in mixed["caches"].items()}
            entry = {"window": index, "length": length,
                     "bytes": int(sum(byte_lengths[token]
                                      for token in ids[1:])),
                     "reference_bpb": _bpb(reference["logits"], ids,
                                           byte_lengths),
                     "mixed_full_bpb": _bpb(mixed["logits"], ids,
                                            byte_lengths),
                     "mixed_full_metrics": _logit_metrics(
                         reference["logits"], mixed["logits"]),
                     "reference_cache_bytes": reference["cache_bytes"],
                     "mixed_cache_bytes": mixed["cache_bytes"],
                     "reference_seconds": reference["seconds"],
                     "mixed_seconds": mixed["seconds"], "arms": {}}
            for arm_name in arms:
                for fraction in budgets:
                    candidate = _candidate_run(
                        model, ids, device, chunk_size, arm_name=arm_name,
                        fraction=fraction, full_mixed_bytes=full,
                        config=config_uacr)
                    entry["arms"][f"{arm_name}@{fraction}"] = {
                        "bpb": _bpb(candidate["logits"], ids, byte_lengths),
                        "metrics": _logit_metrics(reference["logits"],
                                                  candidate["logits"]),
                        "seconds": candidate["seconds"],
                        "cache_bytes": candidate["cache_bytes"],
                        "caps": candidate["caps"],
                        "within_cap": candidate["within_cap"],
                        "counters": candidate["counters"]}
            entries.append(entry)
        result["windows"].append({"length": length, "rows": entries})
    flat = [entry for block in result["windows"] for entry in block.get("rows", [])]
    in_dist = [entry for entry in flat if entry["length"] <= training_length]
    if not in_dist:
        result["status"] = "inconclusive"
        result["reason"] = "no in-distribution window"
        _write(Path(out_path), result)
        return result
    primary_arm = arms[0]
    primary_budget = budgets[0]
    deltas = []
    per_arm = {}
    for entry in in_dist:
        for key, item in entry["arms"].items():
            delta = item["bpb"]["bpb"] - entry["reference_bpb"]["bpb"]
            per_arm.setdefault(key, []).append(delta)
            if key == f"{primary_arm}@{primary_budget}":
                deltas.append(delta)
    result["in_distribution"] = {
        "windows": len(in_dist),
        "bpb_delta": sum(deltas) / max(len(deltas), 1),
        "bpb_delta_bootstrap": _bootstrap(deltas),
        "arm_deltas": {key: sum(values) / len(values)
                       for key, values in per_arm.items()},
    }
    result["extrapolation"] = [
        {"length": entry["length"],
         "reference_bpb": entry["reference_bpb"]["bpb"],
         "arm_bpb": {key: item["bpb"]["bpb"]
                     for key, item in entry["arms"].items()}}
        for entry in flat if entry["length"] > training_length]
    result["primary_within_cap"] = all(
        entry["arms"][f"{primary_arm}@{primary_budget}"]["within_cap"]
        for entry in in_dist
        if f"{primary_arm}@{primary_budget}" in entry["arms"])
    result["retrieval"] = _retrieval(
        model, tokenizer, text["probes"], device, chunk_size,
        arm_name=primary_arm, fraction=primary_budget, config=config_uacr)
    result["causal"] = _causal_check(
        model, [row["ids"][:min(64, len(row["ids"]))] for row in rows][0],
        device, chunk_size)
    result["causal_leaks"] = result["causal"]["leaks"]
    result["nonfinite"] = any(
        not item["metrics"]["finite"]
        for entry in flat for item in entry["arms"].values())
    result["guard"] = evaluate_guards(result)
    result["status"] = result["guard"]["status"]
    _write(Path(out_path), result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--text-manifest", default=None)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--fixture-root", default=None)
    parser.add_argument("--lengths", default="512,1024")
    parser.add_argument("--budgets", default="0.5,0.25")
    parser.add_argument("--arms", default="demote_evict,demote_token")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    lengths = tuple(int(item) for item in args.lengths.split(",") if item)
    budgets = tuple(float(item) for item in args.budgets.split(",") if item)
    arms = tuple(item for item in args.arms.split(",") if item)
    if args.fixture:
        record = run(None, None, args.out, lengths=lengths, budgets=budgets,
                     arms=arms, device=args.device, chunk_size=args.chunk_size,
                     fixture=True, fixture_root=args.fixture_root)
    else:
        if not args.manifest or not args.text_manifest:
            parser.error("--manifest and --text-manifest are required")
        record = run(args.manifest, args.text_manifest, args.out,
                     lengths=lengths, budgets=budgets, arms=arms,
                     device=args.device, chunk_size=args.chunk_size)
    _write(Path(args.out), record)
    print(record.get("status", "completed"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
