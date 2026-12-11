#!/usr/bin/env python3
"""T0098 unified mature-checkpoint evaluation runner.

This integrates the existing T0084 candidate contract, T0096 pooled-BPB /
guard convention and T0097 probe/curve path.  It adds a versioned evaluation
plan, native-A2 BPB reported separately from NTP, expert/pass routing
diagnostics, packed/full-cache retention controls, exact MTP acceptance, and a
resumable per-cell evidence log that cannot double count.

A trained result requires an admitted checkpoint plus a matching plan,
tokenizer and data-rights identity.  Without those the trained record is
``blocked`` and ``real_learned_evaluation`` is ``not_run``.  The fixture mode
is executable correctness evidence only and never a learned claim.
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

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import bpe_reference  # noqa: E402
import t0096_checkpoint as t96  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0097_curriculum as cur  # noqa: E402
import t0097_eval as t97e  # noqa: E402
from splot.long_context import LongContextRunner  # noqa: E402
from splot.moe import routing_summary  # noqa: E402
from splot.retention import RetentionRunner  # noqa: E402
from splot.speculative import ModelRunner, generate  # noqa: E402
from t0084_capability import BOUNDARY_ID, EOS_ID  # noqa: E402
from t0096_learned import GUARDS  # noqa: E402

PLAN_SCHEMA = "splot-T0098-eval-plan-v1"
REPORT_SCHEMA = "splot-T0098-eval-report-v1"
CELL_SCHEMA = "splot-T0098-eval-cell-v1"
RESUME_SCHEMA = "splot-T0098-eval-resume-v1"
TASKS = ("retrieval", "multihop", "counterfactual", "copy")
LANGUAGES = ("pl", "en")
DOMAINS = ("prose", "reference")
BPB_LENGTHS = (512, 1024, 2048)
A2_LENGTHS = (512, 1024)
FILLERS = (3, 24)
MAX_EVAL_TOKENS = 4096


class EvalError(RuntimeError):
    pass


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _sha(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def _max_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plan_sha(plan):
    return _sha({key: value for key, value in plan.items()
                 if key != "plan_sha256"})


def build_plan(*, manifest_path, fixture_info=None):
    manifest = json.loads(Path(manifest_path).read_text())
    base = Path(manifest_path).parent
    plan = {
        "schema": PLAN_SCHEMA,
        "plan_id": "t0098-fixture-eval-v1" if fixture_info else
                   "t0098-trained-eval-v1",
        "version": 1,
        "frozen": True,
        "sealed": False,
        "scope": manifest.get("scope"),
        "manifest_sha256": _sha_file(manifest_path),
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "tokenizer_sha256": manifest["tokenizer"]["sha256"],
        "model_digest": (manifest.get("expected") or {}).get("model_digest"),
        "data_rights_sha256": (manifest.get("data_rights") or {}).get("sha256"),
        "panels": {
            "bpb_lengths": list(BPB_LENGTHS),
            "a2_lengths": list(A2_LENGTHS),
            "languages": list(LANGUAGES),
            "domains": list(DOMAINS),
            "tasks": list(TASKS),
            "fillers": list(FILLERS),
            "retention_length": 256,
            "mtp_max_new_tokens": 6,
            "routing_length": 256,
        },
        "guards": GUARDS,
        "claim_policy": "no learned claim from fixture; trained requires "
                        "admitted checkpoint, tokenizer and rights",
    }
    plan["plan_sha256"] = _plan_sha(plan)
    return plan


def _rights_record(manifest, base):
    entry = manifest.get("data_rights") or {}
    path = base / (entry.get("path") or entry.get("registry") or "")
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    if entry.get("sha256") and _sha_file(path) != entry["sha256"]:
        raise EvalError("data-rights registry SHA mismatch")
    return value


def admit(manifest_path, plan_path, *, allow_fixture):
    manifest_path = Path(manifest_path)
    plan = json.loads(Path(plan_path).read_text())
    if plan.get("schema") != PLAN_SCHEMA:
        raise EvalError("evaluation plan schema mismatch")
    if plan.get("frozen") is not True or plan.get("sealed") is not False:
        raise EvalError("plan must be frozen and unsealed")
    if plan.get("plan_sha256") != _plan_sha(plan):
        raise EvalError("evaluation plan SHA mismatch")
    manifest = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    if plan.get("manifest_sha256") != _sha_file(manifest_path):
        raise EvalError("manifest changed after plan freeze")
    if plan["checkpoint_sha256"] != manifest["checkpoint"]["sha256"]:
        raise EvalError("checkpoint SHA does not match plan")
    if plan["tokenizer_sha256"] != manifest["tokenizer"]["sha256"]:
        raise EvalError("tokenizer SHA does not match plan")
    if plan["model_digest"] != (manifest.get("expected") or {}).get(
            "model_digest"):
        raise EvalError("model digest does not match plan")
    rights = _rights_record(manifest, base)
    if rights is None:
        raise EvalError("data-rights registry missing")
    if plan.get("scope") == "trained" and rights.get("scope") != "trained":
        raise EvalError("trained evaluation requires trained rights scope")
    loaded, blocked = t97e._load_model(manifest_path, allow_fixture=allow_fixture)
    if blocked is not None:
        return None, plan, rights, blocked
    loaded["checkpoint"]["scope"] = manifest.get("scope")
    return loaded, plan, rights, None


def _cell(cell_id, kind, payload, *, oracle=True):
    body = {"schema": CELL_SCHEMA, "cell_id": cell_id, "kind": kind,
            "payload": payload, "oracle_passed": bool(oracle)}
    body["cell_sha256"] = _sha(body)
    return body


def _document_long(tokenizer, language, domain, target_tokens):
    """Build a long document from repeated short segments.

    ``EvalTokenizer.encode`` caps one call at 4096 UTF-8 bytes; concatenating
    segment encodings keeps the document boundary and byte denominators exact
    without bypassing that input cap.
    """
    base = t97e._neutral(language, 1)
    ids, byte_lengths = [], []
    while len(ids) < target_tokens:
        part = tokenizer.encode(base)
        if not part:
            raise EvalError("empty document segment")
        ids.extend(part)
        byte_lengths.extend(len(tokenizer.token_bytes(token))
                            for token in part)
    return cur.Document(
        doc_id=f"eval-{language}-{domain}", tokens=tuple(ids),
        byte_lengths=tuple(byte_lengths), language=language, domain=domain)


def _bpb_cell(model, tokenizer, language, domain, length):
    document = _document_long(tokenizer, language, domain,
                              max(1200, length + 16))
    result = t97e._bpb_window(model, document, length)
    rows = result.pop("rows")
    result["windows"] = len(rows)
    result["window_details"] = [{
        key: row[key] for key in (
            "window", "length", "target_tokens", "ntp_labels", "nll", "bytes",
            "bpb", "torch_nll", "nll_delta")}
        | {"torch_nll_matches": row["nll_delta"] <= 5e-3,
           "label_oracle_passed": row["label_oracle"]["passed"]}
        for row in rows]
    result["all_torch_nll_match"] = all(row["nll_delta"] <= 5e-3
                                        for row in rows)
    result["all_label_oracles"] = all(row["label_oracle"]["passed"]
                                      for row in rows)
    result["language"] = language
    result["domain"] = domain
    oracle = (result["all_torch_nll_match"] and result["all_label_oracles"]
              and result["byte_denominator_exact"])
    return _cell(f"bpb:{language}:{domain}:{length}", "bpb_ntp", result,
                 oracle=oracle)


def _a2_bpb_cell(model, tokenizer, language, domain, length):
    document = _document_long(tokenizer, language, domain,
                              max(1200, length + 16))
    stage = cur.Stage(length, max(length, 1), 0)
    plan = cur.CurriculumPlan((document,), (stage,))
    windows = plan.windows(0)
    rows = []
    total_nll = 0.0
    total_bytes = 0
    for window in windows:
        tensors = plan.tensors([window], pad_to=length)
        ids, docs, positions, valid = tensors["inputs"]
        with torch.no_grad():
            output = model(ids, docs, positions, valid, loops=2,
                           readouts=(2,), offset2_depths=(2,))
        logits = output.offset2[2].float()[0]
        labels = tensors["labels"][2][0]
        log_probs = torch.log_softmax(logits, dim=-1)
        torch_nll = float(F.cross_entropy(
            logits, labels, ignore_index=cur.IGNORE, reduction="sum"))
        nll = 0.0
        byte_count = 0
        for position in range(window.input_length):
            label = int(labels[position])
            if label == cur.IGNORE:
                continue
            nll += float(-log_probs[position, label])
            if label == cur.EOS:
                byte_count += 0
            else:
                target_index = position + 1
                if target_index >= len(document.byte_lengths):
                    raise EvalError("A2 target outside document")
                byte_count += document.byte_lengths[target_index]
        rows.append({
            "window": window.window_index, "length": window.input_length,
            "a2_labels": window.a2_labels, "nll": nll, "bytes": byte_count,
            "bpb": nll / (math.log(2.0) * byte_count) if byte_count else None,
            "torch_nll": torch_nll, "nll_delta": abs(torch_nll - nll),
            "torch_nll_matches": abs(torch_nll - nll) <= 5e-3,
        })
        total_nll += nll
        total_bytes += byte_count
    source_bytes = sum(document.byte_lengths[1:])
    payload = {
        "language": language, "domain": domain, "length": length,
        "windows": len(rows), "rows": rows, "nll_nats": total_nll,
        "bytes": total_bytes, "source_bytes": source_bytes,
        "byte_denominator_exact": total_bytes == source_bytes,
        "bpb": total_nll / (math.log(2.0) * total_bytes)
        if total_bytes else None,
        "all_torch_nll_match": all(row["torch_nll_matches"] for row in rows),
        "separate_from_ntp": True,
    }
    oracle = payload["all_torch_nll_match"] and payload["byte_denominator_exact"]
    return _cell(f"a2:{language}:{domain}:{length}", "bpb_a2", payload,
                 oracle=oracle)


def _probe(language, task):
    if language == "pl":
        table = {
            "retrieval": {
                "support": "Klucz do archiwum to bursztyn.",
                "query": "Pytanie: jaki jest klucz do archiwum? Odpowiedź:",
                "correct": "bursztyn",
                "choices": ["bursztyn", "fiolet", "miedź", "srebro"]},
            "multihop": {
                "support": ("Klucz do archiwum to bursztyn. "
                            "Bursztyn otwiera północne drzwi."),
                "query": "Pytanie: które drzwi otwiera klucz do archiwum? Odpowiedź:",
                "correct": "północne",
                "choices": ["północne", "południowe", "wschodnie", "zachodnie"]},
            "counterfactual": {
                "support": "Klucz do archiwum to bursztyn.",
                "query": "Pytanie: gdyby klucz był fioletowy, jaki byłby jego kolor? Odpowiedź:",
                "correct": "fioletowy",
                "choices": ["fioletowy", "bursztynowy", "miedziany", "srebrny"]},
            "copy": {
                "support": "Hasło kopiowania to bursztyn bursztyn.",
                "query": "Pytanie: jakie jest hasło kopiowania? Odpowiedź:",
                "correct": "bursztyn",
                "choices": ["bursztyn", "miedź", "srebro", "fiolet"]},
        }
    else:
        table = {
            "retrieval": {
                "support": "The archive key is amber.",
                "query": "Question: what is the archive key? Answer:",
                "correct": "amber",
                "choices": ["amber", "violet", "copper", "silver"]},
            "multihop": {
                "support": ("The archive key is amber. "
                            "Amber opens the north door."),
                "query": "Question: which door does the archive key open? Answer:",
                "correct": "north",
                "choices": ["north", "south", "east", "west"]},
            "counterfactual": {
                "support": "The archive key is amber.",
                "query": "Question: if the archive key were violet, what color would it be? Answer:",
                "correct": "violet",
                "choices": ["violet", "amber", "copper", "silver"]},
            "copy": {
                "support": "The copy code word is amber amber.",
                "query": "Question: what is the copy code word? Answer:",
                "correct": "amber",
                "choices": ["amber", "copper", "silver", "violet"]},
        }
    return table[task]


def _prompt(tokenizer, *, language, task, filler_repetitions):
    probe = _probe(language, task)
    parts = [("support", probe["support"]),
             ("filler", t97e._neutral(language, filler_repetitions)),
             ("question", probe["query"])]
    input_ids, document_ids, position_ids, valid, rows = [], [], [], [], []
    position = 0
    for index, (role, text) in enumerate(parts):
        ids = tokenizer.encode(text)
        if not ids:
            raise EvalError("empty prompt segment")
        start = len(input_ids)
        for token in ids:
            input_ids.append(token)
            document_ids.append(0)
            position_ids.append(position)
            valid.append(True)
            position += 1
        rows.append({"role": role, "token_start": start,
                     "token_end": len(input_ids), "text": text})
        if index != len(parts) - 1:
            input_ids.append(BOUNDARY_ID)
            document_ids.append(0)
            position_ids.append(position)
            valid.append(True)
            position += 1
    support = next(row for row in rows if row["role"] == "support")
    question = next(row for row in rows if row["role"] == "question")
    distance = question["token_start"] - support["token_end"]
    prompt = {
        "language": language, "task": task, "family": (
            "counterfactual" if task == "counterfactual" else "factual"),
        "support": probe["support"], "query": probe["query"],
        "correct": probe["correct"], "choices": probe["choices"],
        "input_ids": input_ids, "document_ids": document_ids,
        "position_ids": position_ids, "valid": valid, "segments": rows,
        "support_token_span": [support["token_start"], support["token_end"]],
        "query_token_start": question["token_start"],
        "support_to_query_distance_tokens": distance,
        "distance_bucket": t97e._distance_bucket(distance),
        "filler_repetitions": filler_repetitions,
    }
    prompt["prompt_sha256"] = _sha(prompt)
    return prompt


def _probe_cell(model, tokenizer, language, task, filler):
    prompt = _prompt(tokenizer, language=language, task=task,
                     filler_repetitions=filler)
    scored = {}
    for choice in prompt["choices"]:
        scored[choice] = t97e._candidate_logprob(model, prompt, choice, tokenizer)
    selected = max(sorted(scored),
                   key=lambda choice: scored[choice]["mean_logprob"])
    selected_score = dict(scored[selected])
    selected_score["_tokenizer"] = tokenizer
    oracle = t97e._oracle(prompt, selected_score)
    leakage = t97e._leakage(prompt)
    leakage_gate = (task == "counterfactual" or
                    leakage["answer_only_in_support"])
    payload = {
        "language": language, "task": task, "filler": filler,
        "distance": prompt["support_to_query_distance_tokens"],
        "distance_bucket": prompt["distance_bucket"],
        "prompt_sha256": prompt["prompt_sha256"],
        "candidates": {choice: {key: scored[choice][key] for key in (
            "candidate", "mean_logprob", "sum_logprob", "candidate_token_count",
            "target_count_including_eos")} for choice in prompt["choices"]},
        "selected": selected, "correct": prompt["correct"],
        "correct_selected": selected == prompt["correct"],
        "margin": scored[selected]["mean_logprob"] - max(
            value["mean_logprob"] for choice, value in scored.items()
            if choice != selected),
        "oracle": oracle,
        "leakage": leakage,
        "leakage_gate": leakage_gate,
        "greedy": t97e._greedy(model, prompt, tokenizer, max_new_tokens=6),
    }
    oracle_ok = oracle["passed"] and leakage_gate
    return _cell(f"probe:{language}:{task}:{filler}", "capability_probe",
                 payload, oracle=oracle_ok)


def _routing_cell(model, tokenizer, length):
    document = _document_long(tokenizer, "en", "prose", length)
    stage = cur.Stage(512, max(512, 1), 0)
    plan = cur.CurriculumPlan((document,), (stage,))
    window = plan.windows(0)[0]
    tensors = plan.tensors([window], pad_to=512)
    ids, docs, positions, valid = tensors["inputs"]
    with torch.no_grad():
        output = model(ids, docs, positions, valid, loops=2,
                       readouts=(1, 2))
    summary = routing_summary(output.routing, docs, positions)
    compact = {}
    for key, value in summary.items():
        label = "/".join(map(str, key))
        compact[label] = value
    pass_loads = {}
    for label, value in compact.items():
        depth = label.split("/")[1]
        bucket = pass_loads.setdefault(depth, [0] * len(value["assignments"]))
        for index, count in enumerate(value["assignments"]):
            bucket[index] += count
    payload = {"length": length, "passes": sorted(pass_loads),
               "expert_loads_by_pass": pass_loads,
               "routes": compact,
               "balance_loss": float(output.balance_loss),
               "total_assignments": sum(sum(row) for row in
                                        pass_loads.values())}
    oracle = all(value["tokens"] > 0 for value in compact.values())
    return _cell(f"routing:{length}", "routing", payload, oracle=oracle)


def _native_logits(model, ids):
    tensor = torch.tensor([ids], dtype=torch.long)
    docs = torch.zeros_like(tensor)
    positions = torch.arange(len(ids))[None, :]
    valid = torch.ones_like(tensor, dtype=torch.bool)
    with torch.no_grad():
        output = model(tensor, docs, positions, valid, loops=2)
    return output.logits[2].float()


def _retention_cell(model, tokenizer, length):
    ids = tokenizer.encode(t97e._neutral("en", 8))[:length]
    if len(ids) < 32:
        raise EvalError("retention prompt too short")
    native = _native_logits(model, ids)
    group = max(1, min(64, int(model.config.dense.head_dim)))
    results = {}
    try:
        packed = LongContextRunner(
            model, dtype="bf16", page_size=128, group_size=group,
            scale_dtype="float32", full_coda=True)
        tensor = torch.tensor([ids], dtype=torch.long)
        logits = packed.prefill(
            tensor, torch.zeros_like(tensor),
            torch.arange(len(ids))[None, :], torch.ones_like(tensor, dtype=torch.bool),
            chunk_size=len(ids), project_all=True)
        results["packed_full_cache"] = {
            "max_abs_delta": float((logits.detach().float() - native).abs().max()),
            "argmax_equal": float((logits.argmax(-1) == native.argmax(-1))
                                  .float().mean()),
            "cache_bytes": packed.cache_bytes(),
        }
    except Exception as exc:  # independent diagnostic must not fake a pass
        results["packed_full_cache"] = {"status": "blocked",
                                        "reason": type(exc).__name__}
    try:
        retention = RetentionRunner(
            model, retention_page_size=128, dtype="bf16", page_size=128,
            group_size=group, scale_dtype="float32", full_coda=True)
        tensor = torch.tensor([ids], dtype=torch.long)
        logits = retention.prefill(
            tensor, torch.zeros_like(tensor),
            torch.arange(len(ids))[None, :], torch.ones_like(tensor, dtype=torch.bool),
            chunk_size=len(ids), project_all=True)
        results["retention_no_eviction"] = {
            "max_abs_delta": float((logits.detach().float() - native).abs().max()),
            "argmax_equal": float((logits.argmax(-1) == native.argmax(-1))
                                  .float().mean()),
            "cache_bytes": retention.cache_bytes(),
        }
    except Exception as exc:
        results["retention_no_eviction"] = {"status": "blocked",
                                            "reason": type(exc).__name__}
    payload = {"length": len(ids), "controls": results,
               "native_max_abs": float(native.abs().max())}
    oracle = all(entry.get("max_abs_delta", 1e9) <= 0.05
                 for entry in results.values())
    return _cell(f"retention:{length}", "retention_control", payload,
                 oracle=oracle)


def _mtp_cell(model, tokenizer, max_new_tokens=6):
    prompt = tokenizer.encode("The archive key is amber. Question: what is the key? Answer:")
    prompt = prompt[:128]
    if not prompt:
        raise EvalError("empty MTP prompt")
    target = ModelRunner(model.eval(), loops=2, offset2=True)
    shallow = ModelRunner(model.eval(), loops=2, offset2=True)
    result = generate(target, shallow, prompt, max_new_tokens,
                      strategy="D1", draft_length=2, greedy=True,
                      eos=EOS_ID)
    reference = list(prompt)
    ids = list(prompt)
    for _ in range(max_new_tokens):
        logits = _native_logits(model, ids)[0, -1]
        token = int(torch.argmax(logits))
        reference.append(token)
        ids.append(token)
        if token == EOS_ID:
            break
    baseline = {"token_ids": reference[len(prompt):]}
    payload = {
        "tokens": list(result.tokens),
        "baseline_tokens": baseline["token_ids"],
        "exact_equal": list(result.tokens) == baseline["token_ids"],
        "proposed": result.proposed, "accepted": result.accepted,
        "rejected": result.rejected, "rounds": result.rounds,
        "acceptance_rate": result.accepted / result.proposed
        if result.proposed else None,
        "greedy": True, "strategy": "D1",
    }
    oracle = payload["exact_equal"] and result.rejected == 0
    return _cell("mtp:acceptance", "mtp_acceptance", payload, oracle=oracle)


def _cells(model, tokenizer, plan):
    panels = plan["panels"]
    for language in panels["languages"]:
        for domain in panels["domains"]:
            for length in panels["bpb_lengths"]:
                if language == "en" or domain == "prose":
                    yield _bpb_cell(model, tokenizer, language, domain, length)
    for language in panels["languages"]:
        for domain in panels["domains"]:
            for length in panels["a2_lengths"]:
                if language == "en" or domain == "prose":
                    yield _a2_bpb_cell(model, tokenizer, language, domain, length)
    for language in panels["languages"]:
        for task in panels["tasks"]:
            for filler in panels["fillers"]:
                yield _probe_cell(model, tokenizer, language, task, filler)
    yield _routing_cell(model, tokenizer, panels["routing_length"])
    yield _retention_cell(model, tokenizer, panels["retention_length"])
    yield _mtp_cell(model, tokenizer, panels["mtp_max_new_tokens"])


def _load_cells(path, plan, manifest_sha):
    cells = {}
    if not Path(path).is_file():
        return cells
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cell = json.loads(line)
        if cell.get("schema") != CELL_SCHEMA:
            raise EvalError("resume cell schema mismatch")
        if cell.get("plan_sha256") != plan["plan_sha256"]:
            raise EvalError("resume plan mismatch")
        if cell.get("manifest_sha256") != manifest_sha:
            raise EvalError("resume manifest mismatch")
        if cell["cell_id"] in cells:
            raise EvalError("duplicate resume cell")
        cells[cell["cell_id"]] = cell
    return cells


def _aggregate(cells, *, plan, loaded, rights, fixture):
    ntp = [cell for cell in cells.values() if cell["kind"] == "bpb_ntp"]
    a2 = [cell for cell in cells.values() if cell["kind"] == "bpb_a2"]
    probes = [cell for cell in cells.values()
              if cell["kind"] == "capability_probe"]
    routing = [cell for cell in cells.values() if cell["kind"] == "routing"]
    retention = [cell for cell in cells.values()
                 if cell["kind"] == "retention_control"]
    mtp = [cell for cell in cells.values() if cell["kind"] == "mtp_acceptance"]
    def pooled(records):
        nll = sum(record["payload"]["nll_nats"] for record in records)
        bytes_ = sum(record["payload"]["bytes"] for record in records)
        return {"nll_nats": nll, "bytes": bytes_,
                "bpb": nll / (math.log(2.0) * bytes_) if bytes_ else None,
                "cells": len(records)}
    capability = {}
    for cell in probes:
        payload = cell["payload"]
        key = f"{payload['language']}:{payload['task']}"
        bucket = capability.setdefault(key, {
            "probes": 0, "correct": 0, "sum_margin": 0.0,
            "oracles_passed": 0, "leakage_gates_passed": 0})
        bucket["probes"] += 1
        bucket["correct"] += int(payload["correct_selected"])
        bucket["sum_margin"] += payload["margin"]
        bucket["oracles_passed"] += int(payload["oracle"]["passed"])
        bucket["leakage_gates_passed"] += int(payload["leakage_gate"])
    for bucket in capability.values():
        bucket["accuracy"] = bucket["correct"] / bucket["probes"]
        bucket["mean_margin"] = bucket["sum_margin"] / bucket["probes"]
    report = {
        "schema": REPORT_SCHEMA,
        "mode": "fixture_only" if fixture else "trained",
        "status": "inconclusive" if fixture else "completed",
        "learned_claim": False,
        "real_learned_evaluation": "not_run" if fixture else "measured",
        "plan_sha256": plan["plan_sha256"],
        "checkpoint": loaded["checkpoint"],
        "tokenizer": {"sha256": loaded["tokenizer_sha256"],
                      "vocab_size": loaded["tokenizer"].vocab_size},
        "rights": {"scope": rights.get("scope"),
                   "identity": rights.get("identity")},
        "cells": {kind: sum(1 for cell in cells.values() if cell["kind"] == kind)
                  for kind in sorted({cell["kind"] for cell in cells.values()})},
        "bpb_ntp": {"overall": pooled(ntp),
                    "by_cell": {cell["cell_id"]: {
                        "nll_nats": cell["payload"]["nll_nats"],
                        "bytes": cell["payload"]["bytes"],
                        "bpb": cell["payload"]["bpb"]}
                        for cell in ntp}},
        "bpb_native_a2": {"overall": pooled(a2),
                          "by_cell": {cell["cell_id"]: {
                              "nll_nats": cell["payload"]["nll_nats"],
                              "bytes": cell["payload"]["bytes"],
                              "bpb": cell["payload"]["bpb"]}
                              for cell in a2}},
        "capability": capability,
        "routing": routing[0]["payload"] if routing else None,
        "retention": retention[0]["payload"] if retention else None,
        "mtp": mtp[0]["payload"] if mtp else None,
        "oracles": {
            "all_cells": all(cell["oracle_passed"] for cell in cells.values()),
            "ntp": all(cell["oracle_passed"] for cell in ntp),
            "a2": all(cell["oracle_passed"] for cell in a2),
            "capability": all(cell["oracle_passed"] for cell in probes),
            "routing": all(cell["oracle_passed"] for cell in routing),
            "retention": all(cell["oracle_passed"] for cell in retention),
            "mtp": all(cell["oracle_passed"] for cell in mtp),
        },
        "guards": GUARDS,
        "cost": {"elapsed_seconds": sum(cell.get("elapsed_seconds", 0)
                                         for cell in cells.values()),
                 "max_rss_bytes": _max_rss()},
        "cell_order": sorted(cells),
        "deterministic_cell_sha256": _sha([
            [cell["cell_id"], cell["cell_sha256"]]
            for cell in sorted(cells.values(), key=lambda item: item["cell_id"])]),
        "limitations": [
            "Fixture weights are random and cannot establish learned quality.",
            "The fixture tokenizer is a byte-BPE reference, not production.",
            "Capability accuracy on authored probes is diagnostic only.",
            "No 1M learned-quality extrapolation is made.",
        ],
    }
    if not report["oracles"]["all_cells"]:
        report["status"] = "failed"
    return report


def run(*, manifest=None, fixture=False, workdir, out=None):
    started = time.perf_counter()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if fixture:
        fixture_root = workdir / "fixture"
        manifest_path = fixture_root / "fixture-manifest.json"
        if not manifest_path.is_file():
            info = cp.build_fixture(fixture_root, seed=97)
            manifest_path = Path(info["manifest"])
        plan = build_plan(manifest_path=manifest_path, fixture_info=True)
    else:
        if not manifest or not Path(manifest).is_file():
            report = {
                "schema": REPORT_SCHEMA, "mode": "trained", "status": "blocked",
                "real_learned_evaluation": "not_run",
                "reason": "manifest_missing", "learned_claim": False,
            }
            if out:
                _write(out, report)
            return report
        manifest_path = Path(manifest)
        plan = build_plan(manifest_path=manifest_path)
    plan_path = workdir / "plan.json"
    _write(plan_path, plan)
    loaded, plan, rights, blocked = admit(
        manifest_path, plan_path, allow_fixture=fixture)
    if blocked is not None:
        report = {
            "schema": REPORT_SCHEMA, "mode": "trained", "status": "blocked",
            "real_learned_evaluation": "not_run", "admission": blocked,
            "learned_claim": False, "plan_sha256": plan["plan_sha256"]}
        if out:
            _write(out, report)
        return report
    cell_path = workdir / "cells.jsonl"
    cells = _load_cells(cell_path, plan, plan["manifest_sha256"])
    if not cells:
        cell_path.write_text("", encoding="utf-8")
    with cell_path.open("a", encoding="utf-8") as handle:
        iterator = _cells(loaded["model"], loaded["tokenizer"], plan)
        while True:
            cell_started = time.perf_counter()
            try:
                cell = next(iterator)
            except StopIteration:
                break
            if cell["cell_id"] in cells:
                continue
            cell["plan_sha256"] = plan["plan_sha256"]
            cell["manifest_sha256"] = plan["manifest_sha256"]
            cell["elapsed_seconds"] = time.perf_counter() - cell_started
            cell["cell_sha256"] = _sha({key: value for key, value in cell.items()
                                        if key != "cell_sha256"})
            handle.write(json.dumps(cell, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n")
            cells[cell["cell_id"]] = cell
    report = _aggregate(cells, plan=plan, loaded=loaded, rights=rights,
                        fixture=fixture)
    report["elapsed_seconds"] = time.perf_counter() - started
    report["resume"] = {
        "schema": RESUME_SCHEMA, "cells_reused": len(cells),
        "cell_log": cell_path.name,
        "doubly_counted": 0,
    }
    if out:
        _write(out, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fixture", "run", "plan"))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.command == "plan":
        if not args.manifest:
            parser.error("--manifest required")
        plan = build_plan(manifest_path=args.manifest)
        _write(args.out or Path(args.workdir) / "plan.json", plan)
        print(json.dumps({"plan_sha256": plan["plan_sha256"]}))
        return
    report = run(manifest=args.manifest, fixture=args.command == "fixture",
                 workdir=args.workdir, out=args.out)
    print(json.dumps({"status": report["status"],
                      "mode": report["mode"],
                      "real_learned_evaluation":
                      report["real_learned_evaluation"],
                      "cells": report.get("cells")}, sort_keys=True))


if __name__ == "__main__":
    main()
