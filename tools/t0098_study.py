#!/usr/bin/env python3
"""T0098 integrated evidence assembly for the four workstreams.

Runs or reads the corpus, evaluation, MTP and intervention stages, then writes
faithful compact evidence files.  Raw corpus text, checkpoint tensors and
unbounded cell payloads never enter the evidence directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0098_corpus as corpus  # noqa: E402
import t0098_eval as eval_runner  # noqa: E402
import t0098_interventions as interventions  # noqa: E402
import t0098_mtp as mtp  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0097_eval as t97e  # noqa: E402
from t0093_supervisor import read_telemetry  # noqa: E402

STUDY_SCHEMA = "splot-T0098-study-v1"


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _max_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _host():
    telemetry = read_telemetry()
    usage = shutil.disk_usage(ROOT)
    return {
        "available_bytes": telemetry["available_bytes"],
        "memorystatus_level": telemetry["memorystatus_level"],
        "swap_used_bytes": telemetry["swap_used_bytes"],
        "disk_free_bytes": usage.free,
        "disk_total_bytes": usage.total,
    }


def _compact_eval(report):
    keys = ("schema", "mode", "status", "learned_claim",
            "real_learned_evaluation", "plan_sha256", "checkpoint",
            "tokenizer", "rights", "cells", "bpb_ntp", "bpb_native_a2",
            "capability", "retention", "mtp", "oracles", "guards", "cost",
            "deterministic_cell_sha256", "elapsed_seconds", "resume",
            "limitations")
    compact = {key: report[key] for key in keys if key in report}
    routing = report.get("routing") or {}
    compact["routing"] = {
        "length": routing.get("length"),
        "passes": routing.get("passes"),
        "expert_loads_by_pass": routing.get("expert_loads_by_pass"),
        "balance_loss": routing.get("balance_loss"),
        "total_assignments": routing.get("total_assignments"),
        "route_layers": len(routing.get("routes") or {}),
    }
    return compact


def _compact_mtp(report):
    return {
        key: report[key] for key in (
            "schema", "fixture", "prompt_tokens", "max_new_tokens", "seed",
            "baseline", "improved", "device_decoders", "bottleneck",
            "role_totals", "greedy_oracle", "document_boundary",
            "exact", "max_rss_bytes", "limitations") if key in report
    } | {"exactness": {
        "schema": report["exactness"]["schema"],
        "passed": report["exactness"]["passed"],
        "cases": [{
            "case": case["case"],
            "tokens_equal": case["tokens_equal"],
            "cache_checks": case["cache_checks"],
            "baseline": {key: case["baseline"].get(key) for key in (
                "proposed", "accepted", "rejected", "target_calls",
                "shallow_calls", "shallow_forwarded_tokens")},
            "improved": {key: case["improved"].get(key) for key in (
                "proposed", "accepted", "rejected", "target_calls",
                "shallow_calls", "shallow_forwarded_tokens", "reused_tokens")},
        } for case in report["exactness"]["cases"]]}}


def _compact_interventions(report):
    candidates = []
    for record in report["candidates"]:
        candidates.append({
            key: record[key] for key in (
                "name", "status", "base_model_digest", "base_state_digest",
                "unchanged_tensors_identical", "common_parameter_names",
                "new_parameters", "missing_parameters", "new_parameter_count",
                "physical_parameters", "resume_mode", "optimizer_policy",
                "new_parameter_digest", "causal", "checkpoint_roundtrip",
                "elapsed_seconds") if key in record
        } | {
            "forward_finite": bool(
                (record.get("forward_backward") or {}).get("finite")
                or (record.get("forward_backward_loops2") or {}).get("finite")),
            "nonzero_gradient_parameters": (
                (record.get("forward_backward")
                 or record.get("forward_backward_loops2") or {}).get(
                     "nonzero_gradients")),
            "candidate_specific": {
                key: record[key] for key in (
                    "new_parameter_gradients_finite_nonzero",
                    "clones_equal_to_first_pass",
                    "pass2_route_changed_assignments",
                    "state_dict_keys_unchanged",
                    "max_abs_quantization_error", "schedule_active",
                    "masters_restored_after_remove", "loops2_logits_equal",
                    "loops2_max_abs_delta", "active_passes") if key in record},
        })
    return {
        "schema": report["schema"], "base": report["base"],
        "candidates": candidates,
        "preregistration_sha256": report["preregistration_sha256"],
        "preregistrations": [{
            key: template[key] for key in (
                "candidate", "hypothesis", "arms", "primary_metric", "gates",
                "controls", "seeds", "preregistration_sha256")}
            for template in report["preregistrations"]],
        "all_passed": report["all_passed"],
        "rejections": report.get("rejections", []),
        "all_rejections_passed": report.get("all_rejections_passed"),
        "no_learned_claim": True,
        "max_rss_bytes": report.get("max_rss_bytes"),
        "limitations": report["limitations"],
    }


def _compact_corpus(root):
    manifest = json.loads((root / "manifest.json").read_text())
    acquisition = json.loads((root / "acquisition.json").read_text())
    pack = json.loads((root / "pack.json").read_text())
    verify = json.loads((root / "verify.json").read_text())
    registry = json.loads((root / "registry.json").read_text())
    return {
        "status": "completed",
        "manifest_sha256": _sha_file(root / "manifest.json"),
        "pack_sha256": _sha_file(root / "pack.json"),
        "verify_sha256": _sha_file(root / "verify.json"),
        "manifest": manifest,
        "acquisition": {
            "target_content_tokens": acquisition["target_content_tokens"],
            "disk": acquisition["disk"],
            "sources": acquisition["sources"],
            "final": acquisition["final"],
        },
        "pack": {
            "adapter": pack["adapter"], "tokenizer": pack["tokenizer"],
            "provisional": pack["provisional"], "lengths": pack["lengths"],
            "sample_documents": pack["sample_documents"],
            "sample_windows": pack["sample_windows"][:24],
            "eligible": pack["eligible"],
            "all_oracles_passed": pack["all_oracles_passed"],
            "note": pack["note"],
        },
        "verify": verify,
        "registry": {
            "schema": registry["schema"], "tokenizer": registry["tokenizer"],
            "normalization": registry["normalization"],
            "sources": [{key: source[key] for key in (
                "id", "kind", "license_id", "rights_scope", "rights_basis",
                "terms", "languages")} for source in registry["sources"]],
        },
        "local_artifacts": {
            "documents": manifest["documents"],
            "bytes_utf8": manifest["bytes_utf8"],
            "content_tokens": manifest["content_tokens"],
            "raw_and_normalized_bytes": sum(
                path.stat().st_size for path in (root / "raw").rglob("*")
                if path.is_file()) if (root / "raw").is_dir() else 0,
            "content_published": False,
        },
    }


def build_study(*, corpus_root, workdir, out, tested_commit=None,
                eval_report=None, mtp_report=None, intervention_report=None):
    started = time.perf_counter()
    host_start = _host()
    workdir = Path(workdir)
    corpus_report = _compact_corpus(Path(corpus_root))
    if eval_report is None:
        eval_report = eval_runner.run(
            fixture=True, workdir=workdir / "eval",
            out=workdir / "eval" / "report.json")
    if mtp_report is None:
        fixture = workdir / "mtp" / "fixture"
        info = cp.build_fixture(fixture, seed=97)
        loaded, blocked = t97e._load_model(info["manifest"], allow_fixture=True)
        if blocked:
            raise RuntimeError(str(blocked))
        mtp_report = mtp.profile(loaded["model"], loaded["tokenizer"],
                                 max_new_tokens=24, trials=3, seed=101)
        mtp_report["tested_sha256"] = cp.sha_file(info["checkpoint_t0092"])
    if intervention_report is None:
        intervention_report = interventions.run(workdir / "interventions")
    compact_eval = _compact_eval(eval_report)
    compact_mtp = _compact_mtp(mtp_report)
    compact_interventions = _compact_interventions(intervention_report)
    coverage = corpus_report["manifest"]["coverage"]
    stage_a = (corpus_report["manifest"]["content_tokens"] >= 100_000_000
               and coverage["positions_beyond_512"] >= 10_000_000
               and corpus_report["verify"]["passed"]
               and corpus_report["pack"]["all_oracles_passed"])
    stage_b = compact_eval["oracles"]["all_cells"]
    stage_c = compact_mtp["exact"]
    stage_d = compact_interventions["all_passed"]
    host_end = _host()
    study = {
        "schema": STUDY_SCHEMA,
        "task": "T0098",
        "attempt": 1,
        "tested_commit": tested_commit,
        "stages": {
            "A_corpus": {"status": "passed" if stage_a else "blocked",
                         "content_tokens": corpus_report["manifest"][
                             "content_tokens"],
                         "positions_beyond_512": coverage[
                             "positions_beyond_512"]},
            "B_evaluation": {"status": "passed" if stage_b else "failed",
                             "mode": compact_eval["mode"],
                             "real_learned_evaluation": compact_eval[
                                 "real_learned_evaluation"],
                             "cells": compact_eval["cells"]},
            "C_mtp": {"status": "passed" if stage_c else "failed",
                      "exact": compact_mtp["exact"],
                      "bottleneck": compact_mtp["bottleneck"],
                      "speedup": compact_mtp["improved"]["speedup"]},
            "D_interventions": {"status": "passed" if stage_d else "failed",
                                "candidates": {
                                    record["name"]: record["status"]
                                    for record in compact_interventions[
                                        "candidates"]}},
        },
        "real_learned_evaluation": "not_run",
        "learned_claim": False,
        "random_weight_scope": "engineering correctness only",
        "host": {"start": host_start, "end": host_end,
                 "max_rss_bytes": _max_rss_bytes(),
                 "elapsed_seconds": time.perf_counter() - started},
    }
    study["status"] = "passed" if all(
        stage["status"] == "passed" for stage in study["stages"].values()) \
        else "blocked"
    out = Path(out)
    _write(out / "corpus.json", corpus_report)
    _write(out / "evaluation.json", compact_eval)
    _write(out / "mtp.json", compact_mtp)
    _write(out / "interventions.json", compact_interventions)
    _write(out / "study.json", study)
    metrics = [
        {"run": "corpus", "metric": "content_tokens",
         "value": corpus_report["manifest"]["content_tokens"], "unit": "tokens"},
        {"run": "corpus", "metric": "positions_beyond_512",
         "value": coverage["positions_beyond_512"], "unit": "positions"},
        {"run": "corpus", "metric": "documents",
         "value": corpus_report["manifest"]["documents"], "unit": "documents"},
        {"run": "evaluation", "metric": "cells",
         "value": sum(compact_eval["cells"].values()), "unit": "cells"},
        {"run": "evaluation", "metric": "bpb_ntp",
         "value": compact_eval["bpb_ntp"]["overall"]["bpb"], "unit": "bits/byte"},
        {"run": "evaluation", "metric": "bpb_native_a2",
         "value": compact_eval["bpb_native_a2"]["overall"]["bpb"],
         "unit": "bits/byte"},
        {"run": "mtp", "metric": "exact", "value": int(compact_mtp["exact"]),
         "unit": "bool"},
        {"run": "mtp", "metric": "shallow_call_speedup",
         "value": compact_mtp["improved"]["speedup"], "unit": "ratio"},
        {"run": "interventions", "metric": "candidates_passed",
         "value": sum(record["status"] == "passed" for record in
                      compact_interventions["candidates"]), "unit": "count"},
    ]
    (out / "metrics.jsonl").write_text("".join(
        json.dumps(row, sort_keys=True) + "\n" for row in metrics))
    return study


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tested-commit", default=None)
    args = parser.parse_args(argv)
    study = build_study(corpus_root=args.corpus_root, workdir=args.workdir,
                        out=args.out, tested_commit=args.tested_commit)
    print(json.dumps({"status": study["status"],
                      "stages": {key: value["status"] for key, value in
                                 study["stages"].items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
