#!/usr/bin/env python3
"""T0097 bounded evidence runner.

It produces the executable checkpoint, curriculum, training, resume,
transition and evaluation records used by the REP attempt.  Training runs are
fresh processes, not one shared in-memory session.  8192 is a conditional
correctness smoke: the label/mask oracle always runs; an actual forward runs
only if the measured host headroom is sufficient for the workload-sized bound.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0093_supervisor as supervisor  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0097_curriculum as cur  # noqa: E402
import t0097_eval as ev  # noqa: E402
import t0097_preregister as prereg  # noqa: E402
import t0097_train as tr  # noqa: E402


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _load(path):
    return json.loads(Path(path).read_text())


def _telemetry():
    value = supervisor.read_telemetry()
    return {
        "available_bytes": int(value["available_bytes"]),
        "available_gib": round(value["available_bytes"] / 1024 ** 3, 3),
        "memorystatus_level": int(value["memorystatus_level"]),
        "swap_used_bytes": int(value["swap_used_bytes"]),
        "swap_used_mib": round(value["swap_used_bytes"] / 1024 ** 2, 1),
    }


def _headroom(min_level=30, min_gib=3.0):
    value = _telemetry()
    ok = (value["memorystatus_level"] >= min_level
          and value["available_gib"] >= min_gib)
    return ok, value


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / part) for part in ("src", "tools"))
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def _run_train(mode, out, *, length=512, checkpoint=None, timeout=1800):
    ok, telemetry = _headroom()
    if not ok:
        return {"status": "blocked", "reason": "host_headroom", "telemetry":
                telemetry}
    command = [sys.executable, str(ROOT / "tools" / "t0097_train.py"),
               "--mode", mode, "--out", str(out), "--length", str(length),
               "--seed", "97"]
    if checkpoint:
        command.extend(["--checkpoint", str(checkpoint)])
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, env=_env(),
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError("train subprocess failed: " + result.stderr[-2000:])
    value = _load(out)
    telemetry_after = _telemetry()
    max_rss = int(value.get("max_rss_bytes", 0))
    reserve = int(2.5 * 1024 ** 3)
    value["subprocess"] = {
        "seconds": time.perf_counter() - started,
        "stdout": result.stdout.strip()[-1000:],
        "returncode": result.returncode,
        "telemetry_before": telemetry,
        "telemetry_after": telemetry_after,
        "max_rss_bytes": max_rss,
        "reserve_bytes": reserve,
        "available_minus_peak_bytes":
        telemetry["available_bytes"] - max_rss,
        "within_reserve": telemetry["available_bytes"] - max_rss >= reserve,
    }
    return value


def _compare(train, first, resume):
    checks = {
        "direct_updates_4": train["updates"] == 4,
        "checkpoint_updates_2": first["updates"] == 2,
        "resume_updates_4": resume["updates"] == 4,
        "model_equal": train["model_digest"] == resume["model_digest"],
        "optimizer_equal": train["optimizer_digest"]
        == resume["optimizer_digest"],
        "rng_equal": train["rng_digest"] == resume["rng_digest"],
        "history_tail_equal": train["history"][2:] == resume["history"][2:],
        "parameter_count_equal": train["parameter_count"]
        == resume["parameter_count"],
        "all_finite": all(row["finite"] for row in train["history"]),
        "resume_cursor_valid": resume["final_cursor"] == train["final_cursor"],
    }
    return {
        "schema": "splot-T0097-resume-comparison-v1",
        "passed": all(checks.values()), "checks": checks,
        "direct": {"model_digest": train["model_digest"],
                   "optimizer_digest": train["optimizer_digest"],
                   "rng_digest": train["rng_digest"],
                   "final_cursor": train["final_cursor"]},
        "resumed": {"model_digest": resume["model_digest"],
                    "optimizer_digest": resume["optimizer_digest"],
                    "rng_digest": resume["rng_digest"],
                    "final_cursor": resume["final_cursor"]},
        "history": train["history"],
        "cost": {
            "direct_seconds": train.get("subprocess", {}).get("seconds"),
            "checkpoint_seconds": first.get("subprocess", {}).get("seconds"),
            "resume_seconds": resume.get("subprocess", {}).get("seconds"),
            "max_rss_bytes": max(train.get("max_rss_bytes", 0),
                                resume.get("max_rss_bytes", 0)),
            "resource": {
                key: train.get("subprocess", {}).get(key) for key in (
                    "telemetry_before", "telemetry_after", "max_rss_bytes",
                    "reserve_bytes", "available_minus_peak_bytes",
                    "within_reserve")},
        },
    }


def _contract_record():
    paths = [
        "tools/t0092_common.py", "tools/t0092_preflight.py",
        "tools/t0087_schedule5.py", "tools/t0086_production_adapter.py",
        "src/splot/mtp.py", "src/splot/gdn.py", "src/splot/dense.py",
        "src/splot/sparse.py", "src/splot/hybrid.py",
        "src/splot/m0_training.py",
    ]
    hashes = {path: cp.sha_file(ROOT / path) for path in paths}
    return {
        "schema": "splot-T0097-source-contract-v1",
        "source_files": hashes,
        "checkpoint_formats": {
            "splot-t0092-checkpoint-v1": {
                "status": "supported",
                "fields": ["schema", "arm", "config_sha256",
                           "schedule_identity", "update_index", "cursor",
                           "history", "model", "optimizer", "rng",
                           "model_digest", "optimizer_digest",
                           "real_corpus_update", "test_blocks_read"],
                "writer": "tools/t0092_common.py:checkpoint_payload",
            },
            "splot-native-checkpoint-v2": {
                "status": "supported",
                "fields": ["schema", "version", "kind", "model",
                           "base_optimizer", "torch_rng", "python_rng",
                           "device_rng", "step", "accumulation", "config",
                           "data_cursor", "schedule_identity", "policy",
                           "optimizer_identity", "topology",
                           "policy_sha256", "optimizer_identity_sha256",
                           "topology_sha256", "pass_routers"],
                "writer": "src/splot/m0_training.py:save_native_checkpoint",
            },
            "splot-native-checkpoint-v1": {
                "status": "legacy_explicit_migration_only",
                "reason": "missing strict policy/optimizer/topology/device-RNG fields",
            },
            "splot-m0-checkpoint-v5": {
                "status": "rejected_for_native_continuation",
                "reason": "conditional-memory/topology difference; not a native SPLOT GDN/GQA model",
            },
        },
        "schedule_contract": {
            "t0092_sequence_length": 512,
            "t0092_batch_blocks": 8,
            "t0092_accum_steps": 4,
            "t0092_update_count": 6252,
            "t0097_buckets": list(cur.BUCKETS),
            "t0097_smoke_bucket": cur.SMOKE_BUCKET,
            "labels": "pre-shifted NTP label 1 and native offset-2 label 2",
            "positions": "absolute within source document; two-token lookahead",
            "boundary_policy": "document-contiguous exact labels; no truncation",
        },
        "model_contract": {
            "topology": "2 prelude + 4 core + 2 coda",
            "core": "3 GDN + 1 gated GQA",
            "ffn": "sparse top-2+shared MoE",
            "logical_passes": "native A2, offset-2 readouts at depths 1 and 2",
            "document_reset": "document_ids drive GDN/GQA run reset and position reset",
        },
        "optimizer_contract": {
            "family": "Muon/AdamW semantic partition",
            "precision": "FP32 fixture",
            "rng": "python, torch, CUDA and MPS snapshot/restore",
            "clip": 1.0,
        },
        "linux_independence": {
            "t0095_source_accessed": False,
            "t0095_checkpoint_requested": False,
            "linux_artifact_transfer": False,
            "local_checkpoint_found": False,
            "note": "No Linux path, status or artifact is a dependency of this attempt.",
        },
        "passed": len(hashes) == len(paths),
    }


def _checkpoint_record(root):
    info = cp.build_fixture(root / "fixture")
    config = _load(info["config"])
    manifest = _load(info["manifest"])
    details = {}
    for name in ("checkpoint_t0092", "checkpoint_native_v2"):
        path = Path(info[name])
        detail = cp.preflight(
            path, mode="resume", source_config=config,
            destination_config=config,
            schedule_identity=manifest["expected"]["schedule_identity"],
            allow_fixture=True)
        details[Path(path).name] = {
            "status": detail["status"], "format": detail["format"],
            "reasons": detail["reasons"], "checks": detail["checks"],
            "model_digest_declared": detail["model_digest_declared"],
            "model_digest_computed": detail["model_digest_computed"],
            "optimizer_digest_declared": detail["optimizer_digest_declared"],
            "parameter_count": detail["parameter_count"],
        }
    admission = cp.manifest_admission(info["manifest"], mode="resume",
                                      allow_fixture=True)
    return {
        "schema": "splot-T0097-checkpoint-fixture-v1",
        "fixture": {
            "config": Path(info["config"]).name,
            "tokenizer": Path(info["tokenizer"]).name,
            "manifest": Path(info["manifest"]).name,
            "checkpoint_t0092": Path(info["checkpoint_t0092"]).name,
            "checkpoint_native_v2": Path(info["checkpoint_native_v2"]).name,
            "parameter_count": info["parameter_count"],
            "model_digest": info["model_digest"],
            "optimizer_digest": info["optimizer_digest"],
            "tokenizer_sha256": info["tokenizer_sha256"],
            "manifest_sha256": cp.sha_file(info["manifest"]),
        },
        "checkpoints": details,
        "manifest_admission": {key: admission.get(key) for key in
                               ("status", "reasons", "checks",
                                "format", "model_digest_computed",
                                "parameter_count")},
        "passed": admission["status"] == "fixture_admitted"
        and all(row["status"] == "admitted"
                for row in details.values()),
    }


def _curriculum_record():
    docs = cur.build_fixture_documents()
    stages = tuple(cur.Stage(length, max(64, length * 2), 97 + index)
                   for index, length in enumerate(cur.BUCKETS))
    plan = cur.CurriculumPlan(docs, stages)
    accounting = cur.label_accounting(plan)
    comparisons = []
    for stage_index in range(len(stages)):
        for window in plan.windows(stage_index):
            document = next(doc for doc in docs
                            if doc.doc_id == window.source_doc_id)
            comparison = cur.compare_window(window, document,
                                            stages[stage_index])
            comparisons.append({"stage": stage_index,
                                "window": window.window_index,
                                **comparison})
    batch = next(plan.iter_batches(batch_size=2, start_cursor=plan.cursor(0, 2)))
    resumed = next(plan.iter_batches(batch_size=2,
                                     start_cursor=batch["cursor"]))
    checks = {
        "all_oracles": all(row["passed"] for row in comparisons),
        "exact_labels": accounting["exact_for_touched_documents"],
        "no_duplicate_ntp": not accounting["duplicate_ntp_targets"],
        "no_duplicate_a2": not accounting["duplicate_a2_targets"],
        "positions_absolute": accounting["positions_absolute"],
        "batch_shape": list(batch["tensors"]["inputs"][0].shape)
        == [2, batch["tensors"]["length"]],
        "cursor_resume": resumed["cursor"]["window_index"]
        == batch["cursor"]["window_index"] + 2,
        "distance_measured": accounting["windows"] > 0,
    }
    # Explicit long-document boundary diagnostic: a 700-token document at T512
    # is split into two target windows; the concatenated window labels equal
    # the contiguous full-document labels.
    long_doc = next(doc for doc in docs if doc.doc_id == "fixture-long-700")
    long_stage = cur.Stage(512, 700, 7)
    long_plan = cur.CurriculumPlan((long_doc,), (long_stage,))
    long_windows = long_plan.windows(0)
    long_counts = cur._document_label_counts(long_doc)
    long_observed = {
        "ntp": sum(window.ntp_labels for window in long_windows),
        "a2": sum(window.a2_labels for window in long_windows),
        "content": sum(window.content_tokens for window in long_windows),
    }
    long_checks = {
        "two_windows": len(long_windows) == 2,
        "labels_exact": long_observed == long_counts,
        "absolute_positions": all(
            list(window.position_ids) == list(range(window.input_length))
            for window in long_windows),
        "input_over_bucket_reported": [window.input_length for window in
                                       long_windows] != [512, 512],
    }
    checks["long_document_boundary"] = all(long_checks.values())
    return {
        "schema": "splot-T0097-curriculum-fixture-v1",
        "plan_sha256": plan.identity_sha256(),
        "plan": plan.identity(),
        "stage_counts": [plan.stage_counts(index)
                         for index in range(len(stages))],
        "label_accounting": accounting,
        "oracle": {"windows": len(comparisons),
                   "passed": sum(row["passed"] for row in comparisons),
                   "failures": [row for row in comparisons
                                if not row["passed"]][:3]},
        "batch_adapter": {
            "start_cursor": batch["cursor"],
            "next_cursor": resumed["cursor"],
            "shape": list(batch["tensors"]["inputs"][0].shape),
            "labels_shape": [list(tensor.shape) for tensor in
                             batch["tensors"]["labels"].values()],
        },
        "long_document": {
            "doc_id": long_doc.doc_id,
            "document_tokens": len(long_doc.tokens),
            "windows": [{"offset": window.source_offset,
                         "target_tokens": window.target_tokens,
                         "input_length": window.input_length}
                        for window in long_windows],
            "expected": long_counts, "observed": long_observed,
            "checks": long_checks,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def _run_oracle(out, length, timeout=600):
    ok, telemetry = _headroom()
    if not ok:
        return {"status": "blocked", "reason": "host_headroom",
                "telemetry": telemetry, "length": length}
    command = [sys.executable, str(ROOT / "tools" / "t0097_oracle.py"),
               "--out", str(out), "--length", str(length), "--seed", "97"]
    result = subprocess.run(command, cwd=ROOT, env=_env(),
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError("oracle subprocess failed: "
                           + result.stderr[-2000:])
    value = _load(out)
    value["stdout"] = result.stdout.strip()[-1000:]
    return value


def _oracle_matrix(work):
    values = {}
    for length in cur.BUCKETS:
        values[str(length)] = _run_oracle(
            work / f"oracle-{length}.json", length)
    return {"schema": "splot-T0097-oracle-matrix-v1",
            "values": values,
            "passed": all(row.get("passed") for row in values.values())}


def _train_matrix(work):
    matrix = {}
    for length in cur.BUCKETS:
        base = work / f"train-{length}"
        base.mkdir(parents=True, exist_ok=True)
        direct = _run_train("direct", base / "direct.json", length=length)
        first = _run_train("checkpoint", base / "checkpoint.json",
                           length=length, checkpoint=base / "checkpoint.pt")
        resume = _run_train("resume", base / "resume.json", length=length,
                            checkpoint=base / "checkpoint.pt")
        matrix[str(length)] = _compare(direct, first, resume)
    return matrix


def _transition_matrix(work):
    base = work / "transition"
    base.mkdir(parents=True, exist_ok=True)
    direct = _run_train("transition-direct", base / "direct.json")
    first = _run_train("transition-first", base / "first.json",
                       checkpoint=base / "checkpoint.pt")
    resume = _run_train("transition-resume", base / "resume.json",
                        checkpoint=base / "checkpoint.pt")
    checks = {
        "direct_updates_4": direct["updates"] == 4,
        "first_updates_2": first["updates"] == 2,
        "resume_updates_4": resume["updates"] == 4,
        "stage_order": [row["length"] for row in direct["history"]]
        == [512, 512, 1024, 1024],
        "model_equal": direct["model_digest"] == resume["model_digest"],
        "optimizer_equal": direct["optimizer_digest"]
        == resume["optimizer_digest"],
        "rng_equal": direct["rng_digest"] == resume["rng_digest"],
        "history_tail_equal": direct["history"][2:] == resume["history"][2:],
        "all_finite": all(row["finite"] for row in direct["history"]),
        "within_reserve": direct.get("subprocess", {}).get(
            "within_reserve") is True,
    }
    return {"schema": "splot-T0097-transition-v1",
            "passed": all(checks.values()), "checks": checks,
            "direct": {"history": direct["history"],
                       "model_digest": direct["model_digest"],
                       "optimizer_digest": direct["optimizer_digest"],
                       "rng_digest": direct["rng_digest"]},
            "resumed": {"history": resume["history"],
                        "model_digest": resume["model_digest"],
                        "optimizer_digest": resume["optimizer_digest"],
                        "rng_digest": resume["rng_digest"]},
            "cost": {"direct_seconds": direct.get("subprocess", {}).get("seconds"),
                     "checkpoint_seconds": first.get("subprocess", {}).get("seconds"),
                     "resume_seconds": resume.get("subprocess", {}).get("seconds"),
                     "resource": {key: direct.get("subprocess", {}).get(key)
                                  for key in ("telemetry_before",
                                              "telemetry_after",
                                              "max_rss_bytes", "reserve_bytes",
                                              "available_minus_peak_bytes",
                                              "within_reserve")}}}


def _smoke_8192(work):
    tokens = tuple(3 + (index * 19) % 200 for index in range(8192))
    bytes_ = tuple(1 for _ in tokens)
    document = cur.Document("smoke-8192", tokens, bytes_)
    stage = cur.Stage(8192, 8192, 11)
    plan = cur.CurriculumPlan((document,), (stage,))
    windows = plan.windows(0)
    comparisons = [cur.compare_window(window, document, stage)
                   for window in windows]
    label_only = {"windows": len(windows), "oracle": comparisons,
                  "passed": all(row["passed"] for row in comparisons),
                  "input_lengths": [window.input_length for window in windows]}
    ok, telemetry = _headroom(min_level=55, min_gib=8.0)
    if not ok:
        return {"schema": "splot-T0097-smoke-8192-v1", "label_only": label_only,
                "forward": {"status": "blocked", "reason": "host_headroom",
                            "telemetry": telemetry},
                "passed": label_only["passed"]}
    # One no-grad forward is a correctness smoke, not a training update.
    info = cp.build_fixture(Path(work) / "smoke-fixture")
    model, _family = cp.t96.build_model(_load(info["config"]), "cpu")
    model.eval()
    batch = plan.tensors([windows[0]], pad_to=8192)
    with torch.no_grad():
        output = model(*batch["inputs"], loops=2)
    finite = bool(torch.isfinite(output.logits[2]).all())
    return {"schema": "splot-T0097-smoke-8192-v1",
            "label_only": label_only,
            "forward": {"status": "completed", "finite": finite,
                        "shape": list(output.logits[2].shape),
                        "telemetry": telemetry},
            "passed": label_only["passed"] and finite}


def run(out, work):
    out = Path(out)
    work = Path(work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    checkpoint = _checkpoint_record(work)
    _write(out / "checkpoint-contract.json", checkpoint)
    contract = _contract_record()
    _write(out / "source-contract.json", contract)
    curriculum = _curriculum_record()
    _write(out / "curriculum.json", curriculum)
    transition = _transition_matrix(work)
    _write(out / "transition.json", transition)
    matrix = _train_matrix(work)
    _write(out / "resume-matrix.json", matrix)
    smoke = _smoke_8192(work)
    _write(out / "smoke-8192.json", smoke)
    oracle = _oracle_matrix(work)
    _write(out / "oracle.json", oracle)
    fixture_eval = ev.run(fixture=True, fixture_root=work / "eval-fixture",
                          out=None, lengths=(512, 1024))
    _write(out / "evaluation-fixture.json", ev.compact(fixture_eval))
    blocked_eval = ev.run(manifest=None, out=out / "evaluation-trained.json")
    preregistration = prereg.build()
    _write(out / "preregistration.json", preregistration)
    summary = {
        "schema": "splot-T0097-study-index-v1",
        "elapsed_seconds": time.perf_counter() - started,
        "checks": {
            "checkpoint_contract": checkpoint["passed"],
            "source_contract": contract["passed"],
            "curriculum": curriculum["passed"],
            "resume_matrix": all(row["passed"] for row in matrix.values()),
            "curriculum_transition": transition["passed"],
            "smoke_8192": smoke["passed"],
            "objective_oracle": oracle["passed"],
            "evaluation_fixture": fixture_eval["oracle"]["passed"],
            "trained_evaluation_blocked":
            blocked_eval["status"] == "blocked",
            "preregistration": preregistration[
                "preregistration_sha256"] is not None,
        },
        "preregistration_sha256":
        preregistration["preregistration_sha256"],
        "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ru_maxrss_units": "bytes on Darwin",
        "telemetry": _telemetry(),
    }
    summary["passed"] = all(summary["checks"].values())
    _write(out / "study-index.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", required=True)
    args = parser.parse_args(argv)
    result = run(args.out, args.work)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
