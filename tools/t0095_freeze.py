"""Freeze the T0095 corpus, plan, config and launch identities.

Writes sanitized study/launch/data-rights JSON for Git.  Local stream roots and
plan arrays stay outside the repository; their hashes and counts are recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import t0095_common as common


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return "<local-only>"
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--acquisition-study", required=True, type=Path)
    parser.add_argument("--acquisition-summary", required=True, type=Path)
    parser.add_argument("--stream", action="append", required=True,
                        help="id=root:manifest_sha256:suffix_final")
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--instruction-commit", required=True)
    parser.add_argument("--frozen-utc", required=True)
    args = parser.parse_args()
    plan = load(args.plan_dir / "plan.json")
    summary = load(args.plan_dir / "plan-summary.json")
    config = common.load_config(args.config)
    acquisition = load(args.acquisition_study)
    acquisition_summary = load(args.acquisition_summary)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    streams = []
    for value in args.stream:
        source_id, rest = value.split("=", 1)
        root, manifest_sha, suffix = rest.rsplit(":", 2)
        manifest = load(Path(root) / "manifest.json")
        registry = load(Path(root) / "registry.json")
        counts = manifest["counts"]["by_split"]
        streams.append({
            "id": source_id,
            "root": "<local-only>",
            "manifest_sha256": manifest_sha,
            "suffix_final": suffix.lower() == "true",
            "train_blocks": counts["train"]["blocks"],
            "train_content_tokens": counts["train"]["content_tokens"],
            "train_ntp_labels": counts["train"]["ntp_labels"],
            "validation_blocks": counts["validation"]["blocks"],
            "validation_content_tokens": counts["validation"]["content_tokens"],
            "validation_ntp_labels": counts["validation"]["ntp_labels"],
            "sources": len(registry["sources"]),
            "by_language": manifest["counts"]["by_language"],
            "by_domain": manifest["counts"]["by_domain"],
            "by_source": manifest["counts"]["by_source"],
            "registry_sha256": manifest["registry_sha256"],
            "admission": manifest["admission"],
        })
    rights = {}
    for source_id, source in sorted(acquisition["sources"].items()):
        measured = acquisition_summary.get(source_id, {})
        rights[source_id] = {
            "license_id": source["license_id"],
            "license_version": source["license_version"],
            "license_url": source["license_url"],
            "license_evidence_sha256": source["license_evidence_sha256"],
            "license_basis": source["license_basis"],
            "attribution": source["attribution"],
            "source_url": source["source_url"],
            "revision": source["revision"],
            "budget_text_bytes": source["budget_text_bytes"],
            "measured_text_bytes": measured.get("text_bytes"),
            "measured_documents": measured.get("documents"),
            "policy": "lawful private research use; release-incompatible "
                      "sources are segregated in this local stream and no raw "
                      "text or weights are published",
        }
    study = {
        "schema": "splot-t0095-study-v1",
        "task": "T0095",
        "attempt": "001",
        "class": "DATA+IMP+EXP+VAL",
        "instruction_commit": args.instruction_commit,
        "frozen_utc": args.frozen_utc,
        "seed": common.SEED,
        "target_content_tokens": common.TARGET_CONTENT_TOKENS,
        "milestones": [0, *common.MILESTONES],
        "streams": streams,
        "tokenizer_sha256": sha_file(args.tokenizer),
        "tokenizer_artifact": "<local-only>",
        "token_table_sha256": plan["token_table_sha256"],
        "config_file": "experiments/configs/T0095/config-I0.json",
        "config_sha256": common.config_sha(config),
        "plan_sha256": plan["plan_sha256"],
        "plan_summary_sha256": sha_file(args.plan_dir / "plan-summary.json"),
        "acquisition_study_sha256": sha_file(args.acquisition_study),
        "acquisition_summary_sha256": sha_file(args.acquisition_summary),
        "block_index_sha256": sha_file(args.plan_dir / "block-index.json"),
        "preflight_sha256": (sha_file(args.preflight) if args.preflight else None),
        "batch": {"blocks": common.BATCH_BLOCKS,
                  "accum_steps": common.ACCUM_STEPS,
                  "sequence_length": common.SEQUENCE_LENGTH,
                  "gradient_clip": common.CLIP,
                  "precision": "fp32",
                  "optimizer": "native Muon + AdamW, lr 0.003"},
        "lr_schedule": config["training"]["lr_schedule"],
        "launch": {
            "device": "cuda",
            "allocator_fraction": 0.5,
            "supervisor_interval_seconds": 60,
            "supervisor_caps": {
                "max_rss_kb": 12 * 1024 * 1024,
                "min_free_kb": 4 * 1024 * 1024,
                "max_gpu_used_mib": 22_000,
                "min_disk_kb": 20 * 1024 * 1024,
            },
            "checkpoint_interval_updates": 500,
            "resume": "strict latest atomic checkpoint",
            "no_early_quality_stop": True,
        },
        "evaluation": {
            "content_bpb": "content NLL nats / (UTF-8 content bytes * ln2)",
            "pooled_streams": len(streams),
            "oracle": "direct FP64 logsumexp minus gathered target logit",
            "capability": "T0084 authored dev and held panels, CPU",
            "routing": "per physical pass/pool and domain/language, all-resident",
            "test_seal": "not exposed; no sealed evaluation",
            "no_early_quality_stop": True,
        },
        "data_rights": {
            "policy": "lawful research use; private local stream; "
                      "release-incompatible corpora segregated",
            "sources": rights,
        },
    }
    (out / "study.json").write_text(
        json.dumps(sanitize(study), indent=2, sort_keys=True,
                   ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    rights_doc = {"schema": "splot-t0095-source-rights-v1",
                  "frozen_utc": args.frozen_utc,
                  "sources": rights}
    (out / "source-rights.json").write_text(
        json.dumps(rights_doc, indent=2, sort_keys=True,
                   ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({"streams": streams,
                      "config_sha256": common.config_sha(config),
                      "plan_sha256": plan["plan_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
