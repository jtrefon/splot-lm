"""Assemble the sanitized T0089 attempt-002 evidence bundle.

Copies or trims the local run products into flat REP evidence files.  It does
not copy checkpoints, corpus pages, per-block rows or token arrays; group sums
are gzip-compressed and per-block rows remain local-only with hashes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common


def load(path):
    return json.loads(Path(path).read_text())


def write_gzip(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")
    with gzip.open(path, "wb", compresslevel=9) as handle:
        handle.write(data)


def trim_corpus(path):
    value = load(path)
    counts = value.get("inventory", {}).get("manifest_counts")
    if isinstance(counts, dict) and "by_group" in counts:
        by_group = counts.pop("by_group")
        counts["by_group_count"] = len(by_group)
        counts["by_group_sha256"] = common.sha256_bytes(
            common.canonical(by_group))
    return value


def trim_stage_a(path):
    value = load(path)
    keep_case = (
        "prompt_id", "language", "context", "tokens_ok", "committed",
        "accepted", "rejected", "proposed", "transaction_joint_cache_max",
        "transaction_joint_logit_max", "transaction_separate_cache_max",
        "transaction_separate_logit_max", "transaction_failures",
        "one_shot_bad_keys", "d0038_gate", "future_ok", "forced_ok",
        "eos_ok", "budget_ok", "routes", "route_ok", "b1_ok",
        "b1_reference_stats", "b1_fast_stats", "b1_step_stats", "failures",
        "passed", "output_sha256",
    )
    correctness = value.get("correctness", {})
    cases = [{key: case[key] for key in keep_case if key in case}
             for case in correctness.get("cases", [])]
    value["correctness"] = {
        key: correctness[key] for key in
        ("failures", "d0038_gate_failures", "route_failures", "b1_failures",
         "transaction_max_cache", "transaction_max_logit") if key in correctness
    }
    value["correctness"]["cases"] = cases
    value.pop("timing", None)
    value["timing_note"] = ("Raw timing runs/pairs remain local-only; the "
                            "published timing_summary is computed from them.")
    return value


def trim_w4(path):
    value = load(path)
    keep = ("label", "kind", "checkpoint_bytes", "checkpoint_sha256",
            "model_digest", "model_parameters", "identity", "payload_bytes",
            "payload_sha256", "qat_inventory")
    result = {key: value[key] for key in keep if key in value}
    for mode in ("master", "deployed"):
        src = value.get(mode, {})
        result[mode] = {
            key: src[key] for key in
            ("totals", "panel_totals", "by_domain", "by_language", "routes",
             "seconds", "peak_allocated_bytes", "peak_reserved_bytes",
             "blocks_per_second", "group_count", "block_rows_sha256",
             "block_rows_bytes", "block_rows_published")
            if key in src
        }
    result["master_restored_exact"] = value.get("master_restored_exact")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--t0082-eval-root", required=True, type=Path)
    parser.add_argument("--audit-root", required=True, type=Path)
    parser.add_argument("--d0038-root", required=True, type=Path)
    parser.add_argument("--analysis-root", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    common.write_json(out / "corpus-qualification.json",
                      trim_corpus(args.audit_root / "corpus-qualification.json"))
    for name in ("checkpoint-identity.json", "preservation.json"):
        (out / name).write_bytes((args.audit_root / name).read_bytes())
    for name in ("panel-correction.json", "analysis.json",
                 "resource-accounting.json"):
        (out / name).write_bytes((args.analysis_root / name).read_bytes())
    labels = sorted(path.stem.replace("eval-", "")
                    for path in args.eval_root.glob("eval-*.json"))
    for label in labels:
        (out / f"eval-{label}.json").write_bytes(
            (args.eval_root / f"eval-{label}.json").read_bytes())
        group_bundle = {}
        for mode in ("master", "deployed"):
            group_bundle[mode] = load(
                args.eval_root / f"groups-{label}-{mode}.json")
            group_bundle[f"panel_{mode}"] = load(
                args.eval_root / f"groups-panel-{label}-{mode}.json")
        write_gzip(out / f"groups-{label}.json.gz", group_bundle)
    for label in ("6M", "12M", "24M"):
        stage_path = args.d0038_root / f"stage-a-{label}.json"
        if stage_path.exists():
            (out / f"stage-a-{label}.json").write_bytes(
                (json.dumps(trim_stage_a(stage_path), indent=2,
                            sort_keys=True, allow_nan=False) + "\n"
                 ).encode("utf-8"))
        w4_path = args.t0082_eval_root / f"eval-{label}.json"
        if w4_path.exists():
            (out / f"w4-t0082-{label}.json").write_bytes(
                (json.dumps(trim_w4(w4_path), indent=2, sort_keys=True,
                            allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({
        "files": sorted(path.name for path in out.iterdir()),
        "total_bytes": sum(path.stat().st_size for path in out.iterdir()),
    }, indent=2))


if __name__ == "__main__":
    main()
