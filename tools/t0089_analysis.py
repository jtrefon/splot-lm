"""T0089 attempt-002 analysis: corrected units, group bootstrap and resources.

Recomputes the attempt-001 64-block panel from stored sums in both nats/byte
and bits/byte, marks the original unit error, and analyses the new full
3,663-block master/W4 evaluation with fixed paired group-component bootstrap.
Resource accounting is reconstructed from raw supervisor traces and kept
separate from evaluation peaks.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common

LN2 = math.log(2.0)
FIELDS = ("content", "eos", "offset2_depth1", "offset2_depth1_eos",
          "offset2_depth2", "offset2_depth2_eos")


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    common.write_json(path, value)


def raw_groups(doc):
    rows = doc if isinstance(doc, list) else [doc[name] for name in sorted(doc)]
    result = []
    for row in rows:
        result.append({
            field: {
                "nll_sum": row[field].get("nll_sum_nats",
                                          row[field].get("nll_sum")),
                "bytes": row[field]["bytes"],
                "count": row[field]["count"],
                "correct": row[field].get("correct", 0),
            } for field in FIELDS if field in row
        })
    return result


def bootstrap(left_doc, right_doc, field="content", seed=42, draws=10000):
    left = raw_groups(left_doc)
    right = raw_groups(right_doc)
    value = common.bootstrap_paired(left, right, seed=seed, draws=draws,
                                    field=field)
    return {
        "field": field,
        "draws": value["draws"],
        "seed": value["seed"],
        "mean_nats_per_byte": value["mean"],
        "p2_5_nats_per_byte": value["p2_5"],
        "p97_5_nats_per_byte": value["p97_5"],
        "mean_bits_per_byte": value["mean"] / LN2,
        "p2_5_bits_per_byte": value["p2_5"] / LN2,
        "p97_5_bits_per_byte": value["p97_5"] / LN2,
        "fraction_positive": value["fraction_positive"],
    }


def pooled(doc, field="content"):
    nll = sum(row[field]["nll_sum_nats"] for row in doc.values())
    byte_count = sum(row[field]["bytes"] for row in doc.values())
    count = sum(row[field]["count"] for row in doc.values())
    return {
        "nll_sum_nats": nll,
        "bytes": byte_count,
        "count": count,
        "nats_per_byte": common.nats_per_byte(nll, byte_count),
        "bits_per_byte": common.bits_per_byte(nll, byte_count),
    }


def old_panel(attempt1):
    eval_blocks = load(attempt1 / "eval-blocks.json")
    block_to_group = {row["block_id"]: row["group_id"]
                      for row in eval_blocks["blocks"]}
    result = {"schema": "splot-t0089-panel-correction-v1",
              "panel_blocks": len(block_to_group),
              "old_analysis_sha256": common.sha256_file(attempt1 / "analysis.json"),
              "arms": {}, "paired": {}}
    old_analysis = load(attempt1 / "analysis.json")
    grouped = {}
    for arm in ("P", "F", "L"):
        result["arms"][arm] = {}
        grouped[arm] = {}
        for milestone in ("12000000", "24000000"):
            doc = load(attempt1 / f"eval-{arm}-{milestone}.json")
            master = doc["master"]["per_block"]
            deployed = doc["deployed"]["per_block"]
            master_groups = common.group_sums(master, block_to_group)
            deployed_groups = common.group_sums(deployed, block_to_group)
            master_nll = sum(row["content"]["nll_sum"] for row in master)
            master_bytes = sum(row["content"]["bytes"] for row in master)
            old_master = doc["master_summary"]["content_bpb"]
            old_deployed = doc["deployed_summary"]["content_bpb"]
            deployed_nll = sum(row["content"]["nll_sum"] for row in deployed)
            deployed_bytes = sum(row["content"]["bytes"] for row in deployed)
            result["arms"][arm][milestone] = {
                "master": {
                    "nll_sum_nats": master_nll,
                    "bytes": master_bytes,
                    "targets": sum(row["content"]["count"] for row in master),
                    "old_content_bpb_nats_per_byte": old_master,
                    "recomputed_nats_per_byte": master_nll / master_bytes,
                    "corrected_bits_per_byte": master_nll / master_bytes / LN2,
                    "unit_error_confirmed": abs(
                        old_master - master_nll / master_bytes) < 1e-12,
                    "old_value_was_bits": False,
                },
                "deployed": {
                    "nll_sum_nats": deployed_nll,
                    "bytes": deployed_bytes,
                    "targets": sum(row["content"]["count"] for row in deployed),
                    "old_content_bpb_nats_per_byte": old_deployed,
                    "recomputed_nats_per_byte": deployed_nll / deployed_bytes,
                    "corrected_bits_per_byte": deployed_nll / deployed_bytes / LN2,
                    "unit_error_confirmed": abs(
                        old_deployed - deployed_nll / deployed_bytes) < 1e-12,
                    "old_value_was_bits": False,
                },
                "old_delta_nats_per_byte": old_deployed - old_master,
                "corrected_delta_bits_per_byte": (
                    deployed_nll / deployed_bytes
                    - master_nll / master_bytes) / LN2,
            }
            grouped[arm][milestone] = {
                "master": master_groups,
                "deployed": deployed_groups,
            }
    for milestone in ("12000000", "24000000"):
        result["paired"][milestone] = {}
        for arm in ("F", "L"):
            result["paired"][milestone][f"{arm}_minus_P"] = {
                mode: bootstrap(grouped[arm][milestone][mode],
                                grouped["P"][milestone][mode])
                for mode in ("master", "deployed")
            }
        for arm in ("P", "F", "L"):
            result["paired"][milestone][f"{arm}_deployed_minus_master"] = \
                bootstrap(grouped[arm][milestone]["deployed"],
                          grouped[arm][milestone]["master"])
    # Compare with the original nats/byte group bootstrap.
    comparison = {}
    for milestone in ("12000000", "24000000"):
        old = old_analysis.get("component_bootstrap", {}).get(milestone, {})
        comparison[milestone] = {}
        for arm in ("F", "L"):
            key = f"{arm}_minus_P"
            if key in old:
                old_mean = old[key]["deployed"]["mean"]
                new_mean = result["paired"][milestone][key]["deployed"][
                    "mean_nats_per_byte"]
                comparison[milestone][key] = {
                    "old_mean_nats_per_byte": old_mean,
                    "recomputed_mean_nats_per_byte": new_mean,
                    "difference": new_mean - old_mean,
                    "corrected_mean_bits_per_byte": new_mean / LN2,
                }
    result["old_analysis_comparison"] = comparison
    result["note"] = (
        "Attempt-001 content_bpb values were nats/byte, not bits/byte. "
        "The rank and relative differences are unchanged; all absolute "
        "values here are corrected by 1/ln(2).")
    return result


def full_analysis(eval_root, checkpoints_doc):
    summary = load(eval_root / "full-eval-summary.json")
    result = {
        "schema": "splot-t0089-analysis-v2",
        "source_manifest_sha256": summary["dataset_manifest_sha256"],
        "validation_blocks": summary["validation_blocks"],
        "panel_blocks": summary["panel_blocks"],
        "checkpoints": {},
        "full_paired": {},
        "panel_paired": {},
        "per_domain": {},
        "per_language": {},
        "units": {
            "nats_per_byte": "natural-log cross entropy / target bytes",
            "bits_per_byte": "nats_per_byte / ln(2)",
            "eos": "EOS NLL and count reported separately; bytes are zero",
        },
        "descriptive_only": True,
        "decision_margin": None,
        "decision_note": ("One seed; no threshold frozen before outcomes; "
                          "no adoption claim."),
        "test_blocks_read": False,
    }
    group_cache = {}
    panel_cache = {}
    for label, record in summary["checkpoints"].items():
        result["checkpoints"][label] = {
            "kind": record["kind"],
            "checkpoint_sha256": record["checkpoint_sha256"],
            "model_digest": record["model_digest"],
            "identity": record["identity"],
            "payload_bytes": record["payload_bytes"],
            "payload_sha256": record["payload_sha256"],
            "master": record["master"],
            "deployed": record["deployed"],
        }
        group_cache[label] = {
            mode: load(eval_root / f"groups-{label}-{mode}.json")
            for mode in ("master", "deployed")
        }
        panel_cache[label] = {
            mode: load(eval_root / f"groups-panel-{label}-{mode}.json")
            for mode in ("master", "deployed")
        }

    def pair_groups(left, right, cache, mode):
        return bootstrap(cache[left][mode], cache[right][mode])

    by_arm = {}
    for label in summary["checkpoints"]:
        arm, milestone = label.split("-")
        by_arm.setdefault(milestone, {})[arm] = label
    for milestone, arms in by_arm.items():
        result["full_paired"][milestone] = {}
        result["panel_paired"][milestone] = {}
        for arm in ("F", "L"):
            result["full_paired"][milestone][f"{arm}_minus_P"] = {
                mode: pair_groups(arms[arm], arms["P"], group_cache, mode)
                for mode in ("master", "deployed")
            }
            result["panel_paired"][milestone][f"{arm}_minus_P"] = {
                mode: pair_groups(arms[arm], arms["P"], panel_cache, mode)
                for mode in ("master", "deployed")
            }
        for arm in ("P", "F", "L"):
            result["full_paired"][milestone][
                f"{arm}_deployed_minus_master"] = bootstrap(
                group_cache[arms[arm]]["deployed"],
                group_cache[arms[arm]]["master"])

    # Per-domain/language differences in corrected bits/byte.
    for milestone, arms in by_arm.items():
        for table in ("by_domain", "by_language"):
            result["per_domain" if table == "by_domain" else "per_language"][
                milestone] = {}
            for arm in ("F", "L"):
                left = summary["checkpoints"][arms[arm]]["deployed"][table]
                right = summary["checkpoints"][arms["P"]]["deployed"][table]
                keys = sorted(set(left) & set(right))
                result["per_domain" if table == "by_domain" else "per_language"][
                    milestone][f"{arm}_minus_P"] = {
                    key: {
                        "left_bits_per_byte": left[key]["content"]["bits_per_byte"],
                        "right_bits_per_byte": right[key]["content"]["bits_per_byte"],
                        "difference_bits_per_byte": (
                            left[key]["content"]["bits_per_byte"]
                            - right[key]["content"]["bits_per_byte"]),
                        "left_bytes": left[key]["content"]["bytes"],
                        "right_bytes": right[key]["content"]["bytes"],
                    } for key in keys
                }
    # EOS/offset2 presentation from the checkpoint totals.
    result["eos_offset"] = {}
    for label, record in summary["checkpoints"].items():
        entry = {}
        for mode in ("master", "deployed"):
            totals = record[mode]["totals"]
            entry[mode] = {
                "eos_nll_nats": totals["eos"]["nll_sum_nats"],
                "eos_count": totals["eos"]["count"],
                "eos_nats_per_token": (
                    totals["eos"]["nll_sum_nats"] / totals["eos"]["count"]
                    if totals["eos"]["count"] else None),
                "eos_bits_per_token": (
                    totals["eos"]["nll_sum_nats"] / totals["eos"]["count"] / LN2
                    if totals["eos"]["count"] else None),
                "offset2_depth1_content_bits_per_byte": totals[
                    "offset2_depth1"]["bits_per_byte"],
                "offset2_depth1_eos_count": totals[
                    "offset2_depth1_eos"]["count"],
                "offset2_depth1_eos_nll_nats": totals[
                    "offset2_depth1_eos"]["nll_sum_nats"],
                "offset2_depth2_content_bits_per_byte": totals[
                    "offset2_depth2"]["bits_per_byte"],
                "offset2_depth2_eos_count": totals[
                    "offset2_depth2_eos"]["count"],
                "offset2_depth2_eos_nll_nats": totals[
                    "offset2_depth2_eos"]["nll_sum_nats"],
                "panel_content_bits_per_byte": record[mode][
                    "panel_totals"]["content"]["bits_per_byte"],
                "full_content_bits_per_byte": totals["content"]["bits_per_byte"],
            }
        result["eos_offset"][label] = entry
    return result


def resource_accounting(scratch_root, eval_root, attempt1):
    result = {"schema": "splot-t0089-resource-accounting-v1",
              "arms": {}, "evaluation": {}, "notes": []}
    for arm in ("P", "F", "L"):
        path = scratch_root / f"{arm}.supervisor.jsonl"
        segments = []
        current = None
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("event") == "launch":
                current = {"launch": len(segments) + 1,
                           "pid": row.get("pid"), "pgid": row.get("pgid"),
                           "limits": row.get("limits")}
                segments.append(current)
            elif row.get("event") == "stop" and current is not None:
                current.update({
                    "elapsed_s": row.get("elapsed_s"),
                    "reason": row.get("reason"),
                    "exit_code": row.get("exit_code"),
                    "status": row.get("status"),
                    "samples": row.get("samples"),
                    "max_owned_gpu_bytes": row.get("max_owned_gpu_bytes"),
                    "max_owned_rss_bytes": row.get("max_owned_rss_bytes"),
                })
                current = None
        if arm == "P":
            # The first two launches are the discarded initial P run; the
            # final two are the accepted run.  Attribution is by chronology
            # and is explicitly marked as inferred because the local directory
            # was deleted.
            for index, segment in enumerate(segments):
                segment["attribution"] = (
                    "discarded_initial_P_inferred" if index < 2 else "final_P")
        else:
            for segment in segments:
                segment["attribution"] = f"final_{arm}"
        final = [segment for segment in segments
                 if segment["attribution"] == f"final_{arm}"]
        discarded = [segment for segment in segments
                     if segment["attribution"] == "discarded_initial_P_inferred"]
        run_path = scratch_root / "arms" / arm / "run.json"
        run = load(run_path) if run_path.exists() else {}
        result["arms"][arm] = {
            "segments": segments,
            "discarded_segments": discarded,
            "final_segments": final,
            "full_arm_wall_lower_bound_s": sum(
                segment.get("elapsed_s") or 0.0 for segment in final),
            "run_json_last_segment_wall_s": run.get("wall_seconds"),
            "run_json_peak_allocated_bytes": run.get("peak_allocated_bytes"),
            "run_json_peak_reserved_bytes": run.get("peak_reserved_bytes"),
            "training_peak_owned_gpu_bytes": max(
                (segment.get("max_owned_gpu_bytes") or 0) for segment in final),
            "training_peak_owned_rss_bytes": max(
                (segment.get("max_owned_rss_bytes") or 0) for segment in final),
            "watchdog_seconds": final[0].get("limits", {}).get("deadline_s")
            if final else None,
            "segmentation_reason": "independent supervisor 3600 s watchdog; "
                                   "not a scientific horizon",
        }
    summary = load(eval_root / "full-eval-summary.json")
    for label, record in summary["checkpoints"].items():
        result["evaluation"][label] = {
            "master_seconds": record["master"]["seconds"],
            "deployed_seconds": record["deployed"]["seconds"],
            "master_peak_allocated_bytes": record["master"]["peak_allocated_bytes"],
            "deployed_peak_allocated_bytes": record["deployed"]["peak_allocated_bytes"],
            "master_peak_reserved_bytes": record["master"]["peak_reserved_bytes"],
            "deployed_peak_reserved_bytes": record["deployed"]["peak_reserved_bytes"],
            "blocks": summary["scored_blocks"],
            "note": "Evaluation peak is measured separately after model load; "
                    "it is not the training peak.",
        }
    old_eval = {}
    for arm in ("P", "F", "L"):
        for milestone in ("12000000", "24000000"):
            path = attempt1 / f"eval-{arm}-{milestone}.json"
            if path.exists():
                doc = load(path)
                old_eval[f"{arm}-{milestone}"] = {
                    "master_eval_seconds": doc["master"].get("eval_seconds"),
                    "deployed_eval_seconds": doc["deployed"].get("eval_seconds"),
                    "master_peak_allocated_bytes": doc["master"].get(
                        "peak_allocated_bytes"),
                    "deployed_peak_allocated_bytes": doc["deployed"].get(
                        "peak_allocated_bytes"),
                }
    result["attempt1_evaluation"] = old_eval
    result["notes"] = [
        "Initial P local directory was deleted after a milestone mapping bug; "
        "only the supervisor chronology remains and attribution is inferred.",
        "Resume overhead between watchdog segments was not recorded; full-arm "
        "wall is a lower bound from actual segment elapsed times.",
        "Attempt-001 run.json wall is the last segment only; it is not the full "
        "arm wall.",
        "Attempt-001 peak values reset at each step/eval and include evaluation "
        "peaks; they are not directly comparable to a single training peak.",
        "The 3600 s supervisor deadlines were operational watchdogs, not "
        "scientific cutoffs; D0048 removed elapsed-time task bounds.",
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--attempt1-evidence", required=True, type=Path)
    parser.add_argument("--scratch-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    panel = old_panel(args.attempt1_evidence)
    analysis = full_analysis(args.eval_root, None)
    resources = resource_accounting(args.scratch_root, args.eval_root,
                                    args.attempt1_evidence)
    write(out / "panel-correction.json", panel)
    write(out / "analysis.json", analysis)
    write(out / "resource-accounting.json", resources)
    print(json.dumps({
        "panel_unit_error_confirmed": all(
            row["master"]["unit_error_confirmed"]
            for arm in panel["arms"].values() for row in arm.values()),
        "full_arms": sorted(analysis["checkpoints"]),
        "full_24m_deployed_F_minus_P": analysis["full_paired"].get(
            "24000000", {}).get("F_minus_P", {}).get("deployed"),
        "full_24m_deployed_L_minus_P": analysis["full_paired"].get(
            "24000000", {}).get("L_minus_P", {}).get("deployed"),
        "resources": {arm: {
            "full_wall_lower_bound_s": result["full_arm_wall_lower_bound_s"],
            "training_peak_owned_gpu_bytes": result["training_peak_owned_gpu_bytes"],
        } for arm, result in resources["arms"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
