"""T0060 summary analysis: pair effects, clusters, panel controls and cost."""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def bpb(nll, nbytes):
    return nll / (math.log(2) * nbytes) if nbytes else None


def cluster_bootstrap(rows, *, draws=2000, seed=6060):
    """Rows are (delta_bpb, content_bytes) at group/component cluster level."""
    if not rows:
        return {"draws": 0, "mean": None, "ci95": None}
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        total = sum(weight for _, weight in sample)
        means.append(sum(delta * weight for delta, weight in sample) / total)
    means.sort()
    return {"draws": draws, "mean": sum(means) / len(means),
            "ci95": [means[int(0.025 * (len(means) - 1))],
                     means[int(0.975 * (len(means) - 1))]]}


def pair_effect(splot, dense):
    a = splot["validation_final"]["by_group"]
    b = dense["validation_final"]["by_group"]
    if set(a) != set(b):
        raise RuntimeError("pair validation groups differ")
    rows = []
    for key in sorted(a):
        if a[key]["content_bytes"] != b[key]["content_bytes"]:
            raise RuntimeError("pair content bytes differ")
        rows.append(((a[key]["content_nll"] - b[key]["content_nll"])
                     / (math.log(2) * a[key]["content_bytes"]),
                     a[key]["content_bytes"]))
    return {
        "final_bpb_splot": splot["validation_final"]["total"]["content_bpb"],
        "final_bpb_dense": dense["validation_final"]["total"]["content_bpb"],
        "delta_bpb_splot_minus_dense": (
            splot["validation_final"]["total"]["content_bpb"]
            - dense["validation_final"]["total"]["content_bpb"]),
        "group_cluster_bootstrap_delta": cluster_bootstrap(rows),
        "group_clusters": len(rows),
        "per_domain": domain_effect(splot, dense),
        "per_source": source_effect(splot, dense),
        "paired_order_equal": splot["order_sha256"] == dense["order_sha256"],
        "steps_equal": splot["steps"] == dense["steps"],
        "content_targets_equal": (splot["unique_content_targets"]
                                  == dense["unique_content_targets"]),
        "labels_each": splot["total_ntp_labels"],
    }


def domain_effect(splot, dense):
    a = aggregate(splot["validation_final"]["by_domain_language"], "domain")
    b = aggregate(dense["validation_final"]["by_domain_language"], "domain")
    return {key: {
        "splot_bpb": a[key]["bpb"], "dense_bpb": b[key]["bpb"],
        "delta_bpb": a[key]["bpb"] - b[key]["bpb"],
        "content_bytes": a[key]["bytes"],
    } for key in sorted(set(a) & set(b))}


def source_effect(splot, dense):
    a = splot["validation_final"]["by_source"]
    b = dense["validation_final"]["by_source"]
    return {key: {
        "splot_bpb": a[key]["content_bpb"], "dense_bpb": b[key]["content_bpb"],
        "delta_bpb": a[key]["content_bpb"] - b[key]["content_bpb"],
        "content_bytes": a[key]["content_bytes"],
    } for key in sorted(set(a) & set(b))}


def aggregate(cells, field):
    out = {}
    for key, value in cells.items():
        name = key.split("/", 1)[0]
        item = out.setdefault(name, {"nll": 0.0, "bytes": 0})
        item["nll"] += value["content_nll"]
        item["bytes"] += value["content_bytes"]
    for item in out.values():
        item["bpb"] = bpb(item["nll"], item["bytes"])
    return out


def spread(values):
    return {"n": len(values), "mean": statistics.mean(values),
            "min": min(values), "max": max(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "values": values}


def main():
    root = Path("/home/jack/splot-T0060-scratch/attempt-001")
    out = root / "analysis"
    runs = {}
    for seed in (42, 43, 44):
        for arm in ("splot", "dense"):
            runs[(seed, arm)] = load(root / f"runs/seed{seed}/{arm}/run.json")
    cost = load(root / "cost/full-wall.json")
    panel = load(root / "panel.json")
    prep = load(root / "prep.json")
    manifest = load(root / "stream-v4/manifest.json")
    records = [json.loads(line) for line in (root / "eligible.jsonl").read_text().splitlines()]
    train_documents = sum(1 for record in records if record["split"] == "train")

    pairs = {}
    for seed in (42, 43, 44):
        pairs[str(seed)] = pair_effect(runs[(seed, "splot")],
                                       runs[(seed, "dense")])

    multi = {
        "splot_final_bpb": spread([pairs[str(s)]["final_bpb_splot"]
                                    for s in (42, 43, 44)]),
        "dense_final_bpb": spread([pairs[str(s)]["final_bpb_dense"]
                                    for s in (42, 43, 44)]),
        "delta_bpb": spread([pairs[str(s)]["delta_bpb_splot_minus_dense"]
                              for s in (42, 43, 44)]),
        "step_seconds_ratio": spread([
            cost["runs"][f"{s}-splot"]["step_seconds_sum"]
            / cost["runs"][f"{s}-dense"]["step_seconds_sum"]
            for s in (42, 43, 44)]),
        "full_wall_ratio": spread([
            cost["runs"][f"{s}-splot"]["reconstructed_full_wall_seconds"]
            / cost["runs"][f"{s}-dense"]["reconstructed_full_wall_seconds"]
            for s in (42, 43, 44)]),
        "peak_vram_splot": spread([
            cost["runs"][f"{s}-splot"]["peak_cuda_allocated_bytes"]
            for s in (42, 43, 44)]),
        "peak_vram_dense": spread([
            cost["runs"][f"{s}-dense"]["peak_cuda_allocated_bytes"]
            for s in (42, 43, 44)]),
    }

    panel_results = {}
    routing = {}
    for seed in (42, 43, 44):
        summary = load(root / f"diagnostics/seed{seed}/probe-summary.json")
        panel_results[str(seed)] = summary["checkpoints"]
        final = load(root / f"diagnostics/seed{seed}/seed{seed}-final.json")
        rows = final["routing"]["rows_detail"]
        global_dead = final["routing"]["global_dead"]
        routing[str(seed)] = {
            "rows": len(rows),
            "cells": len({(row["physical_pool"], row["pass"], row["domain"],
                           row["language"], row["source"])
                          for row in rows}),
            "pool_passes": len(global_dead),
            "globally_dead_experts": sum(global_dead.values()),
            "cells_with_dead_experts": sum(1 for row in rows
                                           if row["dead_cell_experts"]),
            "cell_expert_absences": sum(row["dead_cell_experts"] for row in rows),
            "assignment_invariant": all(row["assignment_count"]
                                        == row["expected_assignments"]
                                        for row in rows),
            "content_tokens": sum(row["content_tokens"] for row in rows),
            "source_domain_cells": len({(row["source"], row["domain"])
                                        for row in rows}),
        }

    single = load(root / "diagnostics/single-module/single-module.json")
    single_summary = {
        name: {
            "identity_exact": value["identity_exact"],
            "mean_delta_bpb": statistics.mean(
                v["delta_bpb"] for v in value["controls"].values()),
            "deltas": [v["delta_bpb"] for v in value["controls"].values()],
            "downstream_signature_l1": value["downstream_signature_l1"],
        } for name, value in single["modules"].items()
    }

    alignment = load(root / "diagnostics/alignment/alignment.json")
    align_summary = {}
    for seed, pools in alignment["per_pool"].items():
        best = []
        identity = []
        gaps = []
        for key, item in pools.items():
            value = item["assignment_share"]
            best.append(value["best_correlation"])
            identity.append(value["identity_correlation"])
            gaps.append(value["correlation_gap"])
        align_summary[seed] = {
            "pool_passes": len(pools),
            "mean_best_correlation": statistics.mean(best),
            "mean_identity_correlation": statistics.mean(identity),
            "mean_correlation_gap": statistics.mean(gaps),
            "pools_gap_below_0_001": sum(1 for gap in gaps if gap < 0.001),
            "note": "Small best-vs-second gaps make expert identity ambiguous.",
        }

    corpus = {
        "manifest_sha256": panel["manifest_sha256"],
        "tokenizer_artifact_sha256": prep["tokenizer_sha"],
        "eligible_documents": prep["eligible_docs"],
        "excluded_unresolved_documents": prep["excluded_docs"],
        "train_documents": train_documents,
        "train_content_targets": manifest["counts"]["by_split"]["train"]["content_tokens"],
        "train_content_target_bytes": manifest["counts"]["by_split"]["train"]["content_target_bytes"],
        "validation_content_targets": manifest["counts"]["by_split"]["validation"]["content_tokens"],
        "test_content_targets": manifest["counts"]["by_split"]["test"]["content_tokens"],
        "train_language_bytes": {"en": 21186330, "pl": 16739014},
        "train_pl_byte_fraction": 16739014 / (16739014 + 21186330),
        "validation_language_bytes": {"en": 2997285, "pl": 1023485},
        "shared_train_validation_domains": [
            "life_science", "math", "physical_science",
            "programming", "social_science", "systems"],
        "test_sealed": True,
        "admission": manifest["admission"],
        "source_domain_confounding": (
            "Panel sources are nested in domain/language cells (e.g. arxiv-cc "
            "supplies math/physical science; cpython-docs programming; dgt-tm "
            "and ppc social science; ies-wwc education). Source, domain and "
            "language effects are not separable."),
    }

    result = {
        "schema": "splot-t0060-analysis-v1",
        "corpus": corpus,
        "panel": {
            "blocks": panel["selected_blocks"],
            "domains": panel["domains"],
            "groups": panel["groups"],
            "components": panel["components"],
            "sources": panel["sources"],
            "cells": panel["cells"],
        },
        "pairs": pairs,
        "multi_seed": multi,
        "panel_checkpoints": panel_results,
        "routing": routing,
        "single_module": single_summary,
        "alignment": align_summary,
        "cost": cost,
        "limitations": [
            "Three seeds, one fresh cohort; no strict T0056 replication.",
            "Full wall for pre/post validation and final checkpoint was reconstructed from measured components because the frozen trainer did not instrument those phases.",
            "Panel has seven domains but only six shared train/validation domains; education is validation-only.",
            "Source/domain/language are confounded; per-source effects are descriptive.",
            "Load-preserving route reassignment is not a semantic expert swap; positive deltas do not establish semantic specialization.",
            "Alignment permutation gaps are small; expert identity across seeds is ambiguous.",
            "Test split was never evaluated.",
        ],
        "test_metric": False,
    }
    write(out / "analysis.json", result)
    print(json.dumps({
        "pairs": {k: {"delta": v["delta_bpb_splot_minus_dense"],
                      "ci95": v["group_cluster_bootstrap_delta"]["ci95"]}
                  for k, v in pairs.items()},
        "multi": multi,
        "routing": routing,
        "single": {k: {"mean": v["mean_delta_bpb"]}
                   for k, v in single_summary.items()},
        "alignment": align_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
