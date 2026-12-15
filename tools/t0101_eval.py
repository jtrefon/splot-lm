#!/usr/bin/env python3
"""T0101 recurrent expert diversity and offline selective-depth screen.

The study reuses the frozen T0100 panel and the verified T0099 100M/147.2M
checkpoints.  It measures physical-layer/logical-pass route overlap, a shuffled
pair reference, and hypothetical token-wise early exit from R1 confidence.  It
never trains, changes defaults, decodes adaptively or publishes raw routes,
token IDs, text or logits.

The public command is a foreground supervisor; ``--worker`` is internal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0101"
ATTEMPT = 4
EVIDENCE = ROOT / "experiments/results/T0101/attempt-004"
LN2 = math.log(2.0)
TARGET_START = 384  # A input: BOS + 384 history; logits 384..511 predict 128 targets
TARGET_COUNT = 128
SHAPE_INPUTS = 512
MAX_FAMILIES = 32
CALIBRATION = 16
ASSESSMENT = 16
NOMINAL_EXITS = (0.10, 0.25, 0.50, 0.75)
CHECK_IDS = (
    "preservation", "identity", "panel", "parity", "routing_oracle",
    "diversity", "split_integrity", "selective_quality", "cost_model",
    "uncertainty", "resource_safety", "privacy", "regression",
)
INPUT_KEYS = ("checkpoint_100m", "checkpoint_147m", "token_root", "tokenizer",
              "corpus_manifest", "schedule", "panel", "cost")
CAP_RSS = 5 * 1024**3
CAP_MPS = 3 * 1024**3
MIN_MEMORY_LEVEL = 30
MIN_DISK = 20 * 1000**3
MAX_SWAP_GROWTH = 512 * 1024**2
HEARTBEAT_TIMEOUT = 180.0
SAMPLE_INTERVAL = 5.0


class EvalError(RuntimeError):
    pass


class StopWork(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def sanitize(text, *roots):
    import re
    text = str(text)
    for root in sorted({str(item) for item in roots if item},
                       key=len, reverse=True):
        text = text.replace(root, "<PRIVATE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text


def check_deadline(deadline, now=None):
    remaining = float(deadline) - (time.time() if now is None else float(now))
    if remaining <= 0:
        raise StopWork("deadline")
    return remaining


# ---------------------------------------------------------------------------
# Inputs and identity


def load_inputs(path):
    try:
        inputs = read_json(path)
    except (OSError, ValueError) as exc:
        raise EvalError("locator unreadable: " + type(exc).__name__) from exc
    missing = [key for key in INPUT_KEYS if not inputs.get(key)]
    if missing:
        raise EvalError("locator missing: " + ", ".join(missing))
    resolved = {}
    for key in INPUT_KEYS:
        item = Path(inputs[key]).expanduser()
        if not item.exists():
            raise EvalError(f"locator target missing: {key}")
        resolved[key] = item
    return resolved


def _panel_digest(panel):
    return digest({key: value for key, value in panel.items()
                   if key != "panel_sha256"})


def verify_all(inputs):
    """Verify T0099 weights, T0100 panel and T0100 cost before any logits."""
    import t0100_eval as t0

    base_inputs = {key: inputs[key] for key in t0.INPUT_KEYS}
    identity, checkpoints, index, schedule, evidence = t0.verify_identity(
        base_inputs)
    panel = read_json(inputs["panel"])
    if panel.get("schema") != "splot-T0100-panel-v1":
        raise EvalError("unexpected panel schema")
    if panel.get("panel_sha256") != _panel_digest(panel):
        raise EvalError("panel digest mismatch")
    if panel.get("panel_count") != 64 or panel.get("families") != {
            "en": 32, "pl": 32}:
        raise EvalError("panel coverage mismatch")
    records = panel.get("records", [])
    if len(records) != 64:
        raise EvalError("panel record count mismatch")
    if len({item["panel_id"] for item in records}) != 64:
        raise EvalError("duplicate panel id")
    for language in ("en", "pl"):
        language_records = [item for item in records
                            if item["language"] == language]
        if len(language_records) != 32:
            raise EvalError(f"{language}: panel family count mismatch")
        if len({item["family_digest"] for item in language_records}) != 32:
            raise EvalError(f"{language}: duplicate family digest")
    entries = {t0._doc_digest(entry["doc_id"]): entry
               for entry in index["entries"]}
    for record in records:
        if record["doc_digest"] not in entries:
            raise EvalError("panel doc digest missing from token index")
        if record["donor_doc_digest"] not in entries:
            raise EvalError("panel donor digest missing from token index")
        entry = entries[record["doc_digest"]]
        if t0._family_digest(entry["family"]) != record["family_digest"]:
            raise EvalError("panel family digest mismatch")
        if int(entry["tokens"]) < 2048:
            raise EvalError("panel document shorter than 2048")
        if record.get("token_positions") != [1920, 2047]:
            raise EvalError("panel target positions changed")
        if record.get("panel_tokens") != 2048:
            raise EvalError("panel token count changed")
    cost = read_json(inputs["cost"])
    if cost.get("schema") != "splot-T0100-cost-v1":
        raise EvalError("unexpected T0100 cost schema")
    cost_rows = [row for row in cost.get("rows", [])
                 if row.get("shape") == "A"]
    if {row.get("language") for row in cost_rows} != {"en", "pl"}:
        raise EvalError("T0100 A-shape cost coverage missing")
    if any(row.get("repetitions") != 5 for row in cost_rows):
        raise EvalError("T0100 cost repetitions changed")
    return {
        "identity": identity,
        "checkpoints": checkpoints,
        "index": index,
        "schedule": schedule,
        "evidence": evidence,
        "panel": panel,
        "cost": cost,
        "entries": entries,
    }


def verify_panel_examples(panel, store, entries):
    """Recompute A labels/bytes for every frozen family before scoring."""
    import t0100_eval as t0
    report = []
    for record in panel["records"]:
        entry = entries[record["doc_digest"]]
        donor = entries[record["donor_doc_digest"]]
        example = t0.build_example(store, entry, "A", donor)
        if example["label_sha256"] != record["label_sha256"]:
            raise EvalError("panel label hash mismatch")
        if example["denominator_sha256"] != record["denominator_sha256"]:
            raise EvalError("panel denominator hash mismatch")
        if int(example["target_bytes"].sum()) != record["target_byte_span"]:
            raise EvalError("panel target byte span mismatch")
        if int(example["input_ids"].shape[0]) != SHAPE_INPUTS:
            raise EvalError("panel A input length mismatch")
        report.append({"panel_id": record["panel_id"],
                       "language": record["language"],
                       "family_digest": record["family_digest"],
                       "label_sha256": example["label_sha256"],
                       "denominator_sha256": example["denominator_sha256"],
                       "target_bytes": int(example["target_bytes"].sum())})
    return {"schema": "splot-T0101-panel-check-v1",
            "families": len(report), "records": report,
            "all_match": True, "created_utc": utc()}


# ---------------------------------------------------------------------------
# Split and routing


def freeze_split(panel):
    languages = {}
    for language in ("en", "pl"):
        records = [item for item in panel["records"]
                   if item["language"] == language]
        records.sort(key=lambda item: hashlib.sha256(
            ("T0101:42:" + item["family_digest"]).encode()).hexdigest())
        calibration = records[:CALIBRATION]
        assessment = records[CALIBRATION:]
        if len(calibration) != CALIBRATION or len(assessment) != ASSESSMENT:
            raise EvalError("split size mismatch")
        if {item["family_digest"] for item in calibration} & {
                item["family_digest"] for item in assessment}:
            raise EvalError("split family overlap")
        languages[language] = {
            "calibration": [item["panel_id"] for item in calibration],
            "assessment": [item["panel_id"] for item in assessment],
            "calibration_families": [item["family_digest"]
                                     for item in calibration],
            "assessment_families": [item["family_digest"]
                                    for item in assessment],
        }
    split = {
        "schema": "splot-T0101-split-v1",
        "seed": 42,
        "rule": "SHA-256('T0101:42:'+family_digest), first 16 calibration, "
                "remaining 16 assessment, per language",
        "languages": languages,
        "created_utc": utc(),
    }
    split["split_sha256"] = digest(split)
    return split


def split_lookup(split):
    lookup = {}
    for language, block in split["languages"].items():
        for name in ("calibration", "assessment"):
            for panel_id in block[name]:
                lookup[panel_id] = (language, name)
    return lookup


def route_arrays(route, length):
    """Validate and convert one physical routing record; no raw IDs leave."""
    import numpy as np
    indices = route.indices.detach().cpu().numpy()
    probabilities = route.probabilities.detach().cpu().numpy()
    selected = route.selected.detach().cpu().numpy()
    weights = route.weights.detach().cpu().numpy()
    if indices.shape != (length,) or not np.array_equal(
            indices, np.arange(length)):
        raise EvalError("routing position alignment mismatch")
    if probabilities.shape != (length, 8):
        raise EvalError("routing probability shape mismatch")
    if selected.shape != (length, 2) or weights.shape != (length, 2):
        raise EvalError("routing top-2 shape mismatch")
    if selected.min() < 0 or selected.max() >= 8:
        raise EvalError("routing expert id out of range")
    if (selected[:, 0] == selected[:, 1]).any():
        raise EvalError("top-2 experts are not distinct")
    expected = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
    if not np.array_equal(selected, expected):
        raise EvalError("selected experts do not match router order")
    if not np.allclose(probabilities.sum(-1), 1.0, atol=1e-5):
        raise EvalError("router probabilities do not sum to one")
    gathered = np.take_along_axis(probabilities, selected, axis=1)
    normalized = gathered / gathered.sum(-1, keepdims=True)
    if not np.allclose(weights, normalized, atol=1e-6):
        raise EvalError("selected weights do not match probabilities")
    if not np.allclose(weights.sum(-1), 1.0, atol=1e-5):
        raise EvalError("selected weights do not sum to one")
    return {"indices": indices, "probabilities": probabilities,
            "selected": selected, "weights": weights}


def routes_from_output(output, length):
    routes = {}
    for key, route in output.routing:
        stage, logical_pass, layer = key
        if stage != "C" or logical_pass not in (1, 2):
            continue
        routes[(logical_pass, layer)] = route_arrays(route, length)
    if len(routes) != 8:
        raise EvalError("expected four core layers for two passes")
    return routes


def overlap_counts(first, second):
    """Per-row shared top-2 count 0/1/2."""
    import numpy as np
    shared = (first[:, :, None] == second[:, None, :]).any(-1).sum(-1)
    return shared.astype(np.int8)


def jaccard(first, second):
    shared = overlap_counts(first, second)
    union = 4 - shared
    return shared / union


def entropy(probabilities):
    import numpy as np
    clipped = np.clip(probabilities, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(-1)


def pearson(left, right):
    import numpy as np
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size < 2 or left.std() == 0 or right.std() == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def family_routing(routes, nll1, nll2, argmax1, argmax2, bytes_array):
    """Aggregate one family's target-position routing and NLL association."""
    import numpy as np
    layer_metrics = {}
    positions = np.arange(TARGET_START, TARGET_START + TARGET_COUNT)
    for layer in range(4):
        r1 = routes[(1, layer)]
        r2 = routes[(2, layer)]
        sel1 = r1["selected"][positions]
        sel2 = r2["selected"][positions]
        shared = overlap_counts(sel1, sel2)
        jac = shared / (4 - shared)
        delta = nll2 - nll1
        by_overlap = {}
        for count in (0, 1, 2):
            mask = shared == count
            by_overlap[str(count)] = {
                "targets": int(mask.sum()),
                "nll_delta_sum": float(delta[mask].sum()),
                "nll_delta_mean": float(delta[mask].mean())
                if mask.any() else None,
            }
        load1 = np.bincount(sel1.reshape(-1), minlength=8) / sel1.size
        load2 = np.bincount(sel2.reshape(-1), minlength=8) / sel2.size
        util1 = np.bincount(r1["selected"].reshape(-1), minlength=8) \
            / r1["selected"].size
        util2 = np.bincount(r2["selected"].reshape(-1), minlength=8) \
            / r2["selected"].size
        layer_metrics[str(layer)] = {
            "overlap_counts": {str(value): int((shared == value).sum())
                               for value in (0, 1, 2)},
            "overlap_mean": float(shared.mean()),
            "jaccard_mean": float(jac.mean()),
            "entropy_pass1": float(entropy(r1["probabilities"][positions]).mean()),
            "entropy_pass2": float(entropy(r2["probabilities"][positions]).mean()),
            "load_pass1": load1.tolist(),
            "load_pass2": load2.tolist(),
            "utilization_pass1": util1.tolist(),
            "utilization_pass2": util2.tolist(),
            "top1_weight_pass1": float(r1["weights"][positions, 0].mean()),
            "top1_weight_pass2": float(r2["weights"][positions, 0].mean()),
            "weight_gap_pass1": float(
                (r1["weights"][positions, 0] - r1["weights"][positions, 1]).mean()),
            "weight_gap_pass2": float(
                (r2["weights"][positions, 0] - r2["weights"][positions, 1]).mean()),
            "margin_pass1": float(
                (r1["probabilities"][positions, 0]
                 - r1["probabilities"][positions, 1]).mean()),
            "margin_pass2": float(
                (r2["probabilities"][positions, 0]
                 - r2["probabilities"][positions, 1]).mean()),
            "nll_delta_by_overlap": by_overlap,
            "nll_delta_jaccard_r": pearson(delta, jac),
            "argmax_disagreement": int((argmax1 != argmax2).sum()),
        }
    all_shared = []
    for layer in range(4):
        all_shared.append(overlap_counts(
            routes[(1, layer)]["selected"][positions],
            routes[(2, layer)]["selected"][positions]))
    stacked = np.concatenate(all_shared)
    return {
        "layer_metrics": layer_metrics,
        "overlap_counts": {str(value): int((stacked == value).sum())
                           for value in (0, 1, 2)},
        "overlap_mean": float(stacked.mean()),
        "jaccard_mean": float((stacked / (4 - stacked)).mean()),
        "target_tokens": TARGET_COUNT,
        "argmax_disagreement": int((argmax1 != argmax2).sum()),
    }


# ---------------------------------------------------------------------------
# Shuffled reference


def shuffled_reference(families, permutations=100, seed=42):
    """Shuffle R2 routes across positions within language and layer."""
    import numpy as np
    rng = np.random.default_rng(seed)
    result = {}
    for language in ("en", "pl"):
        selected = [item for item in families if item["language"] == language]
        if not selected:
            continue
        result[language] = {}
        for layer in range(4):
            first = np.concatenate([item["routes1"][layer] for item in selected])
            second = np.concatenate([item["routes2"][layer] for item in selected])
            observed = overlap_counts(first, second)
            null = []
            for _ in range(permutations):
                permuted = second[rng.permutation(len(second))]
                counts = overlap_counts(first, permuted)
                null.append(float((counts / (4 - counts)).mean()))
            null = np.asarray(null)
            result[language][str(layer)] = {
                "observed_jaccard": float(
                    (observed / (4 - observed)).mean()),
                "null_jaccard_mean": float(null.mean()),
                "null_jaccard_p95": float(np.percentile(null, 95)),
                "null_jaccard_min": float(null.min()),
                "null_jaccard_max": float(null.max()),
                "permutations": permutations,
                "seed": seed,
            }
    return {"schema": "splot-T0101-shuffled-v1", "languages": result,
            "permutations": permutations, "seed": seed,
            "created_utc": utc()}


# ---------------------------------------------------------------------------
# Selective depth


def choose_threshold(values, nominal, higher_is_better):
    """Conservative deterministic quantile with tie abstention."""
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    target = int(math.floor(float(nominal) * len(values)))
    if target <= 0:
        return {"threshold": None, "calibration_exit": 0.0,
                "calibration_exit_count": 0, "nominal": nominal}
    unique = np.unique(values)
    ordered = unique[::-1] if higher_is_better else unique
    best_threshold = None
    best_count = 0
    for threshold in ordered:
        count = int((values >= threshold).sum()) if higher_is_better \
            else int((values <= threshold).sum())
        if count <= target and count >= best_count:
            best_threshold = float(threshold)
            best_count = count
    if best_count == 0:
        return {"threshold": None, "calibration_exit": 0.0,
                "calibration_exit_count": 0, "nominal": nominal}
    return {"threshold": best_threshold,
            "calibration_exit": best_count / len(values),
            "calibration_exit_count": best_count,
            "nominal": nominal}


def exit_mask(values, threshold, higher_is_better):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    if threshold is None:
        return np.zeros(values.shape, dtype=bool)
    return values >= threshold if higher_is_better \
        else values <= threshold


def mask_for_fraction(length, fraction, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    count = int(round(float(fraction) * length))
    mask = np.zeros(length, dtype=bool)
    if count > 0:
        mask[rng.choice(length, size=min(count, length), replace=False)] = True
    return mask


def bootstrap_delta(families, reps=10000, seed=42):
    """Whole-family paired bootstrap of a pooled NLL/byte delta."""
    families = [item for item in families if item["bytes"] > 0]
    if not families:
        raise EvalError("empty bootstrap")
    rng = random.Random(seed)
    point = (sum(item["delta"] for item in families)
             / (LN2 * sum(item["bytes"] for item in families)))
    values = []
    for _ in range(reps):
        numerator = 0.0
        denominator = 0.0
        for _ in range(len(families)):
            item = families[rng.randrange(len(families))]
            numerator += item["delta"]
            denominator += item["bytes"]
        values.append(numerator / (LN2 * denominator))
    values.sort()
    return {
        "reps": reps, "seed": seed, "families": len(families),
        "point": point,
        "median": values[len(values) // 2],
        "upper_95": values[int(0.95 * (len(values) - 1))],
        "lower_95": values[int(0.05 * (len(values) - 1))],
    }


def bootstrap_pooled(per_language, reps=10000, seed=42):
    """Resample whole families independently within each language."""
    rng = random.Random(seed)
    languages = [name for name in ("en", "pl") if per_language.get(name)]
    point = (sum(item["delta"] for name in languages
                 for item in per_language[name])
             / (LN2 * sum(item["bytes"] for name in languages
                          for item in per_language[name])))
    values = []
    for _ in range(reps):
        numerator = 0.0
        denominator = 0.0
        for name in languages:
            families = per_language[name]
            for _ in range(len(families)):
                item = families[rng.randrange(len(families))]
                numerator += item["delta"]
                denominator += item["bytes"]
        values.append(numerator / (LN2 * denominator))
    values.sort()
    return {
        "reps": reps, "seed": seed,
        "families": sum(len(per_language[name]) for name in languages),
        "point": point,
        "median": values[len(values) // 2],
        "upper_95": values[int(0.95 * (len(values) - 1))],
        "lower_95": values[int(0.05 * (len(values) - 1))],
    }


def evaluate_mask(family_data, mask, language, checkpoint):
    """Exact selected NLL/BPB for one candidate mask."""
    selected = []
    for item in family_data:
        if item["language"] != language:
            continue
        choose = mask(item)
        delta = float((choose * item["r1_nll"]).sum()
                      + ((~choose) * item["r2_nll"]).sum()
                      - item["r2_nll"].sum())
        selected.append({
            "delta": delta, "bytes": item["bytes"],
            "selected_nll": float((choose * item["r1_nll"]).sum()
                                  + ((~choose) * item["r2_nll"]).sum()),
            "all_r2_nll": float(item["r2_nll"].sum())})
    selected_nll = sum(float(item["selected_nll"]) for item in selected)
    all_r2_nll = sum(float(item["all_r2_nll"]) for item in selected)
    total_bytes = sum(item["bytes"] for item in selected)
    point = ((selected_nll - all_r2_nll) / (LN2 * total_bytes)
             if total_bytes else 0.0)
    upper = max((item["delta"] / (LN2 * item["bytes"]))
                for item in selected) if selected else 0.0
    exits = sum(int(mask(item).sum()) for item in family_data
                if item["language"] == language)
    total = sum(len(item["r1_nll"]) for item in family_data
                if item["language"] == language)
    disagreement = sum(int((mask(item) * item["argmax_disagree"]).sum())
                       for item in family_data
                       if item["language"] == language)
    return {
        "families": len(selected),
        "selected_nll": selected_nll,
        "all_r2_nll": all_r2_nll,
        "bytes": total_bytes,
        "bpb_selected": selected_nll / (LN2 * total_bytes)
        if total_bytes else None,
        "bpb_all_r2": all_r2_nll / (LN2 * total_bytes)
        if total_bytes else None,
        "point": point,
        "worst_family_delta": upper,
        "exit_fraction": exits / total if total else 0.0,
        "selected_argmax_disagreement": disagreement / exits if exits else 0.0,
        "bootstrap": bootstrap_delta(selected),
    }


def evaluate_candidate(family_data, decide, name, checkpoint, signal,
                       threshold_source, nominal, thresholds, cost):
    per_language = {}
    pooled_families = []
    for language in ("en", "pl"):
        mask = lambda item: decide(item, language)
        per_language[language] = evaluate_mask(family_data, mask, language,
                                               checkpoint)
        for item in family_data:
            if item["language"] != language:
                continue
            choose = mask(item)
            pooled_families.append({
                "delta": float((choose * item["r1_nll"]).sum()
                               + ((~choose) * item["r2_nll"]).sum()
                               - item["r2_nll"].sum()),
                "bytes": item["bytes"]})
    pooled = bootstrap_pooled({
        language: [{
            "delta": float((mask(item) * item["r1_nll"]).sum()
                           + ((~mask(item)) * item["r2_nll"]).sum()
                           - item["r2_nll"].sum()),
            "bytes": item["bytes"]}
            for item in family_data if item["language"] == language]
        for language, mask in (
            ("en", lambda item: decide(item, "en")),
            ("pl", lambda item: decide(item, "pl")))})
    gate = {
        "pooled_upper_95": pooled["upper_95"],
        "language_upper_95": {language: per_language[language]["bootstrap"][
            "upper_95"] for language in ("en", "pl")},
        "language_exit": {language: per_language[language]["exit_fraction"]
                          for language in ("en", "pl")},
        "pooled_pass": pooled["upper_95"] <= 0.005,
        "language_pass": all(per_language[language]["bootstrap"]["upper_95"]
                             <= 0.01 for language in ("en", "pl")),
        "exit_pass": all(per_language[language]["exit_fraction"] >= 0.25
                         for language in ("en", "pl")),
    }
    gate["pass"] = bool(gate["pooled_pass"] and gate["language_pass"]
                        and gate["exit_pass"])
    savings = {}
    for language in ("en", "pl"):
        row = next((item for item in cost.get("rows", [])
                    if item.get("language") == language
                    and item.get("shape") == "A"), None)
        if row:
            savings[language] = {
                "exit_fraction": per_language[language]["exit_fraction"],
                "loops1_s": row["loops1_median_s"],
                "loops2_s": row["loops2_median_s"],
                "optimistic_saving_fraction": (
                    per_language[language]["exit_fraction"]
                    * (row["loops2_median_s"] - row["loops1_median_s"])
                    / row["loops2_median_s"]),
                "assumption": "token-wise independent exit, no cache/state "
                              "dependencies, no overhead, T0100 final A cost",
            }
    return {
        "name": name,
        "checkpoint": checkpoint,
        "signal": signal,
        "threshold_source": threshold_source,
        "nominal": nominal,
        "thresholds": thresholds,
        "per_language": per_language,
        "pooled": pooled,
        "gate": gate,
        "cost_model": savings,
    }


def build_selective(family_data, thresholds, cost, lookup):
    """All always/random/entropy/margin candidates on the assessment split."""
    candidates = []
    for checkpoint in ("147m", "100m"):
        rows = [item for item in family_data
                if item["checkpoint"] == checkpoint
                and lookup[item["panel_id"]][1] == "assessment"]
        candidates.append(evaluate_candidate(
            rows, lambda item, language: np_ones(item), "always_r1",
            checkpoint, "always_r1", "none", None, {}, cost))
        candidates.append(evaluate_candidate(
            rows, lambda item, language: np_zeros(item), "always_r2",
            checkpoint, "always_r2", "none", None, {}, cost))
        for source in ("147m", "own"):
            for signal in ("entropy", "margin"):
                for nominal in NOMINAL_EXITS:
                    key = (source, "147m" if source == "147m" else checkpoint,
                           signal, str(nominal))
                    if key not in thresholds:
                        continue
                    threshold_by_language = {
                        language: thresholds[key]["languages"][language][
                            "threshold"] for language in ("en", "pl")}
                    higher = signal == "margin"

                    def decide(item, language,
                               threshold_by_language=threshold_by_language,
                               higher=higher):
                        values = item["entropy"] if not higher else item["margin"]
                        return exit_mask(values,
                                         threshold_by_language[language],
                                         higher)

                    candidates.append(evaluate_candidate(
                        rows, decide,
                        f"{signal}_{nominal:.2f}_{source}", checkpoint,
                        signal, source, nominal,
                        {language: thresholds[key]["languages"][language]
                         for language in ("en", "pl")}, cost))
        for nominal in NOMINAL_EXITS:
            key = ("own", checkpoint, "entropy", str(nominal))
            if key not in thresholds:
                continue
            fraction = thresholds[key]["languages"]["en"][
                "calibration_exit"]
            fraction_pl = thresholds[key]["languages"]["pl"][
                "calibration_exit"]

            def decide(item, language, fraction=fraction,
                       fraction_pl=fraction_pl):
                value = fraction if language == "en" else fraction_pl
                seed_value = 42 + int(hashlib.sha256(
                    item["panel_id"].encode()).hexdigest()[:8], 16)
                return mask_for_fraction(len(item["r1_nll"]), value,
                                         seed_value)
            candidates.append(evaluate_candidate(
                rows, decide, f"random_{nominal:.2f}", checkpoint,
                "random", "calibration", nominal, {}, cost))
    return candidates


def np_ones(item):
    import numpy as np
    return np.ones(len(item["r1_nll"]), dtype=bool)


def np_zeros(item):
    import numpy as np
    return np.zeros(len(item["r1_nll"]), dtype=bool)


# ---------------------------------------------------------------------------
# Worker


def _write_state(work, state):
    write_json(Path(work) / "worker-state.json", state)


def _heartbeat(work, **values):
    payload = {"ts": time.time(), "utc": utc(), **values}
    payload["rss_bytes"] = __import__("resource").getrusage(
        __import__("resource").RUSAGE_SELF).ru_maxrss
    write_json(Path(work) / "heartbeat.json", payload)


def _routes_to_numpy(routes, layer):
    return routes[(1, layer)]["selected"], routes[(2, layer)]["selected"]


def run_worker(inputs, work, deadline, seed=42):
    import numpy as np
    import torch
    import t0100_eval as t0

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "raw.jsonl", "telemetry.jsonl"):
        (work / name).unlink(missing_ok=True)
    state = {"status": "running", "stage": "identity", "started_utc": utc(),
             "deadline_utc": utc(deadline)}
    _write_state(work, state)
    stop = {"status": "complete", "reason": None}
    try:
        verified = verify_all(inputs)
        identity = verified["identity"]
        checkpoints = verified["checkpoints"]
        index = verified["index"]
        panel = verified["panel"]
        cost = verified["cost"]
        entries = verified["entries"]
        write_json(work / "identity.json", identity)
        write_json(work / "panel.json", panel)
        write_json(work / "cost.json", cost)
        write_json(work / "device.json", {
            "schema": "splot-T0101-device-v1",
            "device": "cpu",
            "torch_version": torch.__version__,
            "mps_attempted": False,
            "reason": "T0100 qualified CPU path reused; no new accelerator "
                      "qualification is required for this CPU screen",
        })
        from t0099_pack import TokenStore
        store = TokenStore(inputs["token_root"])
        panel_check = verify_panel_examples(panel, store, entries)
        write_json(work / "panel-check.json", panel_check)
        split = freeze_split(panel)
        write_json(work / "split.json", split)
        lookup = split_lookup(split)
        state.update(stage="routing")
        _write_state(work, state)
        checkpoint_data = {label: [] for label in ("147m", "100m")}
        parity = []
        oracle = []
        for checkpoint in ("147m", "100m"):
            model = checkpoints[checkpoint]["model"].to("cpu")
            model.eval()
            for record in panel["records"]:
                check_deadline(deadline)
                entry = entries[record["doc_digest"]]
                donor = entries[record["donor_doc_digest"]]
                example = t0.build_example(store, entry, "A", donor)
                if example["label_sha256"] != record["label_sha256"]:
                    raise EvalError("panel label changed during study")
                tensors = t0.example_tensors(example, "cpu")
                with torch.no_grad():
                    joint = t0.joint_forward(model, tensors)
                    one = t0.standalone_forward(model, tensors, 1)
                    final = t0.standalone_forward(model, tensors, 2)
                logits1 = t0.scored_logits(joint, 1).detach().to("cpu")
                logits2 = t0.scored_logits(joint, 2).detach().to("cpu")
                one_logits = t0.scored_logits(one, 1).detach().to("cpu")
                final_logits = t0.scored_logits(final, 2).detach().to("cpu")
                diff1 = float((logits1 - one_logits).abs().max())
                diff2 = float((logits2 - final_logits).abs().max())
                parity.append({"checkpoint": checkpoint,
                               "panel_id": record["panel_id"],
                               "language": record["language"],
                               "max_abs_diff": {"1": diff1, "2": diff2},
                               "tolerance": 1e-5,
                               "pass": diff1 <= 1e-5 and diff2 <= 1e-5})
                routes = routes_from_output(joint, SHAPE_INPUTS)
                oracle.append({"checkpoint": checkpoint,
                               "panel_id": record["panel_id"],
                               "language": record["language"],
                               "pass": True,
                               "shapes": {str(key): {"positions": len(
                                   value["indices"]),
                                   "top2_distinct": True,
                                   "weights_normalized": True}
                                   for key, value in routes.items()}})
                nll1 = t0.nll_float64(logits1, tensors[4]).reshape(-1).numpy()
                nll2 = t0.nll_float64(logits2, tensors[4]).reshape(-1).numpy()
                argmax1 = logits1.argmax(-1).reshape(-1).numpy()
                argmax2 = logits2.argmax(-1).reshape(-1).numpy()
                # Confidence is the vocabulary distribution before R2, not a
                # router distribution: entropy and top-1/top-2 logit margin.
                prediction_probs = torch.softmax(logits1, dim=-1)
                entropy_values = (-(prediction_probs.clamp_min(1e-12)
                                    * prediction_probs.clamp_min(1e-12).log()
                                    ).sum(-1)).reshape(-1).numpy()
                top2 = torch.topk(logits1, 2, dim=-1).values
                margin_values = (top2[..., 0] - top2[..., 1]
                                 ).reshape(-1).numpy()
                metrics = family_routing(
                    routes, nll1, nll2, argmax1, argmax2,
                    example["target_bytes"])
                family = {
                    "checkpoint": checkpoint,
                    "panel_id": record["panel_id"],
                    "language": record["language"],
                    "family_digest": record["family_digest"],
                    "r1_nll": nll1,
                    "r2_nll": nll2,
                    "entropy": entropy_values,
                    "margin": margin_values,
                    "argmax_disagree": (argmax1 != argmax2).astype(int),
                    "bytes": int(example["target_bytes"].sum()),
                    "routes1": {layer: _routes_to_numpy(routes, layer)[0]
                                for layer in range(4)},
                    "routes2": {layer: _routes_to_numpy(routes, layer)[1]
                                for layer in range(4)},
                    "metrics": metrics,
                }
                checkpoint_data[checkpoint].append(family)
                append_jsonl(work / "raw.jsonl", {
                    "checkpoint": checkpoint,
                    "panel_id": record["panel_id"],
                    "language": record["language"],
                    "r1_nll_sum": float(nll1.sum()),
                    "r2_nll_sum": float(nll2.sum()),
                    "bytes": int(example["target_bytes"].sum()),
                    "argmax_disagree": int((argmax1 != argmax2).sum()),
                    "routing": metrics})
                append_jsonl(work / "metrics.jsonl", {
                    "checkpoint": checkpoint,
                    "language": record["language"],
                    "panel_id": record["panel_id"],
                    "r1_nll": float(nll1.sum()),
                    "r2_nll": float(nll2.sum()),
                    "target_bytes": int(example["target_bytes"].sum()),
                    "argmax_disagreement": int((argmax1 != argmax2).sum()),
                    "parity_max": max(diff1, diff2),
                })
                _heartbeat(work, stage="routing", checkpoint=checkpoint,
                           panel_id=record["panel_id"],
                           progress=len(checkpoint_data["147m"])
                           + len(checkpoint_data["100m"]))
                del joint, one, final, routes
        write_json(work / "parity.json", {
            "schema": "splot-T0101-parity-v1", "checks": parity,
            "all_pass": all(item["pass"] for item in parity),
            "tolerance": 1e-5, "created_utc": utc()})
        write_json(work / "routing-oracle.json", {
            "schema": "splot-T0101-routing-oracle-v1", "checks": oracle,
            "all_pass": all(item["pass"] for item in oracle),
            "created_utc": utc()})
        # Routing diversity aggregates.
        routing_summary = {"schema": "splot-T0101-routing-v1",
                           "checkpoints": {}, "created_utc": utc()}
        for checkpoint, families in checkpoint_data.items():
            per_language = {}
            for language in ("en", "pl"):
                selected = [item for item in families
                            if item["language"] == language]
                layers = {}
                for layer in range(4):
                    overlap = {"0": 0, "1": 0, "2": 0}
                    deltas = {"0": [], "1": [], "2": []}
                    for item in selected:
                        block = item["metrics"]["layer_metrics"][str(layer)]
                        for key in overlap:
                            overlap[key] += block["overlap_counts"][key]
                            if block["nll_delta_by_overlap"][key]["targets"]:
                                deltas[key].append(
                                    block["nll_delta_by_overlap"][key][
                                        "nll_delta_mean"])
                    layers[str(layer)] = {
                        "overlap_counts": overlap,
                        "overlap_fraction": {
                            key: overlap[key] / max(1, sum(overlap.values()))
                            for key in overlap},
                        "nll_delta_by_overlap": {
                            key: (float(np.mean(values))
                                  if values else None)
                            for key, values in deltas.items()},
                        "top1_weight_pass1": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "top1_weight_pass1"] for item in selected])),
                        "top1_weight_pass2": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "top1_weight_pass2"] for item in selected])),
                        "weight_gap_pass1": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "weight_gap_pass1"] for item in selected])),
                        "weight_gap_pass2": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "weight_gap_pass2"] for item in selected])),
                        "margin_pass1": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "margin_pass1"] for item in selected])),
                        "margin_pass2": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "margin_pass2"] for item in selected])),
                        "mean_entropy_pass1": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "entropy_pass1"] for item in selected])),
                        "mean_entropy_pass2": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "entropy_pass2"] for item in selected])),
                        "load_pass1": np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "load_pass1"] for item in selected], axis=0
                            ).tolist(),
                        "load_pass2": np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "load_pass2"] for item in selected], axis=0
                            ).tolist(),
                        "utilization_pass1": np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "utilization_pass1"] for item in selected],
                            axis=0).tolist(),
                        "utilization_pass2": np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "utilization_pass2"] for item in selected],
                            axis=0).tolist(),
                        "jaccard_mean": float(np.mean([
                            (item["metrics"]["layer_metrics"][str(layer)][
                                "jaccard_mean"]) for item in selected])),
                        "nll_delta_jaccard_r": float(np.mean([
                            item["metrics"]["layer_metrics"][str(layer)][
                                "nll_delta_jaccard_r"] for item in selected])),
                    }
                per_language[language] = layers
            routing_summary["checkpoints"][checkpoint] = per_language
        write_json(work / "routing.json", routing_summary)
        shuffled = {
            "schema": "splot-T0101-shuffled-study-v1",
            "checkpoints": {
                checkpoint: shuffled_reference(checkpoint_data[checkpoint])
                for checkpoint in ("147m", "100m")},
            "created_utc": utc(),
        }
        write_json(work / "shuffled.json", shuffled)
        # Confidence thresholds and selective candidates.
        thresholds = {}
        for checkpoint in ("147m", "100m"):
            rows = checkpoint_data[checkpoint]
            for language in ("en", "pl"):
                calibration = [item for item in rows
                               if item["language"] == language
                               and lookup[item["panel_id"]][1]
                               == "calibration"]
                for signal in ("entropy", "margin"):
                    values = np.concatenate([
                        item["entropy"] if signal == "entropy"
                        else item["margin"] for item in calibration])
                    for nominal in NOMINAL_EXITS:
                        result = choose_threshold(
                            values, nominal, signal == "margin")
                        # Each checkpoint's own calibration threshold.
                        key = ("own", checkpoint, signal, str(nominal))
                        thresholds.setdefault(key, {
                            "source": "own", "checkpoint": checkpoint,
                            "signal": signal, "nominal": nominal,
                            "languages": {}})
                        thresholds[key]["languages"][language] = result
                        # Primary 147M calibration; applied to both.
                        if checkpoint == "147m":
                            key = ("147m", "147m", signal, str(nominal))
                            thresholds.setdefault(key, {
                                "source": "147m",
                                "checkpoint": "147m",
                                "signal": signal, "nominal": nominal,
                                "languages": {}})
                            thresholds[key]["languages"][language] = result
        # Freeze thresholds before assessment scoring.
        threshold_record = {
            "schema": "splot-T0101-thresholds-v1",
            "thresholds": {"|".join(key): value
                           for key, value in thresholds.items()},
            "created_utc": utc(),
        }
        threshold_record["thresholds_sha256"] = digest(threshold_record)
        write_json(work / "thresholds.json", threshold_record)
        candidates = build_selective(checkpoint_data["147m"]
                                     + checkpoint_data["100m"], thresholds,
                                     cost, lookup)
        selective = {
            "schema": "splot-T0101-selective-v1",
            "split_sha256": split["split_sha256"],
            "thresholds_sha256": threshold_record["thresholds_sha256"],
            "candidates": candidates,
            "gate_any": any(item["gate"]["pass"] for item in candidates),
            "created_utc": utc(),
        }
        write_json(work / "selective.json", selective)
        # Cost model is embedded in candidates; correlation is in routing.
        state.update(stage="complete")
        _write_state(work, state)
        stop = {"status": "complete", "reason": None,
                "finished_utc": utc()}
    except StopWork as exc:
        stop = {"status": "blocked", "reason": exc.reason,
                "finished_utc": utc()}
        state.update(status="blocked", reason=exc.reason)
        _write_state(work, state)
    except Exception as exc:
        stop = {"status": "failed", "reason": type(exc).__name__,
                "detail": sanitize(str(exc), work),
                "finished_utc": utc()}
        state.update(status="failed", reason=type(exc).__name__)
        _write_state(work, state)
        raise
    finally:
        write_json(work / "stop.json", stop)
    return stop


# ---------------------------------------------------------------------------
# Supervisor


def memory_level():
    try:
        return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"],
                                  capture_output=True, text=True,
                                  check=True).stdout.strip())
    except Exception:
        return None


def swap_used_bytes():
    try:
        text = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                              capture_output=True, text=True,
                              check=True).stdout
        match = __import__("re").search(r"used\s*=\s*([0-9.]+)([MG])", text)
        if not match:
            return None
        return int(float(match.group(1))
                   * (1024**2 if match.group(2) == "M" else 1024**3))
    except Exception:
        return None


def sample_host(child=None, baseline_swap=None):
    free = None
    try:
        import shutil
        free = int(shutil.disk_usage(ROOT).free)
    except Exception:
        pass
    return {
        "ts": time.time(), "utc": utc(),
        "memory_level": memory_level(),
        "swap_used_bytes": swap_used_bytes(),
        "swap_baseline_bytes": baseline_swap,
        "disk_free_bytes": free,
        "child_rss_bytes": _child_rss(child) if child else None,
    }


def _child_rss(pid):
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip()) * 1024
    except Exception:
        return None


def resource_failure(sample):
    if sample.get("memory_level") is None:
        return "missing_telemetry"
    if sample["memory_level"] < MIN_MEMORY_LEVEL:
        return "memory_headroom"
    rss = sample.get("child_rss_bytes")
    if rss is not None and rss > CAP_RSS:
        return "rss_cap"
    mps = sample.get("mps_driver_bytes")
    if mps is not None and mps > CAP_MPS:
        return "mps_cap"
    free = sample.get("disk_free_bytes")
    if free is not None and free < MIN_DISK:
        return "disk"
    swap = sample.get("swap_used_bytes")
    baseline = sample.get("swap_baseline_bytes")
    if swap is not None and baseline is not None \
            and swap > baseline + MAX_SWAP_GROWTH:
        return "swap_growth"
    return None


def _terminate_group(process, grace=15.0):
    if process.poll() is not None:
        return {"already_exited": True, "exit_code": process.returncode}
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return {"already_exited": True, "exit_code": process.returncode}
    deadline = time.time() + grace
    while time.time() < deadline and process.poll() is None:
        time.sleep(0.2)
    forced = False
    if process.poll() is None:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        forced = True
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    orphan = False
    try:
        os.kill(process.pid, 0)
        orphan = process.poll() is None
    except OSError:
        pass
    return {"already_exited": False, "forced_kill": forced,
            "exit_code": process.returncode, "orphan": orphan}


def supervise(inputs, work, deadline, seed=42):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "telemetry.jsonl").unlink(missing_ok=True)
    baseline = swap_used_bytes()
    start = sample_host(None, baseline)
    start["phase"] = "pre_spawn"
    append_jsonl(work / "telemetry.jsonl", start)
    if resource_failure(start):
        write_json(work / "supervisor.json", {
            "status": "blocked", "reason": "pre_spawn_resource_gate",
            "sample": start})
        return {"status": "blocked", "reason": "pre_spawn_resource_gate"}
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--inputs", str(inputs), "--work", str(work),
               "--deadline", str(deadline), "--seed", str(seed)]
    log = (work / "worker.log").open("w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=str(ROOT), env=env,
                               stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    log.close()
    stopped = None
    samples = 0
    last_heartbeat = time.time()
    try:
        while process.poll() is None:
            if time.time() >= deadline:
                stopped = "deadline"
                break
            heartbeat = None
            path = work / "heartbeat.json"
            if path.is_file():
                try:
                    heartbeat = read_json(path)
                    last_heartbeat = time.time()
                except Exception:
                    pass
            sample = sample_host(process.pid, baseline)
            sample["phase"] = "running"
            if heartbeat:
                sample["mps_driver_bytes"] = heartbeat.get("mps_driver_bytes")
                sample["heartbeat_stage"] = heartbeat.get("stage")
                sample["heartbeat_progress"] = heartbeat.get("progress")
            sample["elapsed_s"] = time.time() - start["ts"]
            append_jsonl(work / "telemetry.jsonl", sample)
            samples += 1
            reason = resource_failure(sample)
            if reason:
                stopped = reason
                break
            if time.time() - last_heartbeat > HEARTBEAT_TIMEOUT:
                stopped = "stale_heartbeat"
                break
            time.sleep(min(SAMPLE_INTERVAL,
                           max(0.2, deadline - time.time())))
    finally:
        termination = None
        if stopped is not None:
            termination = _terminate_group(process)
        else:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                termination = _terminate_group(process)
        append_jsonl(work / "telemetry.jsonl",
                     sample_host(None, baseline) | {"phase": "final"})
        stop_path = work / "stop.json"
        stop = read_json(stop_path) if stop_path.is_file() else {
            "status": "unknown", "reason": None}
        telemetry = read_jsonl(work / "telemetry.jsonl")
        supervisor = {
            "schema": "splot-T0101-supervisor-v1",
            "status": "complete" if stop.get("status") == "complete"
                      and stopped is None else "blocked",
            "stop_reason": stopped or stop.get("reason"),
            "worker_stop": stop,
            "samples": samples,
            "min_memory_level": min(
                (row.get("memory_level") for row in telemetry
                 if row.get("memory_level") is not None), default=None),
            "max_swap_used_bytes": max(
                (row.get("swap_used_bytes") or 0 for row in telemetry),
                default=0),
            "max_child_rss_bytes": max(
                (row.get("child_rss_bytes") or 0 for row in telemetry),
                default=0),
            "max_mps_driver_bytes": max(
                (row.get("mps_driver_bytes") or 0 for row in telemetry),
                default=0),
            "min_disk_free_bytes": min(
                (row.get("disk_free_bytes") or MIN_DISK for row in telemetry),
                default=None),
            "termination": termination,
            "deadline": deadline, "deadline_utc": utc(deadline),
            "finished_utc": utc(),
        }
        write_json(work / "supervisor.json", supervisor)
    return supervisor


# ---------------------------------------------------------------------------
# Main


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                            text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=os.environ.get("T0101_INPUTS"))
    parser.add_argument("--work", default=os.environ.get("T0101_WORK"))
    parser.add_argument("--deadline", type=float,
                        default=(float(os.environ["T0101_DEADLINE"])
                                 if os.environ.get("T0101_DEADLINE") else None))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--ci-summary", default=None)
    args = parser.parse_args(argv)
    if args.assemble:
        import t0101_study as study
        print(json.dumps(study.assemble(
            args.work, EVIDENCE, source_commit=_git("rev-parse", "HEAD"),
            task_commit=_git("rev-parse", "4e2373637fc2f1825cec15473230c0bd795ff4f3"),
            ci_summary=args.ci_summary), indent=1))
        return 0
    if args.worker:
        stop = run_worker(load_inputs(args.inputs), args.work,
                          float(args.deadline), seed=args.seed)
        print(json.dumps(stop, sort_keys=True))
        return 0 if stop.get("status") == "complete" else 3
    for value, name in ((args.inputs, "--inputs"), (args.work, "--work"),
                        (args.deadline, "--deadline")):
        if value in (None, ""):
            raise SystemExit(f"missing {name}")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    run = {"schema": "splot-T0101-run-v1", "task": TASK, "attempt": ATTEMPT,
           "started_utc": utc(), "deadline_utc": utc(float(args.deadline)),
           "deadline_unix": float(args.deadline),
           "source_commit": _git("rev-parse", "HEAD"),
           "task_commit": _git("rev-parse",
                               "4e2373637fc2f1825cec15473230c0bd795ff4f3"),
           "seed": args.seed,
           "inputs": str(args.inputs), "work": str(work),
           "platform": __import__("platform").platform()}
    write_json(work / "run.json", run)
    supervisor = supervise(args.inputs, args.work, float(args.deadline),
                           args.seed)
    try:
        import t0101_study as study
        assembly = study.assemble(args.work, EVIDENCE,
                                  source_commit=run["source_commit"],
                                  task_commit=run["task_commit"])
    except Exception as exc:
        assembly = {"assembled": False, "error": sanitize(str(exc), work)}
    print(json.dumps({"supervisor": supervisor, "assembly": assembly},
                     indent=1, sort_keys=True))
    return 0 if supervisor.get("status") == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
