"""T0090/011 all-milestone capability guard and frozen diagnostics.

The original capability wording is not restricted to the final checkpoint, so
this confirmation applies the dev-case-loss/new-failure-class/long-probe guard
at 25M, 50M and 100M for every seed, and separately reports the final-only
outcome for comparability.  Content-only, EOS-only and candidate-length
readouts are diagnostic only; the primary correctness definition is unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

MILESTONES = ("025M", "050M", "100M")
LONG_MARGIN = 0.02


def _rows(private_root, seed, arm, milestone):
    path = (Path(private_root) / f"seed-{seed}" / arm
            / f"capability-{arm}-{milestone}.json")
    if not path.is_file():
        return None
    value = common.load(path)
    return value if isinstance(value, dict) else None


def _winner(row, variant):
    candidates = row.get("candidate_scores") or []
    if not candidates:
        return row.get("predicted_choice_id")
    if variant == "content_only":
        def value(candidate):
            return float(candidate["content_sum_logprob"])
    elif variant == "eos_only":
        def value(candidate):
            return float(candidate["eos_logprob"])
    elif variant == "length_normalized":
        def value(candidate):
            return (float(candidate["content_sum_logprob"])
                    + float(candidate["eos_logprob"])) / max(
                        1, int(candidate["target_count_including_eos"]))
    else:
        raise ValueError(variant)
    return min(sorted(candidates, key=lambda item: item["choice_id"]),
               key=lambda item: (-value(item), item["choice_id"]))[
                   "choice_id"]


def _diagnostics(dev_rows):
    output = {
        "content_only": {"correct": 0, "changed_winner": 0, "cases": 0},
        "eos_only": {"correct": 0, "changed_winner": 0, "cases": 0},
        "length_normalized": {"correct": 0, "changed_winner": 0,
                              "cases": 0},
        "candidate_length": {
            "buckets": {},
            "mean_answer_bytes_correct": None,
            "mean_answer_bytes_wrong": None,
        },
    }
    correct_bytes = []
    wrong_bytes = []
    for row in dev_rows:
        answer = row.get("answer_choice_id")
        primary = row.get("predicted_choice_id")
        output["content_only"]["cases"] += 1
        for variant in ("content_only", "eos_only", "length_normalized"):
            winner = _winner(row, variant)
            output[variant]["correct"] += int(winner == answer)
            output[variant]["changed_winner"] += int(winner != primary)
        length = int(row.get("answer_content_bytes") or 0)
        bucket = "<=8" if length <= 8 else "9-16" if length <= 16 else ">=17"
        entry = output["candidate_length"]["buckets"].setdefault(
            bucket, {"cases": 0, "correct": 0})
        entry["cases"] += 1
        entry["correct"] += int(bool(row.get("correct")))
        if row.get("correct"):
            correct_bytes.append(length)
        else:
            wrong_bytes.append(length)
    for entry in output["candidate_length"]["buckets"].values():
        entry["accuracy"] = entry["correct"] / entry["cases"]
    if correct_bytes:
        output["candidate_length"]["mean_answer_bytes_correct"] = (
            sum(correct_bytes) / len(correct_bytes))
    if wrong_bytes:
        output["candidate_length"]["mean_answer_bytes_wrong"] = (
            sum(wrong_bytes) / len(wrong_bytes))
    for variant in ("content_only", "eos_only", "length_normalized"):
        output[variant]["accuracy"] = (
            output[variant]["correct"] / output[variant]["cases"]
            if output[variant]["cases"] else None)
    return output


def _cells(rows):
    output = defaultdict(int)
    for row in rows:
        output[(row["task"], row["language"])] += int(
            bool(row.get("correct")))
    return output


def _language_domain(rows):
    by_language = defaultdict(lambda: {"cases": 0, "correct": 0})
    by_task = defaultdict(lambda: {"cases": 0, "correct": 0})
    for row in rows:
        for key, table in ((row["language"], by_language),
                           (row["task"], by_task)):
            table[key]["cases"] += 1
            table[key]["correct"] += int(bool(row.get("correct")))
    for table in (by_language, by_task):
        for entry in table.values():
            entry["accuracy"] = entry["correct"] / entry["cases"]
    return {"by_language": dict(by_language), "by_task": dict(by_task)}


def _transition(left_rows, right_rows):
    left = {row["case_id_sha256"]: row for row in left_rows}
    right = {row["case_id_sha256"]: row for row in right_rows}
    if set(left) != set(right):
        raise common.T0090LearningError("case transition identity mismatch")
    counts = {"correct_to_correct": 0, "correct_to_wrong": 0,
              "wrong_to_correct": 0, "wrong_to_wrong": 0}
    by_task = {}
    for key, first in left.items():
        second = right[key]
        name = ("correct" if first["correct"] else "wrong") + "_to_" + (
            "correct" if second["correct"] else "wrong")
        counts[name] += 1
        cell = by_task.setdefault(first["task"], {
            "correct_to_correct": 0, "correct_to_wrong": 0,
            "wrong_to_correct": 0, "wrong_to_wrong": 0})
        cell[name] += 1
    return {"cases": len(left), "counts": counts, "by_task": by_task}


def _milestone(seed, milestone, private_root, arms_root):
    rows = {arm: _rows(private_root, seed, arm, milestone)
            for arm in common.ARMS}
    if any(value is None for value in rows.values()):
        return {"available": False}
    dev = {arm: rows[arm]["dev"] for arm in common.ARMS}
    held = {arm: rows[arm]["held"] for arm in common.ARMS}
    i0 = {row["case_id_sha256"]: row for row in dev["I0"]}
    m0 = {row["case_id_sha256"]: row for row in dev["M0"]}
    c0 = {row["case_id_sha256"]: row for row in dev["C0"]}
    if set(i0) != set(m0) or set(i0) != set(c0):
        raise common.T0090LearningError("dev case identity mismatch")
    lost = sum(1 for key in i0 if i0[key]["correct"]
               and not m0[key]["correct"])
    gained = sum(1 for key in i0 if not i0[key]["correct"]
                 and m0[key]["correct"])
    cells = {}
    for label, table in (("I0", i0), ("M0", m0), ("C0", c0)):
        for row in table.values():
            cell = cells.setdefault(
                (row["task"], row["language"]),
                {"I0": 0, "M0": 0, "C0": 0})
            cell[label] += int(bool(row["correct"]))
    new_failure = sorted(
        f"{task}/{language}" for (task, language), counts in cells.items()
        if counts["I0"] > 0 and counts["M0"] == 0)
    task_cells = {}
    for (task, language), counts in cells.items():
        task_cells.setdefault(task, {"I0": 0, "M0": 0, "C0": 0})
        for arm in ("I0", "M0", "C0"):
            task_cells[task][arm] += counts[arm]
    task_failure = sorted(
        task for task, counts in task_cells.items()
        if counts["I0"] > 0 and counts["M0"] == 0)
    validation = common.load(
        Path(arms_root) / f"seed-{seed}" / "M0"
        / f"validation-{milestone}.json")
    i0_validation = common.load(
        Path(arms_root) / f"seed-{seed}" / "I0"
        / f"validation-{milestone}.json")
    long_m0 = validation["long_document_probe"]["total"]
    long_i0 = i0_validation["long_document_probe"]["total"]
    long_diff = (long_m0["content_bpb"] - long_i0["content_bpb"]
                 if long_m0 and long_i0 else None)
    diagnostics = {
        arm: _diagnostics(dev[arm]) for arm in common.ARMS}
    held_diagnostics = {
        arm: _diagnostics(held[arm]) for arm in common.ARMS}
    transitions = {
        "dev": {
            "I0_to_M0": _transition(dev["I0"], dev["M0"]),
            "I0_to_C0": _transition(dev["I0"], dev["C0"]),
            "M0_to_C0": _transition(dev["M0"], dev["C0"]),
        },
        "held": {
            "I0_to_M0": _transition(held["I0"], held["M0"]),
            "I0_to_C0": _transition(held["I0"], held["C0"]),
            "M0_to_C0": _transition(held["M0"], held["C0"]),
        },
    }
    passed = (lost <= 1 and not new_failure and not task_failure
              and long_diff is not None and long_diff <= LONG_MARGIN)
    return {
        "available": True,
        "milestone": milestone,
        "dev_cases": len(i0),
        "i0_correct": sum(1 for row in i0.values() if row["correct"]),
        "m0_correct": sum(1 for row in m0.values() if row["correct"]),
        "c0_correct": sum(1 for row in c0.values() if row["correct"]),
        "held_cases": len(held["I0"]),
        "held_i0_correct": sum(1 for row in held["I0"] if row["correct"]),
        "held_m0_correct": sum(1 for row in held["M0"] if row["correct"]),
        "held_c0_correct": sum(1 for row in held["C0"] if row["correct"]),
        "lost_vs_i0": lost,
        "gained_vs_i0": gained,
        "new_failure_cells": new_failure,
        "new_task_failure": task_failure,
        "long_probe_bpb": {
            "I0": long_i0["content_bpb"] if long_i0 else None,
            "M0": long_m0["content_bpb"] if long_m0 else None,
            "M0_minus_I0": long_diff,
            "margin": LONG_MARGIN,
        },
        "gate_passed": passed,
        "transitions": transitions,
        "diagnostics": diagnostics,
        "held_diagnostics": held_diagnostics,
        "language_task": {
            arm: _language_domain(dev[arm]) for arm in common.ARMS},
        "held_language_task": {
            arm: _language_domain(held[arm]) for arm in common.ARMS},
        "retrieval_by_task": {
            task: {
                arm: {
                    "cases": sum(1 for row in dev[arm]
                                 if row["task"] == task),
                    "correct": sum(1 for row in dev[arm]
                                   if row["task"] == task
                                   and row["correct"]),
                } for arm in common.ARMS
            } for task in ("retrieval", "copy_vs_retrieval",
                           "context_distance")},
    }


def run(args):
    study = common.load(args.study)
    seeds = [int(value) for value in study["seeds"]]
    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = {
            milestone: _milestone(
                seed, milestone, args.private_root, args.arms_root)
            for milestone in MILESTONES}
    all_milestone_pass = all(
        per_seed[str(seed)][milestone].get("gate_passed")
        for seed in seeds for milestone in MILESTONES)
    final_only_pass = all(
        per_seed[str(seed)]["100M"].get("gate_passed")
        for seed in seeds)
    result = {
        "schema": "splot-t0090-confirmation-capability-v1",
        "task": "T0090",
        "attempt": "011",
        "seeds": seeds,
        "milestones": list(MILESTONES),
        "per_seed": per_seed,
        "guard_at_all_milestones": True,
        "all_seeds_all_milestones_passed": all_milestone_pass,
        "all_seeds_final_only_passed": final_only_pass,
        "final_only_separately_reported_for_comparability": True,
        "primary_scoring_unchanged": True,
        "diagnostic_readouts": ["content_only", "eos_only",
                                "length_normalized", "candidate_length"],
        "diagnostics_are_secondary_only": True,
        "held_authored_panel_reported_separately": True,
        "sealed_corpus_test": False,
        "capability_generalization_claim": False,
        "limitations": [
            "Twenty-four dev and twenty-four held authored probes are a "
            "small frozen panel, not a general capability claim.",
            "Content-only, EOS-only and length-normalized readouts are "
            "diagnostic and were not used to select the primary score.",
            "The held-authored panel is not the sealed corpus test.",
        ],
    }
    common.write(args.out, result)
    print(json.dumps({
        "all_milestones": {
            str(seed): {
                milestone: {
                    "lost": per_seed[str(seed)][milestone].get(
                        "lost_vs_i0"),
                    "new_failure_cells": per_seed[str(seed)][milestone].get(
                        "new_failure_cells"),
                    "long_diff": per_seed[str(seed)][milestone].get(
                        "long_probe_bpb", {}).get("M0_minus_I0"),
                    "passed": per_seed[str(seed)][milestone].get(
                        "gate_passed"),
                } for milestone in MILESTONES
            } for seed in seeds},
        "all_seeds_all_milestones_passed": all_milestone_pass,
        "all_seeds_final_only_passed": final_only_pass,
    }, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--arms-root", required=True, type=Path)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
