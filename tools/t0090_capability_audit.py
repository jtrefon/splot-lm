"""T0090/009 pre-learning capability audit required by C0045 (#85).

This is a diagnostic audit of the already-published T0092/001 S checkpoints at
50M and 100M.  It does not change historical scoring, gates or evidence.

It re-runs the exact frozen production-tokenizer probes with the original
candidate NTP mean (candidate content tokens plus EOS, arithmetic mean) and
*unchanged* choice ordering/tie-break, then decomposes the outcome into:

* candidate-content versus EOS versus length-normalisation effects;
* answer margin and choice-order effects;
* per-task/language/pair-role condition contrasts;
* tokenizer boundary and executable candidate-path checks;
* the exact frozen case identity and checkpoint hashes;
* the frozen source/domain/language mix of each 25M schedule segment.

Case-level outcomes are retained locally only.  Published evidence contains
counts, aggregates and hashes; no authored case text, token ids or per-token
values are published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0084_adapter as adapter
import t0084_capability as fixtures
import t0092_common as common

BOUNDARY = 4
EOS = 2
SCHEMA = "splot-t0090-capability-audit-v1"
PUBLISHED = {
    "S50": {"dev": 14, "held": 17},
    "S100": {"dev": 2, "held": 2},
}
VARIANTS = (
    "mean_content_plus_eos",
    "mean_content_excluding_eos",
    "sum_content_plus_eos",
    "eos_logprob_only",
    "mean_per_utf8_byte",
)


def _sha(value):
    return hashlib.sha256(common.canonical(value).encode("utf-8")).hexdigest()


def _private_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _score_value(score, variant, byte_count):
    tokens = int(score["candidate_token_count"])
    target_count = int(score["target_count_including_eos"])
    content = float(score["content_sum_logprob"])
    eos = float(score["eos_logprob"])
    if variant == "mean_content_plus_eos":
        return (content + eos) / target_count
    if variant == "mean_content_excluding_eos":
        return content / tokens
    if variant == "sum_content_plus_eos":
        return content + eos
    if variant == "eos_logprob_only":
        return eos
    if variant == "mean_per_utf8_byte":
        return (content + eos) / byte_count
    raise ValueError(f"unknown variant: {variant}")


def _winner(scores, variant, texts, answer_by_id):
    def key(choice_id):
        value = _score_value(scores[choice_id], variant,
                             len(texts[choice_id].encode("utf-8")))
        return (-value, choice_id)
    return min(sorted(scores), key=key)


def _case_audit(case, prediction):
    scores = prediction["candidate_scores"]
    answer = case["answer_choice_id"]
    texts = {choice["choice_id"]: choice["text"]
             for choice in case["choices"]}
    foils = [choice_id for choice_id in scores if choice_id != answer]
    result = {"variants": {}, "answer": answer,
              "task": case["task"], "language": case["language"],
              "pair_role": case["pair_role"], "split": case["split"],
              "predicted": prediction["choice_id"],
              "token_counts": {choice_id: int(scores[choice_id]
                                              ["candidate_token_count"])
                               for choice_id in scores},
              "order": {choice_id: index for index, choice_id in
                        enumerate(choice["choice_id"]
                                  for choice in case["choices"])}}
    for variant in VARIANTS:
        winner = _winner(scores, variant, texts, None)
        answer_value = _score_value(
            scores[answer], variant, len(texts[answer].encode("utf-8")))
        best_foil = min(
            sorted(foils),
            key=lambda choice_id: (
                -_score_value(scores[choice_id], variant,
                              len(texts[choice_id].encode("utf-8"))),
                choice_id))
        foil_value = _score_value(
            scores[best_foil], variant,
            len(texts[best_foil].encode("utf-8")))
        result["variants"][variant] = {
            "correct": winner == answer,
            "winner": winner,
            "best_foil": best_foil,
            "answer_value": answer_value,
            "foil_value": foil_value,
            "answer_margin": answer_value - foil_value,
            "tie_at_1e9": abs(answer_value - foil_value) <= 1e-9,
        }
    return result


def _load_s_checkpoints(arms, source_commit):
    model_reports = {}
    specs = (("S50", arms / "S" / "checkpoint-050000000.pt",
              "S/checkpoint-050000000.pt"),
             ("S100", arms / "S" / "checkpoint-100000000.pt",
              "S/checkpoint-100000000.pt"))
    external = common.load(Path(__file__).resolve().parent.parent
                           / "experiments/results/T0092/attempt-001"
                           / "external-artifacts.json")
    published = {row["name"]: row for row in external["artifacts"]}
    config = common.load(Path(__file__).resolve().parent.parent
                         / "experiments/configs/T0092/config-S.json")
    models = {}
    for name, path, published_name in specs:
        if not path.is_file():
            raise FileNotFoundError(f"local checkpoint missing: {name}")
        sha = common.sha_file(path)
        size = path.stat().st_size
        record = published[published_name]
        if sha != record["sha256"] or size != record["bytes"]:
            raise ValueError(f"checkpoint identity mismatch: {name}")
        model, family, _ = common.build_model(config, "cpu")
        payload = common.atomic_load(path)
        model.load_state_dict(payload["model"])
        model.eval()
        model_reports[name] = {
            "checkpoint_name": published_name,
            "checkpoint_sha256": sha,
            "checkpoint_bytes": size,
            "matches_published_t0092_artifact": True,
            "config_sha256": common.config_sha(config),
            "parameters": common.count_parameters(model),
            "family": family,
            "source_commit": source_commit,
        }
        models[name] = (model, config)
    return models, model_reports


def _run_cases(models, cases, cases_sha, source_commit):
    results = {}
    private = {}
    for name, (model, config) in models.items():
        for split in ("dev", "held"):
            selected = [case for case in cases if case["split"] == split]
            engine = adapter.CheckpointAdapter(
                model, ProductionTokenizerSingleton.get(),
                checkpoint_sha256="0" * 64,
                config_sha256=common.config_sha(config),
                source_commit=source_commit, split=split,
                model_id=f"T0092-S-audit-{name}", loops=2, device="cpu",
                checkpoint_kind="trained")
            # The adapter requires a real checkpoint hash only for reporting;
            # the audit records the verified hash separately below.
            engine.checkpoint_sha256 = _checkpoint_sha[name]
            rows = []
            for case in selected:
                prediction = engine.score_case(case)
                rows.append((case["case_id"], _case_audit(case, prediction)))
            correct = sum(1 for _, row in rows if row["predicted"]
                          == row["answer"])
            results.setdefault(name, {})[split] = {
                "case_count": len(rows),
                "correct": correct,
                "accuracy": correct / len(rows),
                "cases_sha256": cases_sha,
                "published_correct": PUBLISHED[name][split],
                "matches_published": correct == PUBLISHED[name][split],
            }
            private[name, split] = rows
    return results, private


class ProductionTokenizerSingleton:
    tokenizer = None

    @classmethod
    def get(cls):
        if cls.tokenizer is None:
            raise RuntimeError("production tokenizer not initialized")
        return cls.tokenizer


_checkpoint_sha = {}


def _aggregate_decomposition(rows, cases_by_id):
    output = {}
    for variant in VARIANTS:
        correct = sum(1 for _, row in rows
                      if row["variants"][variant]["correct"])
        margins = [row["variants"][variant]["answer_margin"]
                   for _, row in rows]
        ties = sum(1 for _, row in rows
                   if row["variants"][variant]["tie_at_1e9"])
        output[variant] = {
            "correct": correct,
            "accuracy": correct / len(rows),
            "mean_answer_margin": math.fsum(margins) / len(margins),
            "min_answer_margin": min(margins),
            "max_answer_margin": max(margins),
            "tie_cases": ties,
        }
    original = "mean_content_plus_eos"
    changed = {
        variant: sum(1 for _, row in rows
                     if row["variants"][variant]["winner"]
                     != row["variants"][original]["winner"])
        for variant in VARIANTS if variant != original
    }
    ordering = {
        "predicted_before_answer": sum(
            1 for _, row in rows
            if row["order"].get(row["predicted"], -1)
            < row["order"].get(row["answer"], -1)),
        "predicted_after_answer": sum(
            1 for _, row in rows
            if row["order"].get(row["predicted"], -1)
            > row["order"].get(row["answer"], -1)),
        "same_position": sum(
            1 for _, row in rows
            if row["predicted"] == row["answer"]),
        "answer_token_length_vs_predicted": {
            "shorter": sum(
                1 for _, row in rows
                if row["token_counts"].get(row["answer"], 0)
                < row["token_counts"].get(row["predicted"], 0)),
            "equal": sum(
                1 for _, row in rows
                if row["token_counts"].get(row["answer"], 0)
                == row["token_counts"].get(row["predicted"], 0)),
            "longer": sum(
                1 for _, row in rows
                if row["token_counts"].get(row["answer"], 0)
                > row["token_counts"].get(row["predicted"], 0)),
        },
    }
    return {"variants": output, "winner_changes_vs_original": changed,
            "ordering": ordering}


def _condition_contrasts(rows, cases_by_id):
    output = {}
    dimensions = ("task", "language", "pair_role")
    for dimension in dimensions:
        cells = defaultdict(list)
        for case_id, row in rows:
            case = cases_by_id[case_id]
            cells[case[dimension]].append(row)
        entry = {}
        for key, values in sorted(cells.items()):
            correct = sum(1 for row in values
                          if row["predicted"] == row["answer"])
            margins = [row["variants"]["mean_content_plus_eos"]
                       ["answer_margin"] for row in values]
            entry[key] = {
                "cases": len(values),
                "correct": correct,
                "accuracy": correct / len(values),
                "mean_answer_margin": math.fsum(margins) / len(margins),
            }
        output[dimension] = entry
    return output


def _transitions(first, second):
    first_by_id = {case_id: row for case_id, row in first}
    second_by_id = {case_id: row for case_id, row in second}
    if set(first_by_id) != set(second_by_id):
        raise ValueError("case identity changed between checkpoints")
    counts = Counter()
    by_task = defaultdict(Counter)
    by_language = defaultdict(Counter)
    for case_id, row50 in first_by_id.items():
        row100 = second_by_id[case_id]
        correct50 = row50["predicted"] == row50["answer"]
        correct100 = row100["predicted"] == row100["answer"]
        key = ("correct" if correct50 else "wrong") + "_to_" + (
            "correct" if correct100 else "wrong")
        counts[key] += 1
        by_task[row50["task"]][key] += 1
        by_language[row50["language"]][key] += 1
    return {
        "cases": len(first_by_id),
        "counts": dict(sorted(counts.items())),
        "by_task": {task: dict(sorted(values.items()))
                    for task, values in sorted(by_task.items())},
        "by_language": {language: dict(sorted(values.items()))
                        for language, values in sorted(by_language.items())},
    }


def _tokenizer_boundary(cases, tokenizer):
    checks = Counter()
    max_prompt = 0
    max_candidate = 0
    max_total = 0
    for case in cases:
        prompt = fixtures.build_prompt(case, tokenizer, include_choices=True)
        max_prompt = max(max_prompt, len(prompt["input_ids"]))
        answer_text = None
        matches = []
        for choice in case["choices"]:
            expected = tokenizer.encode(choice["text"])
            checks["candidate_nonempty"] += int(bool(expected))
            checks["candidate_no_reserved"] += int(
                all(token >= 8 for token in expected))
            checks["candidate_within_vocab"] += int(
                all(token < tokenizer.vocab_size for token in expected))
            checks["decode_encode_roundtrip"] += int(
                tokenizer.encode(tokenizer.decode(expected)) == expected)
            max_candidate = max(max_candidate, len(expected))
            case_total = len(prompt["input_ids"]) + 1 + len(expected)
            max_total = max(max_total, case_total)
            if (fixtures.normalize_answer(choice["text"])
                    == fixtures.normalize_answer(case["answer_text"])):
                matches.append(choice["choice_id"])
                answer_text = choice["text"]
        checks["answer_choice_present"] += int(len(matches) == 1)
        checks["answer_choice_unique"] += int(len(set(matches)) == 1)
        checks["answer_text_resolved"] += int(answer_text is not None)
        checks["answer_choice_id_matches"] += int(
            matches == [case["answer_choice_id"]])
        checks["boundary_within_cap"] += int(case_total <= 512)
    per_case = {"answer_choice_present", "answer_choice_unique",
                "answer_text_resolved", "answer_choice_id_matches",
                "boundary_within_cap"}
    expected = {key: (len(cases) if key in per_case else 4 * len(cases))
                for key in checks}
    return {
        "cases": len(cases),
        "boundary_token_id": BOUNDARY,
        "eos_token_id": EOS,
        "checks": dict(sorted(checks.items())),
        "expected": dict(sorted(expected.items())),
        "all_checks_pass": all(checks[key] == expected[key]
                               for key in checks),
        "max_prompt_tokens": max_prompt,
        "max_candidate_tokens": max_candidate,
        "max_prompt_plus_boundary_plus_candidate": max_total,
        "sequence_cap": 512,
    }


def _source_domain_mix(plan_path, bins=4):
    plan = common.load(plan_path)
    if plan.get("plan_sha256") != common.PLAN:
        raise ValueError("plan identity mismatch")
    total = int(plan["summary"]["content_tokens"])
    if total % bins:
        raise ValueError("token total is not divisible by bins")
    width = total // bins
    output = [{"start": index * width, "end": (index + 1) * width,
               "tokens": 0, "by_source": Counter(), "by_domain": Counter(),
               "by_language": Counter(), "blocks": 0}
              for index in range(bins)]
    cumulative = 0
    segment_count = 0
    mismatches = 0
    for block in plan["blocks"]:
        block_tokens = int(block["tokens"])
        segment_tokens = sum(int(segment["take_tokens"])
                             for segment in block["segments"])
        if block_tokens != segment_tokens:
            mismatches += 1
        for segment in block["segments"]:
            take = int(segment["take_tokens"])
            start = cumulative
            stop = cumulative + take
            for entry in output:
                overlap = max(0, min(stop, entry["end"])
                              - max(start, entry["start"]))
                if overlap:
                    entry["tokens"] += overlap
                    entry["by_source"][segment["source_id"]] += overlap
                    entry["by_domain"][segment["domain"]] += overlap
                    entry["by_language"][segment["language"]] += overlap
            cumulative = stop
            segment_count += 1
        selected = [entry for entry in output
                    if entry["start"] <= cumulative - 1 < entry["end"]]
        if selected:
            selected[0]["blocks"] += 1
    if cumulative != total:
        raise ValueError(f"plan token total mismatch: {cumulative} != {total}")
    rendered = []
    for entry in output:
        rendered.append({
            "start": entry["start"],
            "end": entry["end"],
            "tokens": entry["tokens"],
            "blocks": entry["blocks"],
            "by_source": dict(sorted(entry["by_source"].items())),
            "by_domain": dict(sorted(entry["by_domain"].items())),
            "by_language": dict(sorted(entry["by_language"].items())),
            "top_source_share": max(entry["by_source"].values())
            / entry["tokens"] if entry["tokens"] else None,
        })
    return {
        "method": "frozen ordered plan take_tokens apportioned at exact 25M "
                  "token boundaries",
        "plan_sha256": plan["plan_sha256"],
        "ordered_block_sha256": plan["ordered_block_sha256"],
        "total_tokens": total,
        "segments": segment_count,
        "block_token_mismatches": mismatches,
        "bins": rendered,
    }


def run(args):
    started = time.time()
    root = Path(__file__).resolve().parent.parent
    import t0092_capability as capability
    import t0086_production_adapter as production
    tokenizer = production.ProductionTokenizer(args.tokenizer)
    ProductionTokenizerSingleton.tokenizer = tokenizer
    cases, cases_sha = capability._patched_cases(tokenizer)
    if cases_sha != "4eab30bb6d5a17edb7d54b15d21079e46d6bdf102b44653345df087caab58758":
        raise ValueError("frozen capability case identity mismatch")
    if len(cases) != 48:
        raise ValueError("unexpected frozen capability case count")
    cases_by_id = {case["case_id"]: case for case in cases}
    if len(cases_by_id) != len(cases):
        raise ValueError("duplicate capability case id")
    models, checkpoint_reports = _load_s_checkpoints(Path(args.arms),
                                                     args.source_commit)
    for name, (_, config) in models.items():
        _checkpoint_sha[name] = checkpoint_reports[name]["checkpoint_sha256"]
    results, private = _run_cases(models, cases, cases_sha,
                                  args.source_commit)
    decomposition = {}
    contrasts = {}
    for name in ("S50", "S100"):
        decomposition[name] = {}
        contrasts[name] = {}
        for split in ("dev", "held"):
            rows = private[name, split]
            decomposition[name][split] = _aggregate_decomposition(
                rows, cases_by_id)
            contrasts[name][split] = _condition_contrasts(rows, cases_by_id)
    transitions = {
        split: _transitions(private["S50", split], private["S100", split])
        for split in ("dev", "held")
    }
    boundary = _tokenizer_boundary(cases, tokenizer)
    mix = _source_domain_mix(args.plan)
    private_rows = {
        f"{name}/{split}": [
            {"case_id_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
             "task": cases_by_id[case_id]["task"],
             "language": cases_by_id[case_id]["language"],
             "pair_role": cases_by_id[case_id]["pair_role"],
             "answer": row["answer"],
             "predicted": row["predicted"],
             "variants": row["variants"]}
            for case_id, row in rows]
        for (name, split), rows in private.items()
    }
    private_payload = {
        "schema": SCHEMA + "-private-case-detail",
        "cases_sha256": cases_sha,
        "rows": private_rows,
    }
    if args.private_out:
        out = Path(args.private_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(private_payload, indent=2, sort_keys=True,
                                  allow_nan=False) + "\n", encoding="utf-8")
        private_sha = common.sha_file(out)
        private_bytes = out.stat().st_size
        private_rows_count = sum(len(value) for value in private_rows.values())
    else:
        private_sha = _private_sha(private_payload)
        private_bytes = len(json.dumps(private_payload, sort_keys=True,
                                       separators=(",", ":"),
                                       ensure_ascii=False).encode("utf-8"))
        private_rows_count = sum(len(value) for value in private_rows.values())
    report = {
        "schema": SCHEMA,
        "task": "T0090",
        "attempt": "009",
        "purpose": "pre-learning audit required by C0045 (#85)",
        "source_commit": args.source_commit,
        "task_commit": args.task_commit,
        "created_unix": started,
        "checkpoint_identity": checkpoint_reports,
        "case_identity": {
            "cases_sha256": cases_sha,
            "case_count": len(cases),
            "dev_cases": sum(1 for case in cases if case["split"] == "dev"),
            "held_cases": sum(1 for case in cases if case["split"] == "held"),
            "unique_case_ids": len(cases_by_id),
            "tokenizer_sha256": tokenizer.sha256,
            "boundary_token_id": BOUNDARY,
            "eos_token_id": EOS,
            "frozen_t0092_identity_preserved": True,
        },
        "original_scoring": {
            "unchanged": True,
            "normalization": "arithmetic mean over candidate content tokens "
                             "plus EOS",
            "tie_break": "choice-id ascending after log-probability sort",
            "results": results,
            "all_match_published_t0092": all(
                results[name][split]["matches_published"]
                for name in results for split in results[name]),
        },
        "decomposition": decomposition,
        "case_transitions_50m_to_100m": transitions,
        "condition_contrasts": contrasts,
        "tokenizer_boundary": boundary,
        "source_domain_mix_per_25m": mix,
        "private_case_detail": {
            "rows": private_rows_count,
            "sha256": private_sha,
            "bytes": private_bytes,
            "published": False,
            "contains_no_case_text_or_token_ids": True,
            "local_only": True,
        },
        "readout": {
            "s50_correct_dev": results["S50"]["dev"]["correct"],
            "s50_correct_held": results["S50"]["held"]["correct"],
            "s100_correct_dev": results["S100"]["dev"]["correct"],
            "s100_correct_held": results["S100"]["held"]["correct"],
            "retrieval_decline_preserved_not_causal": True,
        },
        "limitations": [
            "Diagnostic audit only; the frozen T0092 metrics and gates are "
            "unchanged.",
            "Case-level outcomes are retained locally to avoid publishing "
            "authored probe detail; only aggregates and hashes are published.",
            "This audit does not establish a cause for the 50M-to-100M "
            "capability decline or a new capability gate.",
            "Source/domain mix is computed from the frozen plan's exact "
            "take_tokens, not from re-materialised shard bytes.",
        ],
    }
    common.write(args.out, report)
    print(json.dumps({key: report[key] for key in (
        "readout", "original_scoring", "tokenizer_boundary")}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", required=True, type=Path,
                        help="local T0092/001 arms directory")
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private-out", type=Path)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
