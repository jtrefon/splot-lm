"""T0092 production-tokenizer capability probes for S, D and R.

Reuses the frozen T0084 authored task families and the T0086 production BPE16k
adapter surface.  Only aggregates and hashes are published; the authored case
text and token ids stay local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0084_adapter as adapter
import t0084_capability as capability
import t0086_production_adapter as production
import t0092_common as common


def _patched_cases(tokenizer):
    production._patch_specials()
    capability._finalize_case = production._finalize
    cases = capability.generate_cases(tokenizer)
    digest = hashlib.sha256(common.canonical(cases).encode("utf-8")).hexdigest()
    return cases, digest


class _DenseAdapter(adapter.CheckpointAdapter):
    def _forward_logits(self, input_ids, document_ids, position_ids):
        inputs = (
            torch.tensor([input_ids], dtype=torch.long, device=self.device),
            torch.tensor([document_ids], dtype=torch.long, device=self.device),
            torch.tensor([position_ids], dtype=torch.long, device=self.device),
            torch.ones((1, len(input_ids)), dtype=torch.bool,
                       device=self.device),
        )
        adapter._validate_masks(*inputs)
        with torch.no_grad():
            logits, _ = self.model(*inputs)
        if not bool(torch.isfinite(logits).all()):
            raise adapter.AdapterError("dense model produced non-finite logits")
        return logits


def _aggregate(report, cases):
    predictions = report.get("predictions", [])
    by_id = {case["case_id"]: case for case in cases}
    by_cell = {}
    for prediction in predictions:
        case = by_id[prediction["case_id"]]
        key = f"{case['task']}/{case['language']}"
        entry = by_cell.setdefault(key, {"cases": 0, "correct": 0})
        entry["cases"] += 1
        entry["correct"] += int(
            prediction["choice_id"] == case["answer_choice_id"])
    return {
        "schema": "splot-t0092-capability-aggregate-v1",
        "split": report["split"],
        "case_count": report["case_count"],
        "correct": report["correct"],
        "accuracy": report["accuracy"],
        "coverage": report["coverage"],
        "model": report["model"],
        "paired_controls": report["paired_controls"],
        "coverage_by_cell": by_cell,
        "capability_claim": False,
        "learned_capability_claim": False,
        "raw_text_published": False,
        "per_token_values_retained": False,
        "limitations": report["limitations"],
    }


def score_checkpoint(model, config, tokenizer, cases, cases_sha256, *,
                     split, source_commit, checkpoint_sha256,
                     checkpoint_bytes, checkpoint_kind="trained",
                     device="cpu"):
    if split not in ("dev", "held"):
        raise ValueError("only dev/held probes are allowed")
    family = config.get("model_family", "splot")
    loops = 1 if family == "dense-ntp" else 2
    cls = _DenseAdapter if family == "dense-ntp" else adapter.CheckpointAdapter
    engine = cls(
        model, tokenizer,
        checkpoint_sha256=checkpoint_sha256,
        config_sha256=common.config_sha(config),
        source_commit=source_commit, split=split,
        model_id=f"T0092-{family}", loops=loops, device=device,
        checkpoint_kind=checkpoint_kind, checkpoint_bytes=checkpoint_bytes)
    report = engine.run_cases(cases, split=split)
    aggregate = _aggregate(report, cases)
    aggregate["cases_sha256"] = cases_sha256
    aggregate["family"] = family
    aggregate["source_commit"] = source_commit
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split", choices=("dev", "held"), default="dev")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = common.load_config(args.config)
    tokenizer = production.ProductionTokenizer(args.tokenizer)
    cases, cases_sha = _patched_cases(tokenizer)
    model, family, _ = common.build_model(config, args.device)
    state = common.atomic_load(args.checkpoint)
    model.load_state_dict(state["model"])
    report = score_checkpoint(
        model, config, tokenizer, cases, cases_sha, split=args.split,
        source_commit=args.source_commit,
        checkpoint_sha256=common.sha_file(args.checkpoint),
        checkpoint_bytes=args.checkpoint.stat().st_size,
        device=args.device)
    common.write(args.out, report)
    print(json.dumps({key: report[key] for key in (
        "split", "case_count", "correct", "accuracy", "family")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
