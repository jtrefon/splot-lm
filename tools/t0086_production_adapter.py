"""T0086 production BPE16k + actual SPLOT checkpoint adapter (isolated)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import torch
from tokenizers import Tokenizer

import t0084_capability as cap
import t0084_adapter as adapter
from t0084_adapter import CheckpointAdapter

EXPECTED_TOKENIZER = "4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc"
BOUNDARY = 4
EOS = 2


class ProductionTokenizer:
    """Duck-typed production BPE16k wrapper for the T0084 adapter surface."""

    def __init__(self, path):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if self.sha256 != EXPECTED_TOKENIZER:
            raise ValueError("production tokenizer SHA mismatch")
        self._tokenizer = Tokenizer.from_file(str(self.path))
        self.vocab_size = self._tokenizer.get_vocab_size()
        if self.vocab_size != 16384:
            raise ValueError("production tokenizer vocabulary mismatch")
        self.artifact = {"path": str(self.path), "sha256": self.sha256,
                         "vocab_size": self.vocab_size}

    def encode(self, text):
        return list(self._tokenizer.encode(text,
                                           add_special_tokens=False).ids)

    def decode(self, ids):
        return self._tokenizer.decode(list(ids), skip_special_tokens=False)


def _finalize(case, tokenizer):
    case = dict(case)
    prompt = cap.build_prompt(case, tokenizer, include_choices=True)
    free_prompt = cap.build_prompt(case, tokenizer, include_choices=False)
    candidate = cap._candidate_tokens(case, tokenizer)
    if prompt["support_to_query_distance_tokens"] > cap.MAX_SEQUENCE_TOKENS:
        raise ValueError("distance exceeds sequence cap")
    case["tokenization"] = {
        "method": "production_bpe16k_segment_offsets",
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_schema": "splot-t0086-production-bpe16k-v1",
        "max_sequence_tokens": cap.MAX_SEQUENCE_TOKENS,
        "prompt_token_count": len(prompt["input_ids"]),
        "free_prompt_token_count": len(free_prompt["input_ids"]),
        "support_token_span": prompt["support_token_span"],
        "query_token_start": prompt["query_token_start"],
        "support_to_query_distance_tokens": prompt["support_to_query_distance_tokens"],
        "distance_bucket": ("near" if prompt["support_to_query_distance_tokens"] <= 192 else "far"),
        "answer_token_span": {"start": 0, "end": candidate["answer_token_count"]},
        "answer_token_count": candidate["answer_token_count"],
        "answer_byte_count": candidate["answer_byte_count"],
        "choice_token_counts": candidate["choice_token_counts"],
        "segment_rows": prompt["segments"],
        "document_ids": prompt["document_ids"],
        "position_ids": prompt["position_ids"],
        "truncated": False,
        "character_proxy_used": False,
        "prompt_sha256": prompt["prompt_sha256"],
        "free_prompt_sha256": free_prompt["prompt_sha256"],
    }
    case["schema"] = cap.CASE_SCHEMA
    payload = {key: value for key, value in case.items()
               if key not in ("case_id", "content_sha256")}
    digest = cap.sha256_bytes(cap.canonical_bytes(payload))
    case["content_sha256"] = digest
    case["case_id"] = (f"t0086-{case['task']}-{case['language']}-"
                       f"{case['split']}-{case['pair_role']}-"
                       f"{case['family_id'].rsplit('-', 1)[-1]}-{digest[:8]}")
    if len(cap.canonical_bytes(case)) > cap.MAX_CASE_BYTES:
        raise ValueError("case exceeds cap")
    return case


def _patch_specials():
    cap.BOUNDARY_ID = BOUNDARY
    cap.EOS_ID = EOS
    adapter.BOUNDARY_ID = BOUNDARY
    adapter.EOS_ID = EOS
    adapter.bpe.BYTE_OFFSET = 8


def _load_model(config_path, checkpoint_path, device="cpu"):
    config = json.loads(Path(config_path).read_text())
    model, dense, recurrence = adapter._build_model(config)
    payload = torch.load(checkpoint_path, map_location="cpu",
                         weights_only=True)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("checkpoint has no model state")
    identity = payload.get("identity") or {}
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, config, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split", choices=("dev", "held"), default="dev")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output must be empty")
    checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_sha != args.expected_checkpoint_sha256:
        raise ValueError("checkpoint SHA mismatch")
    config = json.loads(args.config.read_text())
    config_sha = hashlib.sha256(json.dumps(
        config, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest()
    if config_sha != args.expected_config_sha256:
        raise ValueError("canonical config SHA mismatch")
    tokenizer = ProductionTokenizer(args.tokenizer)
    _patch_specials()
    cap._finalize_case = _finalize
    cases = cap.generate_cases(tokenizer)
    model, _, identity = _load_model(args.config, args.checkpoint)
    if identity.get("config_sha256") != config_sha:
        raise ValueError("checkpoint/config identity mismatch")
    if identity.get("manifest_sha256") is None:
        raise ValueError("checkpoint manifest identity missing")
    checkpoint_kind = ("trained" if identity.get("config_sha256")
                       and identity.get("manifest_sha256") else
                       "random_weight_fixture")
    engine = CheckpointAdapter(
        model, tokenizer,
        checkpoint_sha256=checkpoint_sha, config_sha256=config_sha,
        source_commit=args.source_commit, split=args.split,
        model_id="T0082-I0-production", loops=2, device="cpu",
        checkpoint_kind=checkpoint_kind,
        checkpoint_bytes=args.checkpoint.stat().st_size)
    selected = [case for case in cases if case["split"] == args.split]
    manifest = {
        "schema": "splot-t0086-production-probes-v1",
        "checkpoint_sha256": checkpoint_sha,
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer.sha256,
        "source_commit": args.source_commit,
        "case_count": len(cases),
        "dev_cases": sum(1 for case in cases if case["split"] == "dev"),
        "held_cases": sum(1 for case in cases if case["split"] == "held"),
        "cases_sha256": hashlib.sha256(json.dumps(
            cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "split_run": args.split,
        "held_frozen_not_run": args.split == "dev",
        "boundary_token_id": BOUNDARY,
        "eos_token_id": EOS,
        "note": "Production BPE16k wrapper; dev diagnostic only, held not scored.",
    }
    (out / "probe-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    report = engine.run_cases(cases, split=args.split)
    report["production_adapter"] = True
    report["probe_manifest_sha256"] = hashlib.sha256(
        (out / "probe-manifest.json").read_bytes()).hexdigest()
    report["checkpoint_kind"] = checkpoint_kind
    (out / "adapter-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "split": args.split, "case_count": report["case_count"],
        "correct": report["correct"], "accuracy": report["accuracy"],
        "checkpoint_kind": checkpoint_kind,
        "parameter_count": report["model"]["parameter_count"],
        "tokenizer_sha256": tokenizer.sha256,
    }, indent=2))


if __name__ == "__main__":
    main()
