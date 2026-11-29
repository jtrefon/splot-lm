"""Evaluation-only recovery for a real-stream checkpoint (no optimizer steps).

Used when post-training validation fails after all updates are durably written.
It loads the authoritative checkpoint, re-verifies the stream identity and
provenance, and computes bounded validation metrics without touching the
optimizer or the training data ordering.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from experiment import digest, parameter_digest
from pilot_stream_real import evaluate_bounded, summary_from_bounded, verify_provenance
from pilot_stream_training import StreamTrainingAdapter
from splot import DenseConfig, RecurrentConfig, SPLOTLM


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer-artifact", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--provenance-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-training-commit", required=True)
    parser.add_argument("--expected-artifact-sha256", required=True)
    args = parser.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise SystemExit("PYTORCH_ENABLE_MPS_FALLBACK=0 is required")
    if args.device == "mps" and not (torch.backends.mps.is_built()
                                     and torch.backends.mps.is_available()):
        raise SystemExit("MPS is unavailable; no silent CPU fallback")
    checkpoint_sha = sha(args.checkpoint)
    if checkpoint_sha != args.expected_checkpoint_sha256.lower():
        raise SystemExit("checkpoint SHA-256 does not match the expected pin")
    if len(args.expected_training_commit) != 40:
        raise SystemExit("expected training commit must be a 40-character SHA")
    config = json.loads(args.config.read_text())
    training = config["training"]
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    adapter = StreamTrainingAdapter.open(
        args.dataset_root, args.manifest_sha256,
        tokenizer_artifact=args.tokenizer_artifact,
        expected_vocab=dense.vocab_size)
    binding = adapter.identity.tokenizer_binding
    provenance = verify_provenance(
        args.provenance, args.provenance_sha256, adapter.loaded,
        {"matches_dataset": binding.matches_dataset,
         "artifact_sha256": binding.artifact_sha256,
         "table_sha256": binding.table_sha256})
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    identity = state["identity"]
    stream = identity["stream"]
    if identity.get("config_sha256") != digest(config):
        raise SystemExit("checkpoint config digest does not match the supplied config")
    if identity["commit"] != args.expected_training_commit:
        raise SystemExit("checkpoint training commit does not match the expected pin")
    if binding.artifact_sha256 != args.expected_artifact_sha256.lower():
        raise SystemExit("tokenizer artifact SHA does not match the expected pin")
    if stream["dataset_manifest_sha256"] != args.manifest_sha256:
        raise SystemExit("checkpoint manifest does not match the dataset")
    if stream["provenance"]["sha256"] != args.provenance_sha256:
        raise SystemExit("checkpoint provenance does not match")
    if stream["tokenizer_binding"]["artifact_sha256"] != binding.artifact_sha256:
        raise SystemExit("checkpoint tokenizer does not match")
    model = SPLOTLM(recurrence, expert_intermediate=config["expert_intermediate"])
    model.load_state_dict(state["model"])
    model = model.to(args.device)
    predict = lambda m, x: m(*x, loops=training["loops"]).logits[training["loops"]]
    evaluation = evaluate_bounded(
        model, adapter, "validation", predict, batch_size=training["batch_size"],
        seed=training["seed"], device=args.device, autocast_dtype=None)
    result = {
        "schema": "splot-T0044-checkpoint-eval-v1",
        "training_steps_completed": len(state["history"]),
        "optimizer_steps_in_recovery": 0,
        "training_source_commit": identity["commit"],
        "checkpoint": {"sha256": checkpoint_sha,
                       "bytes": args.checkpoint.stat().st_size},
        "manifest_sha256": args.manifest_sha256,
        "provenance_sha256": provenance["sha256"],
        "model_initial_sha256": stream["model_initial_sha256"],
        "model_final_sha256": parameter_digest(model),
        "device": args.device,
        "precision": training["precision"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "optimizer_name": stream.get("optimizer_name"),
        "optimizer_plan_sha256": stream.get("optimizer_plan_sha256"),
        "checkpoint_interval": identity.get("checkpoint_interval"),
        "checkpoint_writes_derived": [
            step for step in range(1, len(state["history"]) + 1)
            if step % identity.get("checkpoint_interval", 1) == 0
            or step == len(state["history"])],
        "history": state["history"],
        "validation": summary_from_bounded(evaluation),
        "aggregate": evaluation["aggregate"],
        "by_family": evaluation["by_family"],
        "oracle": evaluation["oracle"],
        "target_order_sha256": evaluation["target_order_sha256"],
        "per_target_nll_retained": evaluation["per_target_nll_retained"],
        "test_evaluated": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps({"steps": result["training_steps_completed"],
                      "validation": result["validation"],
                      "oracle": result["oracle"]}, indent=2))


if __name__ == "__main__":
    main()
