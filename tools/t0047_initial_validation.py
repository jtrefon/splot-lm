"""CUDA-capable initial-model validation for a frozen real-stream arm.

Evaluation only; no optimizer, no training and no source-model edits. This is a
small T0047 orchestration wrapper around the existing bounded real-stream
validator.
"""
import argparse
import json
from pathlib import Path

import torch

from experiment import parameter_digest, seed_all
from pilot_stream_real import evaluate_bounded, summary_from_bounded, verify_provenance
from pilot_stream_training import StreamTrainingAdapter
from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer-artifact", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--provenance-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    training = config["training"]
    dense = DenseConfig(**config["dense"])
    adapter = StreamTrainingAdapter.open(
        args.dataset_root, args.manifest_sha256,
        tokenizer_artifact=args.tokenizer_artifact, expected_vocab=dense.vocab_size)
    binding = adapter.identity.tokenizer_binding
    provenance = verify_provenance(
        args.provenance, args.provenance_sha256, adapter.loaded,
        {"matches_dataset": binding.matches_dataset,
         "artifact_sha256": binding.artifact_sha256,
         "table_sha256": binding.table_sha256})
    seed_all(training["seed"])
    family = config.get("model_family", "splot")
    if family == "dense-ntp":
        model = DenseLM(dense).to(args.device)
        predict = lambda m, x: m(*x)[0]
    else:
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTLM(recurrence,
                        expert_intermediate=config["expert_intermediate"]).to(args.device)
        predict = lambda m, x: m(*x, loops=training["loops"]).logits[training["loops"]]
    evaluation = evaluate_bounded(
        model, adapter, "validation", predict, batch_size=training["batch_size"],
        seed=training["seed"], device=args.device, autocast_dtype=None)
    result = {
        "schema": "splot-T0047-initial-validation-v1",
        "model_family": family,
        "manifest_sha256": args.manifest_sha256,
        "provenance_sha256": provenance["sha256"],
        "device": args.device,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "model_initial_sha256": parameter_digest(model),
        "validation": summary_from_bounded(evaluation),
        "aggregate": evaluation["aggregate"],
        "by_family": evaluation["by_family"],
        "by_language": evaluation["by_language"],
        "oracle": evaluation["oracle"],
        "target_order_sha256": evaluation["target_order_sha256"],
        "per_target_nll_retained": evaluation["per_target_nll_retained"],
        "test_evaluated": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"family": family, "parameters": result["parameters"],
                      "validation": result["validation"],
                      "oracle": result["oracle"]}, indent=2))


if __name__ == "__main__":
    main()
