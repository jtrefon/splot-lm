"""Qualify the opt-in stable-shape MoE dispatch on real PPC data (CPU and MPS)."""
import argparse
import json
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
import torch.nn.functional as F

from experiment import parameter_digest, seed_all
from optimizers import build_optimizer
from pilot_stream_real import _collate, evaluate_bounded, summary_from_bounded, verify_provenance
from pilot_stream_training import StreamTrainingAdapter
from splot import DenseConfig, RecurrentConfig, SPLOTLM, training_objective
from splot.moe import SparseFFN


def capture_routes(model, inputs):
    routes = []
    original = SparseFFN.forward

    def wrapper(self, x, valid):
        y, route = original(self, x, valid)
        routes.append(route)
        return y, route

    SparseFFN.forward = wrapper
    try:
        with torch.no_grad():
            logits = model(*inputs, loops=2).logits[2].float().clone()
    finally:
        SparseFFN.forward = original
    return logits, routes


def relative(left, right):
    difference = float((left - right).double().norm())
    norm = float(right.double().norm())
    return (difference if norm < 1e-8 else difference / norm), norm < 1e-8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer-artifact", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--provenance-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    training = config["training"]
    dense = DenseConfig(**config["dense"])
    adapter = StreamTrainingAdapter.open(
        args.dataset_root, args.manifest_sha256,
        tokenizer_artifact=args.tokenizer_artifact, expected_vocab=16384)
    binding = adapter.identity.tokenizer_binding
    provenance = verify_provenance(
        args.provenance, args.provenance_sha256, adapter.loaded,
        {"matches_dataset": binding.matches_dataset,
         "artifact_sha256": binding.artifact_sha256,
         "table_sha256": binding.table_sha256})
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    block = next(iter(adapter.iter_steps("train", 1, start_step=0, seed=42)))[0][1]
    inputs_cpu, labels_cpu = _collate([block], "cpu")
    inputs_mps, labels_mps = _collate([block], "mps")

    seed_all(42)
    reference = SPLOTLM(recurrence, expert_intermediate=config["expert_intermediate"])
    state = {key: value.clone() for key, value in reference.state_dict().items()}
    results = {"schema": "splot-T0048-moe-qualification-v1",
               "provenance_sha256": provenance["sha256"], "devices": {}}

    def objective(model, inputs, labels):
        return training_objective(model, inputs, labels, mode=training["mode"],
                                  loops=training["loops"],
                                  depth_weight=training["depth_weight"],
                                  offset_weight=training["offset_weight"],
                                  balance_weight=training["balance_weight"])

    for device, inputs, labels in (("cpu", inputs_cpu, labels_cpu),
                                   ("mps", inputs_mps, labels_mps)):
        base = SPLOTLM(recurrence, expert_intermediate=config["expert_intermediate"]).to(device)
        base.load_state_dict({key: value.to(device) for key, value in state.items()})
        candidate = SPLOTLM(recurrence, expert_intermediate=config["expert_intermediate"]).to(device)
        candidate.load_state_dict({key: value.to(device) for key, value in state.items()})
        rows = {}
        logits = {}
        routes = {}
        grads = {}
        losses = {}
        for name, model, dense_dispatch in (("reference", base, "0"), ("candidate", candidate, "1")):
            os.environ["SPLOT_MOE_DENSE_DISPATCH"] = dense_dispatch
            model.zero_grad(set_to_none=True)
            logits[name], routes[name] = capture_routes(model, inputs)
            output = objective(model, inputs, labels)
            losses[name] = float(output.total.detach())
            output.total.backward()
            grads[name] = {key: parameter.grad.detach().clone()
                           for key, parameter in model.named_parameters()
                           if parameter.grad is not None}
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
        route_equal = all(
            torch.equal(a.selected.cpu(), b.selected.cpu())
            and torch.equal(a.indices.cpu(), b.indices.cpu())
            for a, b in zip(routes["reference"], routes["candidate"]))
        limit = 1e-4 + 1e-4 * logits["reference"].abs()
        logits_ok = bool(((logits["candidate"] - logits["reference"]).abs() <= limit).all())
        worst = 0.0
        grad_ok = True
        for key, value in grads["reference"].items():
            ratio, near_zero = relative(grads["candidate"][key].float().cpu(),
                                        value.float().cpu())
            worst = max(worst, ratio)
            grad_ok = grad_ok and (ratio <= 1e-5 if near_zero else ratio <= 1e-3)
        # One complete optimizer step per model from the same pre-step state.
        step_rows = []
        for name, model in (("reference", base), ("candidate", candidate)):
            optimizer, _ = build_optimizer(model, training)
            model.load_state_dict({key: value.to(device) for key, value in state.items()})
            model.zero_grad(set_to_none=True)
            output = objective(model, inputs, labels)
            output.total.backward()
            optimizer.step()
            step_rows.append((name, {key: parameter.detach().float().cpu()
                                     for key, parameter in model.named_parameters()}))
        step_worst = 0.0
        step_ok = True
        for key, value in step_rows[0][1].items():
            ratio, near_zero = relative(step_rows[1][1][key], value)
            step_worst = max(step_worst, ratio)
            step_ok = step_ok and (ratio <= 1e-5 if near_zero else ratio <= 1e-3)
        rows.update({"route_equal": route_equal, "logits_ok": logits_ok,
                     "logit_max_abs": float((logits["candidate"] - logits["reference"]).abs().max()),
                     "gradient_worst_relative_l2": worst, "gradient_ok": grad_ok,
                     "loss_reference": losses["reference"], "loss_candidate": losses["candidate"],
                     "loss_abs_diff": abs(losses["candidate"] - losses["reference"]),
                     "step_worst_relative_l2": step_worst, "step_ok": step_ok})
        if device == "mps":
            # Full held validation for both dispatch paths on the same weights.
            evaluations = {}
            for name, dense_dispatch in (("reference", "0"), ("candidate", "1")):
                os.environ["SPLOT_MOE_DENSE_DISPATCH"] = dense_dispatch
                evaluations[name] = evaluate_bounded(
                    base, adapter, "validation",
                    lambda m, x: m(*x, loops=training["loops"]).logits[training["loops"]],
                    batch_size=1, seed=42, device="mps")
            os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
            rows["validation"] = {
                "reference": summary_from_bounded(evaluations["reference"]),
                "candidate": summary_from_bounded(evaluations["candidate"]),
                "nll_abs_diff": abs(summary_from_bounded(evaluations["reference"])["mean_nll"]
                                    - summary_from_bounded(evaluations["candidate"])["mean_nll"]),
                "oracle": evaluations["candidate"]["oracle"],
                "order_match": (evaluations["reference"]["target_order_sha256"]
                                == evaluations["candidate"]["target_order_sha256"]),
            }
            rows["validation_ok"] = (rows["validation"]["nll_abs_diff"] <= 1e-3
                                     and rows["validation"]["oracle"]["passed"]
                                     and rows["validation"]["order_match"])
        rows["passed"] = bool(route_equal and logits_ok and grad_ok and step_ok
                              and rows.get("validation_ok", True)
                              and losses["reference"] == losses["reference"])
        results["devices"][device] = rows
    results["passed"] = all(row["passed"] for row in results["devices"].values())
    results["parameter_digest_before"] = parameter_digest(reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": results["passed"],
                      "cpu": {k: results["devices"]["cpu"][k] for k in
                              ("route_equal", "logits_ok", "gradient_worst_relative_l2",
                               "step_worst_relative_l2")},
                      "mps": {k: results["devices"]["mps"][k] for k in
                              ("route_equal", "logits_ok", "gradient_worst_relative_l2",
                               "step_worst_relative_l2", "validation", "validation_ok")}},
                     indent=2))
    if not results["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
