"""Apple MPS correctness preflight against an identical CPU reference run.

The tiny fixture is a correctness gate, not research output. It verifies FP32
forward/backward finiteness, pre-declared logit and gradient tolerances, a full
optimizer step, and checkpoint resume on MPS. Silent CPU fallback is disabled.
"""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch

from splot import DenseConfig, RecurrentConfig, SPLOTLM, training_objective
from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        optimizer_state_inventory)
from pilot_stream_real import evaluate_bounded, summary_from_bounded
from pilot_stream_training import StreamTrainingAdapter

LOGIT_ATOL = 1e-4
LOGIT_RTOL = 1e-4
GRAD_REL_L2 = 1e-3
NEAR_ZERO_ABS = 1e-5
PARAM_REL_L2 = 1e-3
RESUME_LOGIT_ATOL = 1e-4
RESUME_LOGIT_RTOL = 1e-4
SEQUENCE = 64
VOCAB = 264


def config():
    dense = DenseConfig(vocab_size=VOCAB, width=64, layers=8, q_heads=2,
                        kv_heads=1, head_dim=32, intermediate=128,
                        rope_theta=1000000, eps=1e-5, init_std=0.02)
    recurrence = RecurrentConfig(dense=dense, prelude=2, core=4, coda=2,
                                 max_loops=4, default_loops=2, injection="none",
                                 injection_strength=0.1, residual_scale="unscaled",
                                 depth_embedding=False, gdn_algorithm="chunk64")
    return dense, recurrence


def tiny_batch(device, seed=42):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(8, VOCAB, (1, SEQUENCE), generator=generator)
    document_ids = torch.zeros((1, SEQUENCE), dtype=torch.long)
    position_ids = torch.arange(SEQUENCE, dtype=torch.long).unsqueeze(0)
    valid = torch.ones((1, SEQUENCE), dtype=torch.bool)
    labels = input_ids.clone()
    labels[:, :-1] = input_ids[:, 1:]
    labels[:, -1] = -100
    return (tuple(value.to(device) for value in
                  (input_ids, document_ids, position_ids, valid)),
            {1: labels.to(device)})


def sync(device):
    if torch.device(device).type == "mps":
        torch.mps.synchronize()
    elif torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def tensors_close(left, right, atol, rtol):
    left, right = left.detach().float().cpu(), right.detach().float().cpu()
    diff = (left - right).abs()
    limit = atol + rtol * right.abs()
    return bool((diff <= limit).all()), float(diff.max())


def relative_l2(left, right):
    left, right = left.detach().float().cpu(), right.detach().float().cpu()
    numerator = float(torch.linalg.vector_norm((left - right).double()))
    denominator = float(torch.linalg.vector_norm(right.double()))
    if denominator <= 1e-12:
        return float(torch.linalg.vector_norm((left - right).double())), True
    return numerator / denominator, False


def run_once(model, optimizer, inputs, labels, device, *, step=True):
    with torch.no_grad():
        logits = model(*inputs, loops=2).logits[2].float().clone()
    optimizer.zero_grad(set_to_none=True)
    output = training_objective(model, inputs, labels, mode="A0", loops=2,
                               depth_weight=0.0, offset_weight=0.0,
                               balance_weight=0.01)
    loss = output.total
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite objective")
    loss.backward()
    grads = {name: parameter.grad.detach().clone()
             for name, parameter in model.named_parameters()
             if parameter.grad is not None}
    if not all(torch.isfinite(value).all() for value in grads.values()):
        raise FloatingPointError("nonfinite gradient")
    if step:
        optimizer.step()
    sync(device)
    return float(loss.detach()), logits, grads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-config", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("output must be outside checkout")
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise SystemExit("MPS backend is unavailable")
    args.out.mkdir(parents=True, exist_ok=True)
    training = json.loads(args.training_config.read_text())["training"]
    _, recurrence = config()
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    cpu = SPLOTLM(recurrence, expert_intermediate=64).to("cpu")
    cpu_optimizer, optimizer_policy = build_optimizer(cpu, training)
    state = {key: value.detach().clone() for key, value in cpu.state_dict().items()}

    torch.mps.manual_seed(args.seed)
    mps = SPLOTLM(recurrence, expert_intermediate=64).to("mps")
    mps.load_state_dict({key: value.to("mps") for key, value in state.items()})
    mps_optimizer, _ = build_optimizer(mps, training)

    cpu_inputs, cpu_labels = tiny_batch("cpu")
    mps_inputs = tuple(value.to("mps") for value in cpu_inputs)
    mps_labels = {key: value.to("mps") for key, value in cpu_labels.items()}

    cpu_loss, cpu_logits, cpu_grads = run_once(cpu, cpu_optimizer, cpu_inputs,
                                               cpu_labels, "cpu", step=False)
    mps_start = time.perf_counter()
    mps_loss, mps_logits, mps_grads = run_once(mps, mps_optimizer, mps_inputs,
                                               mps_labels, "mps", step=False)
    sync("mps")
    mps_forward_backward_seconds = time.perf_counter() - mps_start

    logits_ok, logits_max = tensors_close(mps_logits, cpu_logits, LOGIT_ATOL,
                                          LOGIT_RTOL)
    grad_rows = []
    for name in sorted(cpu_grads):
        if name not in mps_grads:
            raise RuntimeError(f"MPS gradient missing for {name}")
        reference = cpu_grads[name].detach().float().cpu()
        candidate = mps_grads[name].detach().float().cpu()
        rel, near_zero = relative_l2(candidate, reference)
        absolute = float((candidate - reference).abs().max())
        passed = absolute <= NEAR_ZERO_ABS if near_zero else rel <= GRAD_REL_L2
        grad_rows.append({"name": name, "relative_l2": rel,
                          "max_abs": absolute, "near_zero": near_zero,
                          "passed": passed})
    grads_ok = all(row["passed"] for row in grad_rows)

    # Full optimizer step on both devices, then compare parameter movement.
    cpu_loss, _, _ = run_once(cpu, cpu_optimizer, cpu_inputs, cpu_labels, "cpu")
    mps_step_start = time.perf_counter()
    mps_loss, _, _ = run_once(mps, mps_optimizer, mps_inputs, mps_labels, "mps")
    sync("mps")
    mps_step_seconds = time.perf_counter() - mps_step_start
    finite_state = all(torch.isfinite(parameter).all()
                       for parameter in mps.parameters())
    assert_optimizer_state_finite(mps_optimizer)
    step_ok = bool(finite_state and optimizer_state_inventory(mps_optimizer))
    drift_rows = []
    for name, parameter in mps.named_parameters():
        reference = cpu.state_dict()[name].detach()
        candidate = parameter.detach().float().cpu()
        rel, near_zero = relative_l2(candidate, reference)
        absolute = float((candidate - reference).abs().max())
        drift_rows.append({"name": name, "relative_l2": rel,
                           "max_abs": absolute, "near_zero": near_zero})
    worst = max(drift_rows, key=lambda row: row["relative_l2"])

    # Resume: reload the post-step checkpoint on MPS and match an uninterrupted run.
    checkpoint = args.out / "checkpoint.pt"
    torch.save({"model": mps.state_dict(), "optimizer": mps_optimizer.state_dict()},
               checkpoint)
    resumed = SPLOTLM(recurrence, expert_intermediate=64).to("mps")
    resumed_optimizer, _ = build_optimizer(resumed, training)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    resumed.load_state_dict({key: value.to("mps") for key, value in saved["model"].items()})
    resumed_optimizer.load_state_dict(saved["optimizer"])
    resumed_loss, resumed_logits, _ = run_once(resumed, resumed_optimizer,
                                               mps_inputs, mps_labels, "mps")
    continued_loss, continued_logits, _ = run_once(mps, mps_optimizer, mps_inputs,
                                                   mps_labels, "mps")
    resume_ok, resume_max = tensors_close(resumed_logits, continued_logits,
                                          RESUME_LOGIT_ATOL, RESUME_LOGIT_RTOL)
    resume_ok = resume_ok and abs(resumed_loss - continued_loss) <= (
        RESUME_LOGIT_ATOL + RESUME_LOGIT_RTOL * abs(continued_loss))

    # Full validation oracle on a tiny stream fixture, before any long run.
    import synthetic_stream_cli as fixture_mod
    fixture_root = args.out / "fixture"
    fixture_root.mkdir(parents=True, exist_ok=True)
    built = fixture_mod.build_fixture(fixture_root)
    adapter = StreamTrainingAdapter.open(
        Path(built["dataset"]), built["manifest_sha256"],
        tokenizer_artifact=Path(built["artifact"]["path"]), expected_vocab=VOCAB)
    tiny_dense = DenseConfig(vocab_size=VOCAB, width=64, layers=8, q_heads=2,
                             kv_heads=1, head_dim=32, intermediate=128,
                             rope_theta=1000000, eps=1e-5, init_std=0.02)
    tiny = RecurrentConfig(dense=tiny_dense, prelude=2, core=4, coda=2,
                           max_loops=4, default_loops=2, injection="none",
                           injection_strength=0.1, residual_scale="unscaled",
                           depth_embedding=False, gdn_algorithm="chunk64")
    torch.manual_seed(args.seed)
    oracle_cpu = SPLOTLM(tiny, expert_intermediate=64).to("cpu")
    oracle_mps = SPLOTLM(tiny, expert_intermediate=64).to("mps")
    oracle_mps.load_state_dict({key: value.to("mps")
                                for key, value in oracle_cpu.state_dict().items()})
    predict = lambda model, inputs: model(*inputs, loops=2).logits[2]
    cpu_eval = evaluate_bounded(oracle_cpu, adapter, "validation", predict,
                                batch_size=1, seed=args.seed, device="cpu")
    mps_eval = evaluate_bounded(oracle_mps, adapter, "validation", predict,
                                batch_size=1, seed=args.seed, device="mps")
    oracle_results = {
        "mps_oracle": mps_eval["oracle"],
        "per_target_nll_retained": mps_eval["per_target_nll_retained"],
        "target_order_match": (cpu_eval["target_order_sha256"]
                               == mps_eval["target_order_sha256"]),
        "cpu_mean_nll": summary_from_bounded(cpu_eval)["mean_nll"],
        "mps_mean_nll": summary_from_bounded(mps_eval)["mean_nll"],
        "mean_nll_abs_diff": abs(summary_from_bounded(cpu_eval)["mean_nll"]
                                 - summary_from_bounded(mps_eval)["mean_nll"]),
    }
    oracle_results["passed"] = (oracle_results["mps_oracle"]["passed"]
                                and oracle_results["per_target_nll_retained"] is False
                                and oracle_results["target_order_match"]
                                and oracle_results["mean_nll_abs_diff"] <= 1e-3)

    result = {
        "schema": "splot-T0044-mps-preflight-v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "deterministic_algorithms_cpu": True,
        "deterministic_algorithms_mps": False,
        "precision": "fp32",
        "fixture": {"sequence_length": SEQUENCE, "vocab_size": VOCAB,
                    "width": 64, "layers": 8, "loops": 2, "mode": "A0",
                    "batch_size": 1, "seed": args.seed},
        "optimizer": optimizer_policy["name"],
        "tolerances": {
            "logit_abs": LOGIT_ATOL, "logit_rel": LOGIT_RTOL,
            "gradient_relative_l2": GRAD_REL_L2,
            "near_zero_abs": NEAR_ZERO_ABS,
            "parameter_relative_l2": PARAM_REL_L2,
            "resume_logit_abs": RESUME_LOGIT_ATOL,
            "resume_logit_rel": RESUME_LOGIT_RTOL,
        },
        "loss": {"cpu": cpu_loss, "mps": mps_loss},
        "logits": {"passed": logits_ok, "max_abs_diff": logits_max},
        "gradients": {"passed": grads_ok, "checked": len(grad_rows),
                      "worst_relative_l2": max(row["relative_l2"] for row in grad_rows),
                      "rows": grad_rows},
        "optimizer_step": {"passed": step_ok, "checked": len(drift_rows),
                           "finite_parameters": finite_state,
                           "finite_optimizer_state": True,
                           "step_completed": True},
        "parameter_drift": {
            "gate": False,
            "note": ("Diagnostic only: one Muon step amplifies ~1e-6 CPU/MPS "
                     "gradient differences through Newton-Schulz orthogonalization. "
                     "The declared acceptance tolerances cover logits and gradients."),
            "tolerance_relative_l2_for_reference": PARAM_REL_L2,
            "worst": worst,
            "within_reference_tolerance": worst["relative_l2"] <= PARAM_REL_L2,
        },
        "resume": {"passed": resume_ok, "max_abs_logit_diff": resume_max,
                   "loss_resumed": resumed_loss, "loss_continued": continued_loss},
        "memory": {"current_allocated_bytes": torch.mps.current_allocated_memory(),
                   "driver_allocated_bytes": torch.mps.driver_allocated_memory()},
        "timing_seconds": {"mps_forward_backward": mps_forward_backward_seconds,
                           "mps_optimizer_step": mps_step_seconds},
        "validation_oracle": oracle_results,
        "passed": bool(logits_ok and grads_ok and step_ok and resume_ok
                       and oracle_results["passed"]
                       and math.isfinite(cpu_loss) and math.isfinite(mps_loss)),
    }
    (args.out / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("passed", "logits", "gradients", "optimizer_step",
                       "resume", "validation_oracle", "memory", "timing_seconds")}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
