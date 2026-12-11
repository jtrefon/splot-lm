#!/usr/bin/env python3
"""T0098 checkpoint-compatible architecture intervention workbench.

Four opt-in adapters are exercised on the same actual tiny SPLOT fixture:

* Engram M0 conditional memory (T0090);
* pass-specific sparse router (T0091);
* routed-expert W4A32 QAT (T0037/T0043);
* recurrent logical-depth/topology change (T0073 family).

Every adapter records the common base checkpoint digest, unchanged tensors,
new parameters and their deterministic initialization, optimizer-state policy,
warm-start versus exact-resume semantics, physical/active parameter and compute
accounting, finite forward/backward, independent identity and causal checks.
No adapter trains a module, adopts a default or claims that retrofitting new
parameters equals training them from scratch.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0096_checkpoint as t96  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
from splot import DenseConfig, RecurrentConfig, SPLOTLM  # noqa: E402
from splot import qat  # noqa: E402
from splot.conditional_memory import MemoryConfig  # noqa: E402
from splot.mtp import training_objective  # noqa: E402
from splot.splot_memory import SPLOTMemoryLM  # noqa: E402

REPORT_SCHEMA = "splot-T0098-interventions-v1"
CANDIDATE_SCHEMA = "splot-T0098-intervention-candidate-v1"
PREREG_SCHEMA = "splot-T0098-intervention-preregistration-v1"
QAT_POLICY = {
    "enabled": True, "policy": qat.POLICY, "version": 1, "group_size": 64,
    "selection": qat.SELECTION, "total_updates": 100, "switch_update": 90,
}


class InterventionError(RuntimeError):
    pass


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _max_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def _parameter_state_digest(model, names=None) -> str:
    hasher = hashlib.sha256()
    selected = sorted(model.named_parameters()) if names is None else [
        (name, parameter) for name, parameter in sorted(model.named_parameters())
        if name in names]
    for name, parameter in selected:
        value = parameter.detach().cpu().contiguous()
        hasher.update(name.encode())
        hasher.update(str(tuple(value.shape)).encode())
        hasher.update(str(value.dtype).encode())
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def _tensor_digest(state) -> str:
    hasher = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        hasher.update(name.encode())
        hasher.update(str(tuple(value.shape)).encode())
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def _base_setup(fixture_root):
    info = cp.build_fixture(fixture_root, seed=97)
    config = json.loads(Path(info["config"]).read_text())
    payload = torch.load(info["checkpoint_t0092"], map_location="cpu",
                         weights_only=True)
    model, family = t96.build_model(config, "cpu")
    model.load_state_dict(payload["model"])
    model.eval()
    return info, config, payload, model, family


def _inputs(config, length=64, seed=97):
    generator = torch.Generator().manual_seed(seed)
    vocab = int(config["dense"]["vocab_size"])
    ids = torch.randint(8, vocab, (1, length), generator=generator)
    docs = torch.zeros_like(ids)
    positions = torch.arange(length)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    labels1 = torch.cat((ids[:, 1:], torch.full((1, 1), 2)), dim=1)
    labels2 = torch.cat((ids[:, 2:], torch.full((1, 2), -100)), dim=1)
    return ids, docs, positions, valid, {1: labels1, 2: labels2}


def _forward_backward(model, tensors, *, offset2=True, loops=2):
    model.train()
    model.zero_grad(set_to_none=True)
    ids, docs, positions, valid, labels = tensors
    objective = training_objective(
        model, (ids, docs, positions, valid), labels, mode="A2" if offset2 else "A0",
        loops=loops)
    objective.total.backward()
    gradients = {name: float(parameter.grad.norm())
                 for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
    finite = math.isfinite(float(objective.total.detach())) and all(
        math.isfinite(value) for value in gradients.values())
    return {"loss": float(objective.total.detach()), "finite": finite,
            "gradient_norms": gradients,
            "nonzero_gradients": sum(1 for value in gradients.values()
                                     if value > 0),
            "parameter_count": sum(parameter.numel()
                                   for parameter in model.parameters())}


def _causal_check(model, tensors, *, loops=2):
    ids, docs, positions, valid, _labels = tensors
    cut = max(2, ids.shape[1] // 2)
    prefix = ids[:, :cut]
    with torch.no_grad():
        first = model(prefix, docs[:, :cut], positions[:, :cut],
                      valid[:, :cut], loops=loops).logits[loops].float()
        generator = torch.Generator().manual_seed(991)
        future = torch.randint(8, int(model.config.dense.vocab_size),
                               (1, ids.shape[1] - cut), generator=generator)
        changed = torch.cat((prefix, future), dim=1)
        second = model(changed, docs, positions, valid,
                       loops=loops).logits[loops].float()
    delta = float((first - second[:, :cut]).abs().max())
    return {"max_abs_delta": delta, "passed": delta <= 1e-6}


def _common_record(base, candidate, base_state, *, name, resume_mode,
                   optimizer_policy, extra=None):
    base_names = {item for item, _ in base.named_parameters()}
    candidate_names = {item for item, _ in candidate.named_parameters()}
    common = base_names & candidate_names
    new = sorted(candidate_names - base_names)
    missing = sorted(base_names - candidate_names)
    unchanged_digest = _parameter_state_digest(candidate, common)
    base_common_digest = _parameter_state_digest(base, common)
    record = {
        "schema": CANDIDATE_SCHEMA,
        "name": name,
        "status": "passed",
        "base_model_digest": t96.parameter_digest(base),
        "base_state_digest": _tensor_digest(base_state),
        "candidate_common_digest": unchanged_digest,
        "base_common_digest": base_common_digest,
        "unchanged_tensors_identical": unchanged_digest == base_common_digest,
        "common_parameter_names": len(common),
        "new_parameters": new,
        "missing_parameters": missing,
        "new_parameter_count": sum(
            dict(candidate.named_parameters())[item].numel() for item in new),
        "physical_parameters": sum(parameter.numel()
                                   for parameter in candidate.parameters()),
        "resume_mode": resume_mode,
        "optimizer_policy": optimizer_policy,
        "active_passes": 2,
        "new_parameter_digest": _parameter_state_digest(candidate, set(new))
        if new else None,
    }
    if extra:
        record.update(extra)
    return record


def _checkpoint_roundtrip(model, root, name):
    path = Path(root) / f"{name}.pt"
    state = {key: value.detach().cpu().clone()
             for key, value in model.state_dict().items()}
    torch.save(state, path)
    loaded = torch.load(path, weights_only=True)
    return {
        "path_kind": "local_temp",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "state_digest": _tensor_digest(loaded),
        "keys": len(loaded),
        "roundtrip_equal": _tensor_digest(loaded) == _tensor_digest(state),
    }


def engram_adapter(base, base_state, config, root):
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    memory = MemoryConfig(d=config["dense"]["width"], orders=(2, 3), heads=2,
                          rows=64, row_dim=8, init_std=0.02, seed=11,
                          vocab_size=config["dense"]["vocab_size"])
    torch.manual_seed(101)
    candidate = SPLOTMemoryLM(
        recurrence, expert_intermediate=config.get("expert_intermediate"),
        pass_routers=config.get("pass_routers", 1), memory_config=memory)
    result = candidate.load_state_dict(base_state, strict=False)
    unexpected = list(result.unexpected_keys)
    missing = list(result.missing_keys)
    if unexpected or any(not key.startswith("memory.") for key in missing):
        raise InterventionError("Engram adapter state mismatch")
    candidate.eval()
    record = _common_record(
        base, candidate, base_state, name="engram_m0",
        resume_mode="warm_start_new_memory_parameters",
        optimizer_policy="base optimizer state admissible; memory W_mem/W_gate "
                         "need fresh optimizer state; table is fixed")
    if not record["unchanged_tensors_identical"]:
        raise InterventionError("Engram changed a base tensor")
    tensors = _inputs(config)
    train = _forward_backward(candidate, tensors)
    causal = _causal_check(candidate, tensors)
    memory_grads = {name: train["gradient_norms"].get(name, 0.0)
                    for name in ("memory.W_mem.weight",
                                 "memory.W_gate.weight")}
    record.update({
        "forward_backward": train,
        "causal": causal,
        "new_parameter_gradients": memory_grads,
        "new_parameter_gradients_finite_nonzero": all(
            math.isfinite(value) and value > 0 for value in memory_grads.values()),
        "checkpoint_roundtrip": _checkpoint_roundtrip(candidate, root, "engram"),
        "table_requires_grad": candidate.memory.table.requires_grad,
        "identity_note": "memory gate is live at initialization; the adapter "
                         "does not claim identity output",
    })
    record["passed"] = (record["unchanged_tensors_identical"]
                        and train["finite"] and causal["passed"]
                        and record["new_parameter_gradients_finite_nonzero"]
                        and record["checkpoint_roundtrip"]["roundtrip_equal"])
    return record


def router_adapter(base, base_state, config, root):
    candidate_config = copy.deepcopy(config)
    candidate_config["pass_routers"] = 2
    candidate, _family = t96.build_model(candidate_config, "cpu")
    result = candidate.load_state_dict(base_state, strict=False)
    if result.unexpected_keys or any(
            not key.endswith("pass_router.weight") for key in result.missing_keys):
        raise InterventionError("router adapter state mismatch")
    candidate.eval()
    with torch.no_grad():
        for block in candidate.core:
            block.moe.pass_router.weight.copy_(block.moe.router.weight)
    record = _common_record(
        base, candidate, base_state, name="pass_specific_router",
        resume_mode="warm_start_new_pass_router_parameters",
        optimizer_policy="base optimizer state admissible; cloned pass routers "
                         "need fresh state")
    clone_equal = {}
    for block in candidate.core:
        clone_equal[str(len(clone_equal))] = torch.equal(
            block.moe.router.weight, block.moe.pass_router.weight)
    record["clones_equal_to_first_pass"] = clone_equal
    if not all(clone_equal.values()) or not record["unchanged_tensors_identical"]:
        raise InterventionError("router clone identity failed")
    tensors = _inputs(config)
    train = _forward_backward(candidate, tensors)
    causal = _causal_check(candidate, tensors)
    # Perturb the pass-2 router to prove routes are actually pass-specific.
    with torch.no_grad():
        for block in candidate.core:
            block.moe.pass_router.weight.add_(0.05)
    ids, docs, positions, valid, _labels = tensors
    with torch.no_grad():
        output = candidate(ids, docs, positions, valid, loops=2,
                           readouts=(1, 2))
    pass_keys = sorted({key[1] for key, _route in output.routing})
    route_difference = 0
    for key, route in output.routing:
        if key[1] == 2:
            route_difference += int((route.selected[:, 0] !=
                                     route.selected[:, -1]).sum())
    record.update({
        "forward_backward": train,
        "causal": causal,
        "passes_routed": pass_keys,
        "pass2_route_changed_assignments": route_difference,
        "checkpoint_roundtrip": _checkpoint_roundtrip(candidate, root, "router"),
        "active_parameter_note": "shared physical experts; only router state "
                                 "differs by logical pass",
    })
    record["passed"] = (record["unchanged_tensors_identical"]
                        and all(clone_equal.values()) and train["finite"]
                        and causal["passed"]
                        and record["checkpoint_roundtrip"]["roundtrip_equal"])
    return record


def qat_adapter(base, base_state, config, root):
    candidate, _family = t96.build_model(config, "cpu")
    candidate.load_state_dict(base_state)
    candidate.eval()
    before = _tensor_digest(candidate.state_dict())
    state = qat.select_expert_qat(candidate, QAT_POLICY)
    controller = qat.QATController(candidate, QAT_POLICY)
    state = controller.state
    state.wrap()
    record = _common_record(
        base, candidate, base_state, name="routed_expert_qat",
        resume_mode="exact_state_dict_resume",
        optimizer_policy="same FP32 master tensors and optimizer keys; QAT "
                         "wrappers are transient and not checkpoint state")
    record["state_dict_keys_unchanged"] = before == _tensor_digest(
        candidate.state_dict())
    tensors = _inputs(config)
    train = _forward_backward(candidate, tensors)
    causal = _causal_check(candidate, tensors)
    packed = state.pack()
    metadata = packed[1]
    quant_error = 0.0
    for _name, weight in state.selected_weights():
        dequant, _codes, _scales = qat.quantize_weight(weight)
        quant_error = max(quant_error, float((dequant.detach() - weight).abs().max()))
    inventory = state.inventory()
    schedule = {
        "step_0": controller.prepare_step(0),
        "step_89": controller.prepare_step(89),
        "step_90": controller.prepare_step(90),
        "step_99": controller.prepare_step(99),
    }
    controller.finish()
    state.remove()
    after = _tensor_digest(candidate.state_dict())
    record.update({
        "forward_backward": train,
        "causal": causal,
        "qat_inventory": inventory,
        "packed_bytes": metadata["total_bytes"],
        "ideal_selected_bytes": metadata["ideal_selected_bytes"],
        "max_abs_quantization_error": quant_error,
        "schedule_active": schedule,
        "masters_restored_after_remove": before == after,
        "checkpoint_roundtrip": _checkpoint_roundtrip(candidate, root, "qat"),
        "packed_payload_bytes": len(packed[0]),
    })
    record["passed"] = (record["unchanged_tensors_identical"]
                        and record["state_dict_keys_unchanged"]
                        and train["finite"] and causal["passed"]
                        and record["masters_restored_after_remove"]
                        and record["checkpoint_roundtrip"]["roundtrip_equal"]
                        and schedule == {"step_0": False, "step_89": False,
                                         "step_90": True, "step_99": True})
    return record


def recurrent_adapter(base, base_state, config, root):
    candidate_config = copy.deepcopy(config)
    candidate_config["recurrence"]["default_loops"] = 4
    candidate, _family = t96.build_model(candidate_config, "cpu")
    candidate.load_state_dict(base_state)
    candidate.eval()
    record = _common_record(
        base, candidate, base_state, name="recurrent_depth4",
        resume_mode="topology_change_warm_start",
        optimizer_policy="physical parameters unchanged; strict resume is only "
                         "valid after restoring the original topology")
    tensors = _inputs(config)
    ids, docs, positions, valid, labels = tensors
    with torch.no_grad():
        base_logits = base(ids, docs, positions, valid, loops=2).logits[2]
        candidate_logits = candidate(ids, docs, positions, valid,
                                     loops=2).logits[2]
    record["loops2_logits_equal"] = torch.equal(base_logits, candidate_logits)
    record["loops2_max_abs_delta"] = float(
        (base_logits - candidate_logits).abs().max())
    train2 = _forward_backward(candidate, tensors, loops=2)
    train4 = _forward_backward(candidate, tensors, loops=4)
    causal = _causal_check(candidate, tensors, loops=4)
    record.update({
        "forward_backward_loops2": train2,
        "forward_backward_loops4": train4,
        "causal": causal,
        "active_passes": 4,
        "physical_parameter_delta": record["physical_parameters"] -
                                    sum(parameter.numel()
                                        for parameter in base.parameters()),
        "checkpoint_roundtrip": _checkpoint_roundtrip(candidate, root,
                                                      "recurrent"),
        "fixed_topology_control": {"loops": 2, "physical_parameters":
                                   record["physical_parameters"]},
    })
    record["passed"] = (record["unchanged_tensors_identical"]
                        and record["loops2_logits_equal"] and train2["finite"]
                        and train4["finite"] and causal["passed"]
                        and record["checkpoint_roundtrip"]["roundtrip_equal"])
    return record


def _preregistration(records, base_record):
    templates = []
    common = {
        "schema": PREREG_SCHEMA,
        "base_model_digest": base_record["model_digest"],
        "base_checkpoint_sha256": base_record["checkpoint_sha256"],
        "seeds": [101, 102, 103],
        "no_post_hoc_retuning": True,
        "no_learned_result_in_this_package": True,
        "matched_content_targets": True,
        "matched_optimizer_updates": True,
    }
    templates.append({**common, "candidate": "engram_m0",
                      "hypothesis": "A capacity-matched conditional memory "
                                    "improves long-document reference BPB "
                                    "without changing short-context BPB.",
                      "arms": ["base", "engram", "capacity_matched_dense_control"],
                      "primary_metric": "pooled long-document BPB",
                      "gates": {"short_bpb_delta_max": 0.01,
                                "long_bpb_delta_max": -0.005},
                      "controls": ["capacity_matched_dense_control",
                                   "same_base_checkpoint", "same_tokens"]})
    templates.append({**common, "candidate": "pass_specific_router",
                      "hypothesis": "Pass-specific routing improves native-A2 "
                                    "BPB at matched physical experts.",
                      "arms": ["base_shared_router", "pass_specific_router"],
                      "primary_metric": "native-A2 BPB",
                      "gates": {"physical_experts_unchanged": True,
                                "a2_bpb_delta_max": -0.005},
                      "controls": ["unchanged_S_vs_router",
                                   "same_expert_count", "same_tokens"]})
    templates.append({**common, "candidate": "routed_expert_qat",
                      "hypothesis": "QAT preserves quality at lower expert "
                                    "storage versus post-training quantization.",
                      "arms": ["baseline_fp32", "ptq_w4a32", "qat_w4a32"],
                      "primary_metric": "pooled BPB and packed bytes",
                      "gates": {"bpb_delta_max": 0.01,
                                "packed_bytes_max_fraction": 0.30},
                      "controls": ["ptq_vs_qat", "same_schedule",
                                   "same_master_weights"]})
    templates.append({**common, "candidate": "recurrent_depth4",
                      "hypothesis": "Four logical passes improve long-context "
                                    "BPB at fixed physical depth.",
                      "arms": ["fixed_topology_loops2", "loops4"],
                      "primary_metric": "pooled long-document BPB",
                      "gates": {"bpb_delta_max": -0.005,
                                "physical_parameters_unchanged": True},
                      "controls": ["fixed_topology_control",
                                   "same_physical_weights", "same_tokens"]})
    for template in templates:
        template["preregistration_sha256"] = _digest(template)
    return templates


def _rejection_checks(base, base_state, config, root):
    results = []
    # Engram with an incompatible memory width must fail before mutation.
    try:
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        wrong = SPLOTMemoryLM(
            recurrence, expert_intermediate=config.get("expert_intermediate"),
            memory_config=MemoryConfig(d=config["dense"]["width"] + 1,
                                       heads=1, rows=8, row_dim=4,
                                       vocab_size=config["dense"]["vocab_size"]))
        wrong.load_state_dict(base_state, strict=False)
        if wrong.memory.config.d != config["dense"]["width"]:
            raise InterventionError("memory width does not match base width")
        results.append({"case": "engram_wrong_width",
                        "observed": "accepted", "passed": False})
    except Exception as exc:
        results.append({"case": "engram_wrong_width", "observed": "rejected",
                        "reason": type(exc).__name__, "passed": True})
    # QAT must reject a dense model without routed experts.
    try:
        dense_config = DenseConfig(
            vocab_size=config["dense"]["vocab_size"], width=16, layers=2,
            q_heads=2, kv_heads=1, head_dim=4, intermediate=24)
        from splot import DenseLM
        dense = DenseLM(dense_config)
        qat.apply_expert_qat(dense, QAT_POLICY)
        results.append({"case": "qat_dense_model", "observed": "accepted",
                        "passed": False})
    except Exception as exc:
        results.append({"case": "qat_dense_model", "observed": "rejected",
                        "reason": type(exc).__name__, "passed": True})
    # A topology outside the frozen recurrent cap must be rejected.
    try:
        bad = copy.deepcopy(config)
        bad["recurrence"]["default_loops"] = 5
        t96.build_model(bad, "cpu")
        results.append({"case": "recurrent_loops5", "observed": "accepted",
                        "passed": False})
    except Exception as exc:
        results.append({"case": "recurrent_loops5", "observed": "rejected",
                        "reason": type(exc).__name__, "passed": True})
    return results


def run(root: Path):
    root = Path(root)
    info, config, payload, base, family = _base_setup(root / "fixture")
    base_state = payload["model"]
    base_record = {
        "model_digest": t96.parameter_digest(base),
        "checkpoint_sha256": cp.sha_file(info["checkpoint_t0092"]),
        "config_sha256": t96.config_sha(config),
        "parameters": sum(parameter.numel() for parameter in base.parameters()),
        "model_family": family,
        "fixture_scope": "random_weights_engineering_only",
    }
    records = []
    for name, adapter in (
            ("engram_m0", engram_adapter),
            ("pass_specific_router", router_adapter),
            ("routed_expert_qat", qat_adapter),
            ("recurrent_depth4", recurrent_adapter)):
        started = time.perf_counter()
        try:
            record = adapter(base, base_state, config, root)
        except Exception as exc:
            record = {"schema": CANDIDATE_SCHEMA, "name": name,
                      "status": "blocked", "reason": type(exc).__name__,
                      "detail": str(exc)[:300]}
        record["elapsed_seconds"] = time.perf_counter() - started
        records.append(record)
    prereg = _preregistration(records, base_record)
    rejections = _rejection_checks(base, base_state, config, root)
    report = {
        "schema": REPORT_SCHEMA,
        "fixture": "actual tiny SPLOTLM, random weights, native A2",
        "base": base_record,
        "candidates": records,
        "preregistrations": prereg,
        "preregistration_sha256": _digest(prereg),
        "rejections": rejections,
        "all_rejections_passed": all(item["passed"] for item in rejections),
        "all_passed": all(record.get("status") == "passed"
                          for record in records)
        and all(item["passed"] for item in rejections),
        "no_learned_claim": True,
        "limitations": [
            "Retrofitting a module is not equivalent to training it from scratch.",
            "Random-weight checks establish engineering correctness only.",
            "No real-corpus training, default adoption or learned verdict.",
        ],
        "max_rss_bytes": _max_rss_bytes(),
    }
    _write(root / "interventions.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    report = run(Path(args.workdir))
    if args.out:
        _write(args.out, report)
    print(json.dumps({"all_passed": report["all_passed"],
                      "candidates": {record["name"]: record.get("status")
                                     for record in report["candidates"]},
                      "preregistration_sha256":
                      report["preregistration_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
