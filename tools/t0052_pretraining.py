"""T0052: hardened v3 stream qualification, CUDA profiling and sparse dispatch.

The module reuses the existing model, objective and optimizer implementations.
It does not alter architecture, routing equations, precision policy or defaults.
The only model change is an opt-in grouped sparse expert dispatch selected by
``SPLOT_MOE_GROUPED_DISPATCH=1``; the reference path remains the default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import t0050_pretraining as t50
from experiment import (assert_post_update_finite, parameter_digest,
                        resolve_model_family, restore_rng, seed_all,
                        snapshot_rng)
from optimizers import build_optimizer
from pretraining_stream import IGNORE, SEQUENCE_LENGTH
from pretraining_stream_v3 import (StreamError, V3Dataset, canonical,
                                   checkpoint_identity, sha256_bytes)
from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM
from splot.dense import GQA
from splot.gdn import GatedDeltaNet
from splot.moe import SparseFFN

PROTOCOL = "T0052-stream-sparse-cuda-v1"
MAX_STEPS = 256
MAX_NTP_LABELS = 2_000_000


class QualificationError(RuntimeError):
    pass


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_config(path):
    value = json.loads(Path(path).read_text())
    training = value["training"]
    if training.get("precision") != "fp32":
        raise ValueError("T0052 retains FP32 only")
    if training.get("data") not in ("pretraining-stream-v2",
                                    "pretraining-stream-v3"):
        raise ValueError("unsupported stream data mode")
    if value.get("model_family") == "dense-ntp":
        if training.get("mode") != "A0" or training.get("loops") != 1:
            raise ValueError("dense control requires A0 and loops 1")
    return value


def dispatch_mode():
    grouped = os.environ.get("SPLOT_MOE_GROUPED_DISPATCH", "0") == "1"
    dense = os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") == "1"
    if grouped and dense:
        raise QualificationError("dense and grouped dispatch are mutually exclusive")
    return "grouped" if grouped else "dense" if dense else "reference"


def set_dispatch(mode):
    if mode not in ("reference", "dense", "grouped"):
        raise ValueError("unknown dispatch mode")
    os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1" if mode == "dense" else "0"
    os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "1" if mode == "grouped" else "0"


def objective_name(config):
    if config.get("model_family") == "dense-ntp":
        return "dense-ntp-A0"
    training = config["training"]
    return (f"splot-{training['mode']}-loops{training['loops']}"
            f"-depth{training['depth_weight']}"
            f"-offset{training['offset_weight']}")


def build(config, device):
    model, family, dense = t50.build_model(config, device)
    optimizer, policy = build_optimizer(model, config["training"])
    return model, family, optimizer, policy, t50.objective_for(config)


def collate(blocks, device):
    return t50.collate(blocks, device)


def evaluate(model, dataset, config, device, batch_size, limit=None):
    return t50.evaluate(model, dataset, config, device=device,
                        batch_size=batch_size, oracle=False, limit=limit)


def rng_digest(state):
    hasher = hashlib.sha256()
    hasher.update(canonical(state["python"]))
    hasher.update(state["torch"].numpy().tobytes())
    for item in state.get("cuda") or []:
        hasher.update(item.numpy().tobytes())
    if state.get("mps") is not None:
        hasher.update(state["mps"].numpy().tobytes())
    return hasher.hexdigest()


def state_digest(value):
    hasher = hashlib.sha256()

    def walk(item):
        if isinstance(item, torch.Tensor):
            hasher.update(str(tuple(item.shape)).encode("ascii"))
            hasher.update(str(item.dtype).encode("ascii"))
            hasher.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                hasher.update(canonical(str(key)))
                walk(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)
        else:
            hasher.update(canonical(item))

    walk(value)
    return hasher.hexdigest()


def history_totals(path):
    valid = labels = 0
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        valid += row["valid_tokens"]
        labels += row["ntp_labels"]
    return {"valid_tokens": valid, "ntp_labels": labels}


class JsonlLog:
    """Append-only canonical JSONL with a streaming digest and step ledger."""

    def __init__(self, path, fresh):
        self.path = Path(path)
        self.count = 0
        self.hasher = hashlib.sha256()
        self.last_step = None
        if fresh:
            self.path.write_bytes(b"")
            self.handle = self.path.open("ab")
        else:
            if not self.path.is_file():
                raise QualificationError(f"missing log: {self.path.name}")
            data = self.path.read_bytes()
            self.hasher.update(data)
            for line in data.splitlines():
                value = json.loads(line)
                self.count += 1
                self.last_step = value.get("step")
            self.handle = self.path.open("ab")

    def append(self, value):
        line = canonical(value) + b"\n"
        self.handle.write(line)
        self.hasher.update(line)
        self.count += 1
        self.last_step = value.get("step")

    def digest(self):
        return self.hasher.hexdigest()

    def sync(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def close(self):
        if not self.handle.closed:
            self.handle.close()


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return {"bytes": path.stat().st_size,
            "sha256": sha256_bytes(path.read_bytes())}


def load_checkpoint(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def _identity(dataset, schedule, config, *, phase, backend, dispatch, step,
              history, order, rng_sha):
    return checkpoint_identity(
        dataset, schedule, phase=phase, backend=backend, dispatch=dispatch,
        precision=config["training"]["precision"],
        config_sha256=sha(config), objective=objective_name(config),
        optimizer=config["training"]["optimizer"],
        order_sha256=order.digest(), order_count=order.count,
        history_sha256=history.digest(), history_count=history.count,
        rng_sha256=rng_sha, step=step)


def _verify_checkpoint(state, dataset, schedule, config, *, phase, backend,
                       dispatch, history, order):
    step = state.get("step")
    if type(step) is not int or step != history.last_step \
            or step != order.last_step or step != history.count \
            or step != order.count:
        raise QualificationError("checkpoint log/step ledger mismatch")
    identity = state.get("identity")
    if not isinstance(identity, dict):
        raise QualificationError("checkpoint identity is missing")
    expected = _identity(dataset, schedule, config, phase=phase,
                         backend=backend, dispatch=dispatch, step=step,
                         history=history, order=order,
                         rng_sha=rng_digest(state["rng"]))
    if identity != expected:
        raise QualificationError("checkpoint identity mismatch")
    return identity


def train_run(config, dataset, *, out, batch_size, steps, device,
              checkpoint_interval=64, dispatch=None, resume=False,
              validation_limit=None, probe_steps=()):
    out = Path(out)
    dispatch = dispatch or dispatch_mode()
    if torch.device(device).type == "cuda":
        t50.configure_cuda()
    set_dispatch(dispatch)
    seed = config["training"]["seed"]
    seed_all(seed)
    model, family, optimizer, optimizer_policy, objective = build(config, device)
    schedule = dataset.schedule("train", batch_size, seed)
    checkpoint_path = out / "checkpoint.pt"
    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError("resume requested without checkpoint")
        state = load_checkpoint(checkpoint_path)
        history = JsonlLog(out / "history.jsonl", fresh=False)
        order = JsonlLog(out / "order.jsonl", fresh=False)
        identity = _verify_checkpoint(state, dataset, schedule, config,
                                      phase="train", backend=torch.device(device).type,
                                      dispatch=dispatch, history=history,
                                      order=order)
        start_step = state["step"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        initial = None
        initial_path = out / "validation-initial.json"
        if initial_path.is_file():
            initial = json.loads(initial_path.read_text())
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError("fresh run output must be empty")
        history = JsonlLog(out / "history.jsonl", fresh=True)
        order = JsonlLog(out / "order.jsonl", fresh=True)
        start_step = 0
        initial_digest = parameter_digest(model)
        started = time.perf_counter()
        initial = evaluate(model, dataset, config, device,
                           batch_size=min(batch_size, 8),
                           limit=validation_limit)
        initial["seconds"] = time.perf_counter() - started
        (out / "validation-initial.json").write_text(
            json.dumps(initial, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    rows = []
    checkpoint_stats = {"interval": checkpoint_interval, "writes": 0,
                        "write_seconds": 0.0, "bytes": 0, "last_sha256": None}
    peak_allocated = 0
    peak_reserved = 0
    total_started = time.perf_counter()
    for step in range(start_step, steps):
        data_started = time.perf_counter()
        ids, blocks, meta = schedule.batch(step)
        data_seconds = time.perf_counter() - data_started
        inputs, labels = collate(blocks, device)
        labels_count = int(labels[1].ne(IGNORE).sum())
        valid_count = int(inputs[3].sum())
        t50.sync(device)
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        forward_started = time.perf_counter()
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise FloatingPointError(f"nonfinite objective at step {step + 1}")
        t50.sync(device)
        forward_seconds = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        output.total.backward()
        if not all(torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()
                   if parameter.grad is not None):
            raise FloatingPointError(f"nonfinite gradient at step {step + 1}")
        t50.sync(device)
        backward_seconds = time.perf_counter() - backward_started
        optimizer_started = time.perf_counter()
        optimizer.step()
        t50.sync(device)
        optimizer_seconds = time.perf_counter() - optimizer_started
        assert_post_update_finite(model, optimizer, f"step {step + 1}")
        step_seconds = time.perf_counter() - step_started
        order.append({"step": step + 1, "block_ids": ids,
                      "labels": labels[1].detach().cpu().tolist()})
        row = {"step": step + 1, "block_ids": ids,
               "groups": [item["group_id"] for item in meta],
               "epochs": [item["epoch"] for item in meta],
               "repeats": [item["repeat"] for item in meta],
               "valid_tokens": valid_count, "ntp_labels": labels_count,
               "data_seconds": data_seconds,
               "forward_seconds": forward_seconds,
               "backward_seconds": backward_seconds,
               "optimizer_seconds": optimizer_seconds,
               "step_seconds": step_seconds,
               "objective": float(output.total.detach()),
               "final_ntp": float(output.final_ntp.detach()),
               "balance": float(output.balance.detach())
               if getattr(output, "balance", None) is not None else None,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
               if device == "cuda" else None,
               "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)
               if device == "cuda" else None}
        history.append(row)
        rows.append(row)
        if device == "cuda":
            peak_allocated = max(peak_allocated,
                                 torch.cuda.max_memory_allocated(device))
            peak_reserved = max(peak_reserved,
                                torch.cuda.max_memory_reserved(device))
        if (step + 1) % checkpoint_interval == 0 or step + 1 == steps:
            history.sync()
            order.sync()
            current = _identity(dataset, schedule, config, phase="train",
                                backend=torch.device(device).type,
                                dispatch=dispatch, step=step + 1,
                                history=history, order=order,
                                rng_sha=rng_digest(snapshot_rng(device)))
            state = {"identity": current, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "rng": snapshot_rng(device), "step": step + 1,
                     "history_sha256": history.digest(),
                     "history_count": history.count,
                     "order_sha256": order.digest(),
                     "order_count": order.count}
            started = time.perf_counter()
            info = atomic_checkpoint(checkpoint_path, state)
            checkpoint_stats["writes"] += 1
            checkpoint_stats["write_seconds"] += time.perf_counter() - started
            checkpoint_stats["bytes"] += info["bytes"]
            checkpoint_stats["last_sha256"] = info["sha256"]
    total_seconds = time.perf_counter() - total_started
    history.sync()
    order.sync()
    final_started = time.perf_counter()
    final = evaluate(model, dataset, config, device,
                     batch_size=min(batch_size, 8), limit=validation_limit)
    final["seconds"] = time.perf_counter() - final_started
    (out / "validation-final.json").write_text(
        json.dumps(final, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for step in probe_steps:
        pass
    report = {
        "protocol": PROTOCOL, "phase": "train", "model_family": family,
        "config": config, "config_sha256": sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "corpus_id": dataset.manifest["corpus_id"],
        "batch_size": batch_size, "steps": steps, "start_step": start_step,
        "checkpoint_interval": checkpoint_interval, "seed": seed,
        "device": device, "dispatch": dispatch,
        "precision": config["training"]["precision"],
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32)
        if device == "cuda" else False,
        "deterministic_algorithms": True,
        "parameters": int(sum(value.numel() for value in model.parameters())),
        "optimizer": optimizer_policy,
        "history": rows,
        "total_valid_tokens": sum(row["valid_tokens"] for row in rows),
        "total_ntp_labels": sum(row["ntp_labels"] for row in rows),
        "cumulative_totals": history_totals(out / "history.jsonl"),
        "final_model_digest": parameter_digest(model),
        "final_optimizer_digest": state_digest(optimizer.state_dict()),
        "step_seconds_sum": sum(row["step_seconds"] for row in rows),
        "data_seconds_sum": sum(row["data_seconds"] for row in rows),
        "forward_seconds_sum": sum(row["forward_seconds"] for row in rows),
        "backward_seconds_sum": sum(row["backward_seconds"] for row in rows),
        "optimizer_seconds_sum": sum(row["optimizer_seconds"] for row in rows),
        "checkpoint_stats": checkpoint_stats,
        "validation_initial": initial,
        "validation_final": final,
        "validation_seconds": final.get("seconds", 0.0),
        "order_sha256": order.digest(), "order_count": order.count,
        "history_sha256": history.digest(), "history_count": history.count,
        "peak_cuda_allocated_bytes": peak_allocated or None,
        "peak_cuda_reserved_bytes": peak_reserved or None,
        "rss_max_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "test_blocks_read": False,
        "limitations": [
            "One provisional corpus and one seed; descriptive only.",
            "Analytical MAC accounting is not measured FLOPs.",
            "No test metric, adoption, equivalence or mature-specialization claim.",
        ],
    }
    (out / "run.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    history.close()
    order.close()
    return report


def sparse_work_probe(config, dataset, *, out, device="cuda", batch_size=8):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if torch.device(device).type == "cuda":
        t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, family, _, _, _ = build(config, device)
    schedule = dataset.schedule("train", batch_size, config["training"]["seed"])
    ids, blocks, _ = schedule.batch(0)
    inputs, _ = collate(blocks, device)
    calls = {}
    handles = []
    for name, module in model.named_modules():
        if not name.endswith(".moe"):
            continue
        for index in range(len(module.experts)):
            calls[(name, index)] = 0

            def hook(_module, _args, _output, key=(name, index)):
                calls[key] += 1

            handles.append(module.experts[index].register_forward_hook(hook))
    set_dispatch("grouped")
    with torch.no_grad():
        _, routing = t50.forward_with_routing(model, inputs, config)
    for handle in handles:
        handle.remove()
    pools = {}
    for (key, route) in routing:
        name = f"core.{key[2]}.moe" if key[0] == "C" else f"{key[0]}.{key[1]}.moe"
        pool = pools.setdefault(name, {"tokens": 0,
                                       "selected_per_token": int(
                                           route.selected.shape[1]),
                                       "assignments": [0] * route.probabilities.shape[1],
                                       "weights": []})
        pool["tokens"] += int(route.probabilities.shape[0])
        counts = torch.bincount(route.selected.reshape(-1),
                                minlength=route.probabilities.shape[1])
        pool["assignments"] = [a + int(b) for a, b in zip(pool["assignments"],
                                                          counts)]
        pool["weights"].append(float(route.weights.sum()))
    summary = {}
    for name, pool in pools.items():
        active = [index for index, count in enumerate(pool["assignments"])
                  if count]
        invoked = [index for index in range(len(pool["assignments"]))
                   if calls.get((name, index), 0)]
        selected = sum(pool["assignments"])
        all_experts = pool["tokens"] * len(pool["assignments"])
        summary[name] = {
            "tokens": pool["tokens"],
            "selected_per_token": pool["selected_per_token"],
            "assignments": pool["assignments"],
            "active_experts": active,
            "expert_forward_calls": {str(index): calls[(name, index)]
                                     for index in range(len(pool["assignments"]))},
            "only_active_experts_invoked": sorted(invoked) == sorted(active),
            "selected_expert_rows": selected,
            "all_expert_rows": all_experts,
            "selected_fraction_of_all_experts": selected / all_experts,
        }
    report = {"protocol": PROTOCOL, "phase": "sparse_work_probe",
              "device": device, "batch_size": batch_size,
              "config_sha256": sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "block_ids": ids, "pools": summary,
              "all_pools_only_active": all(item["only_active_experts_invoked"]
                                           for item in summary.values()),
              "test_blocks_read": False}
    (out / "sparse-work.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def resume_check(config, dataset, *, out, device, batch_size,
                 steps=4, checkpoint_interval=1, validation_limit=16):
    out = Path(out)
    if out.exists():
        raise FileExistsError("resume-check output must not exist")
    out.mkdir(parents=True)
    first = train_run(config, dataset, out=out / "resume",
                      batch_size=batch_size, steps=min(2, steps),
                      device=device,
                      checkpoint_interval=checkpoint_interval,
                      dispatch="grouped", validation_limit=validation_limit)
    resumed = train_run(config, dataset, out=out / "resume",
                        batch_size=batch_size, steps=steps, device=device,
                        checkpoint_interval=checkpoint_interval,
                        dispatch="grouped", resume=True,
                        validation_limit=validation_limit)
    full = train_run(config, dataset, out=out / "full",
                     batch_size=batch_size, steps=steps, device=device,
                     checkpoint_interval=checkpoint_interval,
                     dispatch="grouped", validation_limit=validation_limit)
    result = {
        "protocol": PROTOCOL, "phase": "resume_check", "device": device,
        "batch_size": batch_size, "steps": steps,
        "checkpoint_interval": checkpoint_interval,
        "config_sha256": sha(config), "manifest_sha256": dataset.manifest_sha256,
        "first_model_digest": first["final_model_digest"],
        "resumed_model_digest": resumed["final_model_digest"],
        "uninterrupted_model_digest": full["final_model_digest"],
        "resumed_optimizer_digest": resumed["final_optimizer_digest"],
        "uninterrupted_optimizer_digest": full["final_optimizer_digest"],
        "resumed_order_sha256": resumed["order_sha256"],
        "uninterrupted_order_sha256": full["order_sha256"],
        "resumed_cumulative": resumed["cumulative_totals"],
        "uninterrupted_cumulative": full["cumulative_totals"],
        "model_equal": resumed["final_model_digest"]
        == full["final_model_digest"],
        "optimizer_equal": resumed["final_optimizer_digest"]
        == full["final_optimizer_digest"],
        "order_equal": resumed["order_sha256"] == full["order_sha256"],
        "cumulative_equal": resumed["cumulative_totals"]
        == full["cumulative_totals"],
        "test_blocks_read": False,
    }
    result["passed"] = all(result[key] for key in (
        "model_equal", "optimizer_equal", "order_equal", "cumulative_equal"))
    (out / "resume-check.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not result["passed"]:
        raise QualificationError("CUDA resume check failed")
    return result


def select_training_steps(dataset, batch_size, seed, limit=MAX_STEPS):
    schedule = dataset.schedule("train", batch_size, seed)
    labels = 0
    steps = 0
    for step in range(min(limit, schedule.batches_per_epoch)):
        _, blocks, _ = schedule.batch(step)
        batch_labels = sum(sum(value != IGNORE for value in block["labels"][1])
                           for block in blocks)
        if labels + batch_labels > MAX_NTP_LABELS:
            break
        labels += batch_labels
        steps += 1
    return steps, labels


def _capture_routes(model, inputs, config):
    with torch.no_grad():
        _, routing = t50.forward_with_routing(model, inputs, config)
    return routing


def _route_equal(left, right):
    if left is None or right is None:
        return left is right
    if len(left) != len(right):
        return False
    for (left_key, left_route), (right_key, right_route) in zip(left, right):
        if left_key != right_key:
            return False
        for name in ("indices", "probabilities", "selected", "weights"):
            if not torch.equal(getattr(left_route, name),
                               getattr(right_route, name)):
                return False
    return True


def _grads(model):
    return {name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None}


def _relative(left, right):
    return float((left - right).norm()) / max(float(right.norm()), 1e-12)


def candidate_preflight(config, dataset, *, device, batch_size, out,
                        steps=2):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if torch.device(device).type == "cuda":
        t50.configure_cuda()
    seed_all(config["training"]["seed"])
    reference, family, reference_optimizer, _, objective = build(config, device)
    state = {key: value.detach().clone()
             for key, value in reference.state_dict().items()}
    candidate, _, candidate_optimizer, _, _ = build(config, device)
    candidate.load_state_dict(state)
    schedule = dataset.schedule("train", batch_size, config["training"]["seed"])
    ids, blocks, _ = schedule.batch(0)
    inputs, labels = collate(blocks, device)
    set_dispatch("reference")
    reference_logits, reference_routes = t50.forward_with_routing(
        reference, inputs, config)
    reference_loss = objective(reference, inputs, labels)
    reference_loss.total.backward()
    reference_grads = _grads(reference)
    set_dispatch("grouped")
    candidate_logits, candidate_routes = t50.forward_with_routing(
        candidate, inputs, config)
    candidate_loss = objective(candidate, inputs, labels)
    candidate_loss.total.backward()
    candidate_grads = _grads(candidate)
    route_equal = _route_equal(reference_routes, candidate_routes)
    logits_abs = float((reference_logits - candidate_logits).detach().abs().max())
    logits_close = torch.allclose(reference_logits, candidate_logits,
                                  atol=1e-5, rtol=1e-5)
    grad_names = sorted(set(reference_grads) | set(candidate_grads))
    grad_rel = {}
    for name in grad_names:
        if name not in reference_grads or name not in candidate_grads:
            grad_rel[name] = None
        else:
            grad_rel[name] = _relative(candidate_grads[name],
                                       reference_grads[name])
    grad_ok = all(value is not None and value <= 1e-4
                  for value in grad_rel.values())
    inactive = []
    reference_modules = dict(reference.named_modules())
    candidate_modules = dict(candidate.named_modules())
    for name in sorted(reference_modules):
        if not name.endswith(".moe"):
            continue
        for index in range(len(reference_modules[name].experts)):
            left = reference_modules[f"{name}.experts.{index}"]
            right = candidate_modules[f"{name}.experts.{index}"]
            left_used = any(parameter.grad is not None
                            for parameter in left.parameters())
            right_used = any(parameter.grad is not None
                             for parameter in right.parameters())
            if left_used != right_used:
                inactive.append({"module": name, "expert": index,
                                 "reference": left_used,
                                 "candidate": right_used})
    reference_optimizer.step()
    candidate_optimizer.step()
    step_rel = {name: _relative(candidate.state_dict()[name].float(),
                                reference.state_dict()[name].float())
                for name in reference.state_dict()}
    step_ok = all(value <= 1e-5 for value in step_rel.values())
    result = {
        "protocol": PROTOCOL, "phase": "candidate_preflight",
        "device": device, "batch_size": batch_size, "step": 1,
        "config_sha256": sha(config), "manifest_sha256": dataset.manifest_sha256,
        "block_ids": ids, "routes_exact": route_equal,
        "logits_max_abs": logits_abs, "logits_close_1e-5": logits_close,
        "grad_relative_l2": grad_rel, "grad_relative_l2_max":
        max((value for value in grad_rel.values() if value is not None),
            default=None),
        "grad_close_1e-4": grad_ok, "inactive_expert_mismatches": inactive,
        "inactive_experts_preserved": not inactive,
        "step_relative_l2_max": max(step_rel.values(), default=None),
        "step_close_1e-5": step_ok,
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32)
        if device == "cuda" else False,
        "dispatch_reference": "reference", "dispatch_candidate": "grouped",
        "test_blocks_read": False,
    }
    result["passed"] = bool(route_equal and logits_close and grad_ok
                            and not inactive and step_ok)
    (out / "candidate-preflight.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not result["passed"]:
        raise QualificationError("grouped sparse candidate preflight failed")
    return result


class _ModuleTimer:
    def __init__(self, model):
        self.records = []
        self.handles = []
        categories = ((GatedDeltaNet, "gdn"), (GQA, "attention"),
                      (SparseFFN, "moe"))
        for module_name, module in model.named_modules():
            category = next((name for cls, name in categories
                             if isinstance(module, cls)), None)
            if category is None:
                continue
            pre = module.register_forward_pre_hook(
                self._pre(category), with_kwargs=False)
            post = module.register_forward_hook(
                self._post(category), with_kwargs=False)
            self.handles.extend((pre, post))

    def _pre(self, category):
        def hook(module, args):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            module._splot_profile_start = start
        return hook

    def _post(self, category):
        def hook(module, args, output):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            start = getattr(module, "_splot_profile_start", None)
            if start is not None:
                self.records.append((category, start, end))
        return hook

    def totals(self):
        result = {"gdn": 0.0, "attention": 0.0, "moe": 0.0}
        for category, start, end in self.records:
            result[category] += start.elapsed_time(end) / 1000.0
        self.records.clear()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _kernel_bucket(name):
    lowered = name.lower()
    if "optimizer" in lowered or "muon" in lowered or "adam" in lowered:
        return "optimizer"
    if any(token in lowered for token in ("index_add", "index_select",
                                          "index_copy", "gather", "scatter",
                                          "nonzero", "argsort", "bincount")):
        return "moe_indexing"
    if any(token in lowered for token in ("sgemm", "cutlass", "aten::mm",
                                          "aten::bmm", "aten::addmm",
                                          "gemm")):
        return "gemm"
    if any(token in lowered for token in ("sdpa", "flash", "attention")):
        return "attention"
    if any(token in lowered for token in ("elementwise", "aten::mul",
                                          "aten::add", "silu", "aten::copy")):
        return "elementwise"
    if any(token in lowered for token in ("reduce", "softmax", "sum",
                                          "mean", "logsumexp")):
        return "reduction"
    if any(token in lowered for token in ("memcpy", "memset")):
        return "copy"
    return "other"


def _profile_kernels(prof):
    events = list(prof.events())
    buckets = {}
    kernels = 0
    syncs = 0
    indices = 0
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels += 1
            microseconds = float(getattr(event, "self_device_time_total", 0.0))
            bucket = _kernel_bucket(event.name)
            item = buckets.setdefault(bucket, {"count": 0, "device_ms": 0.0})
            item["count"] += 1
            item["device_ms"] += microseconds / 1000.0
        name = event.name
        if "cudaDeviceSynchronize" in name or "cudaStreamSynchronize" in name:
            syncs += 1
        if any(token in name for token in ("index_add", "index_select",
                                           "nonzero", "argsort")):
            indices += 1
    return {"kernel_count": kernels, "sync_count": syncs,
            "index_op_count": indices,
            "buckets": {key: {"count": value["count"],
                              "device_ms": round(value["device_ms"], 6)}
                        for key, value in sorted(buckets.items())}}


def profile_run(config, dataset, *, out, device, batch_size=8, updates=6,
                warmup=2, profiled_steps=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if torch.device(device).type == "cuda":
        t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, family, optimizer, optimizer_policy, objective = build(config, device)
    schedule = dataset.schedule("train", batch_size, config["training"]["seed"])
    mode = dispatch_mode()
    set_dispatch(mode)
    timer = _ModuleTimer(model)
    model.train()
    for step in range(warmup):
        _, blocks, _ = schedule.batch(step)
        inputs, labels = collate(blocks, device)
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        output.total.backward()
        optimizer.step()
    t50.sync(device)
    timer.totals()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    for step in range(warmup, warmup + updates):
        data_started = time.perf_counter()
        ids, blocks, _ = schedule.batch(step)
        data_seconds = time.perf_counter() - data_started
        inputs, labels = collate(blocks, device)
        t50.sync(device)
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        forward_started = time.perf_counter()
        output = objective(model, inputs, labels)
        t50.sync(device)
        forward_seconds = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        output.total.backward()
        t50.sync(device)
        backward_seconds = time.perf_counter() - backward_started
        optimizer_started = time.perf_counter()
        optimizer.step()
        t50.sync(device)
        optimizer_seconds = time.perf_counter() - optimizer_started
        total_seconds = time.perf_counter() - step_started
        modules = timer.totals()
        rows.append({"step": step + 1, "data_seconds": data_seconds,
                     "forward_seconds": forward_seconds,
                     "backward_seconds": backward_seconds,
                     "optimizer_seconds": optimizer_seconds,
                     "step_seconds": total_seconds,
                     "forward_gdn_seconds": modules["gdn"],
                     "forward_attention_seconds": modules["attention"],
                     "forward_moe_seconds": modules["moe"],
                     "forward_other_seconds": max(
                         0.0, forward_seconds - sum(modules.values())),
                     "valid_tokens": int(inputs[3].sum()),
                     "ntp_labels": int(labels[1].ne(IGNORE).sum())})
    profile_result = None
    if profiled_steps:
        from torch.profiler import ProfilerActivity, profile
        step = warmup + updates
        _, blocks, _ = schedule.batch(step)
        inputs, labels = collate(blocks, device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=False, profile_memory=False,
                     with_modules=False) as prof:
            optimizer.zero_grad(set_to_none=True)
            output = objective(model, inputs, labels)
            output.total.backward()
            optimizer.step()
            t50.sync(device)
        profile_result = _profile_kernels(prof)
    timer.close()
    peak_allocated = torch.cuda.max_memory_allocated(device) \
        if device == "cuda" else None
    peak_reserved = torch.cuda.max_memory_reserved(device) \
        if device == "cuda" else None
    totals = {key: sum(row[key] for row in rows) for key in (
        "data_seconds", "forward_seconds", "backward_seconds",
        "optimizer_seconds", "step_seconds", "forward_gdn_seconds",
        "forward_attention_seconds", "forward_moe_seconds",
        "forward_other_seconds")}
    report = {
        "protocol": PROTOCOL, "phase": "dispatch_profile",
        "device": device, "dispatch": mode, "batch_size": batch_size,
        "updates": updates, "warmup_updates": warmup,
        "profiled_steps": profiled_steps,
        "total_complete_updates": updates + warmup + profiled_steps,
        "config_sha256": sha(config), "manifest_sha256": dataset.manifest_sha256,
        "family": family, "optimizer": optimizer_policy,
        "rows": rows, "totals": totals,
        "mean_step_seconds": statistics.mean(row["step_seconds"] for row in rows),
        "median_step_seconds": statistics.median(row["step_seconds"] for row in rows),
        "labels_per_second": sum(row["ntp_labels"] for row in rows)
        / totals["step_seconds"],
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "vram_total_bytes": torch.cuda.get_device_properties(0).total_memory
        if device == "cuda" else None,
        "profiler": profile_result,
        "test_blocks_read": False,
        "limitations": [
            "Forward module timings are inclusive CUDA-event durations; backward "
            "is measured as a phase and kernel buckets are name-based.",
            "Kernel counts are profiler observations, not a hardware counter claim.",
        ],
    }
    (out / "profile.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def _final(report):
    value = report["validation_final"]["total"]
    return {"mean_nll": value["mean_nll"], "content_bpb": value["content_bpb"],
            "ordinary_ntp_labels": value["ordinary_ntp_labels"],
            "by_domain_language":
            report["validation_final"].get("by_domain_language", {})}


def compare_matched(reference, candidate, *, dense_historical=None):
    if reference["order_sha256"] != candidate["order_sha256"]:
        raise QualificationError("reference/candidate order mismatch")
    if reference["total_ntp_labels"] != candidate["total_ntp_labels"]:
        raise QualificationError("reference/candidate label mismatch")
    ref_final = _final(reference)
    cand_final = _final(candidate)
    bpb_delta = cand_final["content_bpb"] - ref_final["content_bpb"]
    speedup = 1.0 - candidate["step_seconds_sum"] / reference["step_seconds_sum"]
    per_domain = {}
    for entity, value in cand_final["by_domain_language"].items():
        reference_value = ref_final["by_domain_language"].get(entity)
        if reference_value is None:
            continue
        per_domain[entity] = {
            "reference_bpb": reference_value["content_bpb"],
            "candidate_bpb": value["content_bpb"],
            "delta_bpb": value["content_bpb"] - reference_value["content_bpb"],
            "labels": value["content_labels"],
        }
    return {
        "protocol": PROTOCOL, "phase": "matched_learning",
        "reference": {"dispatch": reference["dispatch"],
                      "steps": reference["steps"],
                      "batch_size": reference["batch_size"],
                      "total_ntp_labels": reference["total_ntp_labels"],
                      "step_seconds_sum": reference["step_seconds_sum"],
                      "labels_per_second": reference["total_ntp_labels"]
                      / reference["step_seconds_sum"],
                      "peak_cuda_reserved_bytes":
                      reference["peak_cuda_reserved_bytes"],
                      "final": ref_final},
        "candidate": {"dispatch": candidate["dispatch"],
                      "steps": candidate["steps"],
                      "batch_size": candidate["batch_size"],
                      "total_ntp_labels": candidate["total_ntp_labels"],
                      "step_seconds_sum": candidate["step_seconds_sum"],
                      "labels_per_second": candidate["total_ntp_labels"]
                      / candidate["step_seconds_sum"],
                      "peak_cuda_reserved_bytes":
                      candidate["peak_cuda_reserved_bytes"],
                      "final": cand_final},
        "matched_order": True, "matched_labels": True,
        "candidate_minus_reference_bpb": bpb_delta,
        "speedup_fraction": speedup,
        "speed_gate_20pct": speedup >= 0.20,
        "bpb_divergence_gate_0.01": abs(bpb_delta) <= 0.01,
        "per_domain": per_domain,
        "dense_historical": dense_historical,
        "note": ("One provisional corpus and one seed; descriptive only. "
                 "Dense values are historical T0050 controls, not rerun here. "
                 "No significance, equivalence, adoption or causal claim."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--dataset-root", required=True, type=Path)
    base.add_argument("--manifest-sha256", required=True)
    base.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    base.add_argument("--out", required=True, type=Path)

    p = sub.add_parser("steps", parents=[base])
    p.add_argument("--batch-size", type=int, default=8)

    p = sub.add_parser("preflight", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)

    p = sub.add_parser("profile", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--updates", type=int, default=6)

    p = sub.add_parser("train", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--checkpoint-interval", type=int, default=64)
    p.add_argument("--dispatch", choices=("reference", "grouped", "dense"),
                   default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--validation-limit", type=int, default=None)

    p = sub.add_parser("sparse-work", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)

    p = sub.add_parser("resume-check", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)

    p = sub.add_parser("paired", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--checkpoint-interval", type=int, default=64)

    args = parser.parse_args()
    dataset = V3Dataset.open(args.dataset_root, args.manifest_sha256)
    dataset.verify_all_shards()
    if args.command == "steps":
        steps, labels = select_training_steps(dataset, args.batch_size, 42)
        print(json.dumps({"batch_size": args.batch_size, "steps": steps,
                          "ntp_labels": labels,
                          "batches_per_epoch": dataset.schedule(
                              "train", args.batch_size, 42).batches_per_epoch},
                         indent=2))
        return
    if args.command == "preflight":
        result = candidate_preflight(load_config(args.config), dataset,
                                     device=args.device,
                                     batch_size=args.batch_size,
                                     out=args.out)
        print(json.dumps({key: result[key] for key in (
            "routes_exact", "logits_max_abs", "grad_relative_l2_max",
            "grad_close_1e-4", "inactive_experts_preserved",
            "step_relative_l2_max", "passed")}, indent=2))
        return
    config = load_config(args.config)
    if args.command == "profile":
        result = profile_run(config, dataset, out=args.out, device=args.device,
                             batch_size=args.batch_size, updates=args.updates)
        print(json.dumps({"dispatch": result["dispatch"],
                          "updates": result["updates"],
                          "totals": result["totals"],
                          "profiler": result["profiler"]}, indent=2))
        return
    if args.command == "sparse-work":
        result = sparse_work_probe(config, dataset, out=args.out,
                                   device=args.device,
                                   batch_size=args.batch_size)
        print(json.dumps({"all_pools_only_active":
                          result["all_pools_only_active"],
                          "pools": {key: value["selected_fraction_of_all_experts"]
                                    for key, value in result["pools"].items()}},
                         indent=2))
        return
    if args.command == "resume-check":
        result = resume_check(config, dataset, out=args.out, device=args.device,
                              batch_size=args.batch_size, steps=args.steps)
        print(json.dumps({key: result[key] for key in (
            "model_equal", "optimizer_equal", "order_equal",
            "cumulative_equal", "passed")}, indent=2))
        return
    if args.command == "train":
        steps = args.steps or select_training_steps(dataset, args.batch_size, 42)[0]
        report = train_run(config, dataset, out=args.out,
                           batch_size=args.batch_size, steps=steps,
                           device=args.device,
                           checkpoint_interval=args.checkpoint_interval,
                           dispatch=args.dispatch, resume=args.resume,
                           validation_limit=args.validation_limit)
        print(json.dumps({"steps": report["steps"],
                          "dispatch": report["dispatch"],
                          "total_ntp_labels": report["total_ntp_labels"],
                          "final": report["validation_final"]["total"]},
                         indent=2))
        return
    if args.command == "paired":
        steps = args.steps or select_training_steps(dataset, args.batch_size, 42)[0]
        reference = train_run(config, dataset, out=args.out / "reference",
                              batch_size=args.batch_size, steps=steps,
                              device=args.device,
                              checkpoint_interval=args.checkpoint_interval,
                              dispatch="reference")
        candidate = train_run(config, dataset, out=args.out / "candidate",
                              batch_size=args.batch_size, steps=steps,
                              device=args.device,
                              checkpoint_interval=args.checkpoint_interval,
                              dispatch="grouped")
        report = compare_matched(reference, candidate)
        (args.out / "paired-analysis.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps({"matched_order": report["matched_order"],
                          "reference": report["reference"]["final"],
                          "candidate": report["candidate"]["final"],
                          "bpb_delta": report["candidate_minus_reference_bpb"],
                          "speedup_fraction": report["speedup_fraction"]},
                         indent=2))
        return
    raise SystemExit("unknown command")


if __name__ == "__main__":
    main()
