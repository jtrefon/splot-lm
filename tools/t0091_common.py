"""T0091 actual SPLOT Nano pass-specific-routing helpers.

Authored bilingual packed fixtures are synthetic token ranges only.  They are
not corpus, language or semantic-specialization evidence.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        optimizer_state_inventory)
from splot import DenseConfig, RecurrentConfig, SPLOTLM
from splot.conditional_memory import MemoryConfig, SparseRowAdamW
from splot.moe import SparseFFN
from splot.mtp import training_objective
from splot.splot_memory import SPLOTMemoryLM
from t0080_common import model_digest, rng_digest


def load_config(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text())
    required = {"dense", "recurrence", "expert_intermediate", "training"}
    if not isinstance(value, dict) or not required <= set(value):
        raise ValueError("invalid T0091 config")
    pass_routers = value.get("pass_routers", 1)
    if type(pass_routers) is not int or pass_routers not in (1, 2):
        raise ValueError("pass_routers must be 1 or 2")
    value["pass_routers"] = pass_routers
    return value


def memory_config(config: dict) -> MemoryConfig | None:
    value = config.get("memory")
    if value is None or value.get("enabled") is False:
        return None
    if not isinstance(value, dict) or value.get("enabled") is not True:
        raise ValueError("invalid memory config")
    fields = {key: item for key, item in value.items() if key != "enabled"}
    fields["orders"] = tuple(fields.get("orders", (2, 3)))
    fields["special_ids"] = tuple(fields.get("special_ids", (0, 1, 2, 3, 4, 5, 6, 7)))
    return MemoryConfig(**fields)


def _config_objects(config: dict):
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    return dense, recurrence


def build_baseline(config: dict, *, seed: int = 0, device: str = "cpu",
                   pass_routers: int | None = None) -> SPLOTLM:
    if pass_routers is None:
        pass_routers = config.get("pass_routers", 1)
    torch.manual_seed(seed)
    random.seed(seed)
    _, recurrence = _config_objects(config)
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"],
                    pass_routers=pass_routers)
    return model.to(device)


def build_m0(config: dict, *, seed: int = 0, device: str = "cpu",
             pass_routers: int | None = None,
             memory: bool = True) -> SPLOTMemoryLM:
    if pass_routers is None:
        pass_routers = config.get("pass_routers", 1)
    torch.manual_seed(seed)
    random.seed(seed)
    _, recurrence = _config_objects(config)
    model = SPLOTMemoryLM(
        recurrence, expert_intermediate=config["expert_intermediate"],
        memory_config=memory_config(config) if memory else None,
        pass_routers=pass_routers)
    return model.to(device)


def make_bilingual_packed_batch(
        length: int, batch: int, *, vocab: int = 16384, seed: int = 0,
        split: int | None = None) -> tuple[tuple[torch.Tensor, ...], dict]:
    """Authored packed documents with two disjoint synthetic token ranges.

    The range label is an arbitrary fixture grouping, not a language or
    semantic claim.  BOS/EOS, padding, document IDs and shifted labels follow
    the same packer rules as the actual-data contract.
    """
    if type(length) is not int or length < 24:
        raise ValueError("packed fixture needs length >= 24")
    if type(batch) is not int or batch < 1:
        raise ValueError("packed fixture needs batch >= 1")
    if split is None:
        split = 8 + (vocab - 8) // 2
    if not 9 < split < vocab:
        raise ValueError("invalid synthetic token split")
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.zeros((batch, length), dtype=torch.long)
    document_ids = torch.full((batch, length), -1, dtype=torch.long)
    position_ids = torch.zeros((batch, length), dtype=torch.long)
    valid = torch.zeros((batch, length), dtype=torch.bool)
    plans = [[(0, length - 9), (1, 9)]]
    if batch > 1:
        plans.append([(2, length - 17), (3, 9)])
    for row in range(batch):
        start = 0
        row_plan = plans[row] if row < len(plans) else plans[-1]
        for document, size in row_plan:
            if size < 3:
                raise ValueError("document too short")
            stop = start + size
            high = start + size - 1
            input_ids[row, start] = 1
            input_ids[row, stop - 1] = 2
            if size > 2:
                low, high_token = ((8, split) if document % 2 == 0
                                   else (split, vocab))
                # Keep the authored generator sequence independent of the
                # chosen range so the two labels share no hidden seed stream.
                values = torch.randint(0, high_token - low,
                                       (size - 2,), generator=generator)
                input_ids[row, start + 1:stop - 1] = values + low
            document_ids[row, start:stop] = row * 10 + document
            position_ids[row, start:stop] = torch.arange(size)
            valid[row, start:stop] = True
            start = stop
    labels = {1: torch.full_like(input_ids, -100),
              2: torch.full_like(input_ids, -100)}
    for row in range(batch):
        for index in range(length):
            if not bool(valid[row, index]):
                continue
            for offset in (1, 2):
                target = index + offset
                if (target < length and bool(valid[row, target])
                        and int(document_ids[row, target])
                        == int(document_ids[row, index])
                        and int(position_ids[row, target])
                        == int(position_ids[row, index]) + offset):
                    labels[offset][row, index] = input_ids[row, target]
    return (input_ids, document_ids, position_ids, valid), labels


def _digest_value(value, digest) -> None:
    if isinstance(value, torch.Tensor):
        digest.update(b"tensor")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict")
        for key in sorted(value, key=str):
            digest.update(str(key).encode("utf-8"))
            _digest_value(value[key], digest)
    elif isinstance(value, (list, tuple)):
        digest.update(b"seq")
        for item in value:
            _digest_value(item, digest)
    else:
        digest.update(repr(value).encode("utf-8"))


def optimizer_digest(optimizer) -> str:
    digest = hashlib.sha256()
    _digest_value(optimizer.state_dict(), digest)
    return digest.hexdigest()


def sparse_state_bytes(optimizer: SparseRowAdamW) -> dict:
    return optimizer.inventory()


def move_optimizer_state(optimizer, device: str) -> None:
    groups = ((optimizer.muon, optimizer.adamw)
              if hasattr(optimizer, "muon") and hasattr(optimizer, "adamw")
              else (optimizer,))
    for group in groups:
        for state in group.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)


def batch_digest(inputs, labels) -> str:
    digest = hashlib.sha256()
    _digest_value(inputs, digest)
    _digest_value(labels, digest)
    return digest.hexdigest()


def build_optimizers(model, config: dict):
    base, policy = build_optimizer(model, config["training"])
    memory = getattr(model, "memory", None)
    if memory is None:
        return base, None, policy
    sparse = SparseRowAdamW(
        memory.table,
        lr=config["training"].get("memory_lr", 0.003),
        betas=tuple(config["training"].get("memory_betas", (0.9, 0.999))),
        eps=config["training"].get("memory_eps", 1e-8),
        weight_decay=config["training"].get("memory_weight_decay", 0.0))
    return base, sparse, policy


def train_step(model, base_optimizer, sparse_optimizer, step: int,
               config: dict, *, seed: int = 0, clip: float = 1.0,
               device: str = "cpu") -> dict:
    """One actual native A2 step, including any opt-in M0 transaction."""
    model.train()
    inputs, labels = make_bilingual_packed_batch(
        config["training"]["sequence_length"],
        config["training"]["batch_size"], vocab=config["dense"]["vocab_size"],
        seed=seed * 100003 + step)
    inputs = tuple(tensor.to(device) for tensor in inputs)
    labels = {key: value.to(device) for key, value in labels.items()}
    base_optimizer.zero_grad(set_to_none=True)
    data_digest = batch_digest(inputs, labels)
    handle = None
    memory = getattr(model, "memory", None)
    try:
        objective = training_objective(
            model, inputs, labels, mode=config["training"]["mode"],
            loops=config["training"]["loops"],
            depth_weight=config["training"]["depth_weight"],
            offset_weight=config["training"]["offset_weight"],
            balance_weight=config["training"]["balance_weight"])
        if not bool(torch.isfinite(objective.total)):
            raise FloatingPointError(f"non-finite objective at step {step}")
        if memory is not None:
            handle = memory.pending_handle
            if handle is None:
                raise RuntimeError("memory forward did not create a handle")
        objective.total.backward()
        finite = all(parameter.grad is None
                     or bool(torch.isfinite(parameter.grad).all())
                     for parameter in model.parameters())
        if not finite:
            raise FloatingPointError(f"non-finite gradient at step {step}")
        prepared = None
        table_grads = {}
        if memory is not None:
            table_grads = memory.compact_row_grads(handle)
            prepared = sparse_optimizer.prepare(table_grads)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        base_optimizer.step()
        if prepared is not None:
            sparse_optimizer.apply(prepared)
            memory.clear_compact_grads(handle)
            handle = None
        assert_optimizer_state_finite(base_optimizer, stage=f"step {step}")
        sparse_bytes = (sparse_state_bytes(sparse_optimizer)
                        if sparse_optimizer is not None else None)
        if sparse_bytes is not None and not sparse_bytes["finite"]:
            raise FloatingPointError("nonfinite sparse optimizer state")
    except BaseException:
        if (handle is not None and memory is not None
                and memory.pending_handle is handle):
            memory.abort_compact_grads(handle)
        raise
    return {
        "step": step,
        "loss": float(objective.total.detach()),
        "final_ntp": float(objective.final_ntp.detach()),
        "offset2": float(objective.offset2.detach()),
        "balance": float(objective.balance.detach()),
        "grad_norm": float(norm),
        "selected_rows": len(table_grads),
        "sparse_state_rows": (sparse_bytes["rows"]
                              if sparse_bytes is not None else 0),
        "sparse_state_bytes": (sparse_bytes["bytes"]
                               if sparse_bytes is not None else 0),
        "data_digest": data_digest,
        "memory_stats": (model.memory_stats()
                         if memory is not None else None),
        "routing": route_report(getattr(objective, "routing", ())),
    }


def route_report(records) -> dict:
    """Per-pass route diagnostics plus physical-pool balance accounting."""
    if not records:
        return {"passes": {}, "physical_balance": None,
                "active_macs": 0, "assignments": 0}
    from splot.moe import balance_loss
    by_pass = {}
    for key, route in records:
        stage, logical_pass, block = key
        if route.selected.numel() == 0:
            continue
        entry = by_pass.setdefault(logical_pass, {
            "assignments": 0, "tokens": 0, "entropy_sum": 0.0,
            "blocks": 0, "selected": {}})
        entry["assignments"] += int(route.selected.numel())
        entry["tokens"] += int(route.probabilities.shape[0])
        entry["blocks"] += 1
        entry["entropy_sum"] += float(
            (-torch.special.xlogy(route.probabilities,
                                  route.probabilities).sum(-1).sum()))
        for value, count in zip(*torch.unique(route.selected,
                                              return_counts=True)):
            entry["selected"][int(value)] = (
                entry["selected"].get(int(value), 0) + int(count))
    result = {}
    for logical_pass, entry in sorted(by_pass.items()):
        tokens = entry["tokens"]
        result[str(logical_pass)] = {
            "assignments": entry["assignments"],
            "tokens": tokens,
            "blocks": entry["blocks"],
            "entropy": (entry["entropy_sum"] / max(1, tokens)
                        if tokens else None),
            "load": [entry["selected"].get(index, 0)
                     for index in range(max(entry["selected"]) + 1)],
        }
    return {
        "passes": result,
        "physical_balance": float(balance_loss(records)),
        "assignments": sum(entry["assignments"] for entry in by_pass.values()),
        "tokens": sum(entry["tokens"] for entry in by_pass.values()),
    }


def summarize(model, base_optimizer, sparse_optimizer, losses, step,
              policy, config) -> dict:
    memory = getattr(model, "memory", None)
    return {
        "step": step,
        "losses": losses,
        "model_digest": model_digest(model),
        "optimizer_digest": optimizer_digest(base_optimizer),
        "sparse_optimizer_digest": (optimizer_digest(sparse_optimizer)
                                    if sparse_optimizer is not None else None),
        "rng_digest": rng_digest(),
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "autograd_trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad),
        "optimizer_updated_parameter_count": (
            sum(parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad)
            + (model.memory.table_parameter_count()
               if memory is not None else 0)),
        "table_parameter_count": (model.memory.table_parameter_count()
                                  if memory is not None else 0),
        "memory_config_id": (model.memory_addresser.config_id
                             if memory is not None else None),
        "memory_stats": (model.memory_stats()
                         if memory is not None else None),
        "optimizer_policy": policy,
        "optimizer_inventory": optimizer_state_inventory(base_optimizer),
        "sparse_optimizer_inventory": (
            sparse_state_bytes(sparse_optimizer)
            if sparse_optimizer is not None else None),
        "config": config,
        "pass_routers": model.pass_routers,
    }


def save_checkpoint(path, model, base_optimizer, sparse_optimizer, step,
                    config) -> None:
    payload = {
        "model": model.state_dict(),
        "base_optimizer": base_optimizer.state_dict(),
        "sparse_optimizer": (sparse_optimizer.state_dict()
                             if sparse_optimizer is not None else None),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "step": step,
        "config": config,
        "pass_routers": model.pass_routers,
    }
    if getattr(model, "memory", None) is not None:
        payload.update({
            "memory_config_id": model.memory_addresser.config_id,
            "memory_stats": model.memory_counters(),
            "memory_transaction_stats": model.memory.transaction_stats(),
        })
    torch.save(payload, path)


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model", "base_optimizer", "sparse_optimizer", "torch_rng",
                "python_rng", "step", "config", "pass_routers"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid T0091 checkpoint")
    payload.setdefault("memory_transaction_stats", {})
    torch.set_rng_state(payload["torch_rng"])
    random.setstate(payload["python_rng"])
    return payload


def pass_router_parameters(model):
    return {name: parameter for name, parameter in model.named_parameters()
            if name.endswith(".moe.pass_router.weight")}


def assert_pass_router_structure(model) -> dict:
    """Validate the four physical core clones without duplicating experts."""
    routers = pass_router_parameters(model)
    if model.pass_routers != 2:
        raise ValueError("expected enabled pass routers")
    if len(routers) != 4:
        raise ValueError(f"expected four pass routers, found {len(routers)}")
    expert_tensors = 0
    shared_tensors = 0
    for module in model.modules():
        if isinstance(module, SparseFFN):
            expert_tensors += sum(parameter.numel()
                                  for expert in module.experts
                                  for parameter in expert.parameters())
            shared_tensors += sum(parameter.numel()
                                  for parameter in module.shared.parameters())
    total_router = sum(parameter.numel() for parameter in routers.values())
    if total_router != 12288:
        raise ValueError(f"pass-router parameter count {total_router}")
    return {"pass_routers": len(routers),
            "pass_router_parameters": total_router,
            "routed_expert_parameters": expert_tensors,
            "shared_expert_parameters": shared_tensors,
            "shapes": sorted({tuple(parameter.shape)
                              for parameter in routers.values()})}
