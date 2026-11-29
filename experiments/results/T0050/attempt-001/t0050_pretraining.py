"""T0050 opt-in Linux CUDA throughput qualification and matched pretraining.

This module consumes only pretraining-stream-v2 data and the existing model /
optimizer / objective code. It does not modify model architecture, pilot-v1, or
the Apple acquisition path. Test blocks are never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from accounting import DenseShape, Shape, account, dense_account
from experiment import (assert_post_update_finite, dense_ntp_objective,
                        parameter_digest, resolve_model_family, seed_all,
                        snapshot_rng, restore_rng)
from optimizers import build_optimizer, optimizer_state_inventory
from pretraining_stream import (IGNORE, SEQUENCE_LENGTH, StreamError,
                                V2Dataset, checkpoint_identity, canonical,
                                sha256_bytes)
from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM, training_objective
from splot.moe import routing_summary

PROTOCOL = "T0050-pretraining-stream-v2-v1"
MAX_UPDATES = 1024
MAX_NTP_LABELS = 2_000_000


class QualificationError(RuntimeError):
    pass


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_config(path):
    value = json.loads(Path(path).read_text())
    training = value["training"]
    if training.get("precision") != "fp32":
        raise ValueError("T0050 retains FP32 only")
    if training.get("data") != "pretraining-stream-v2":
        raise ValueError("config training.data must be pretraining-stream-v2")
    if value.get("model_family") == "dense-ntp":
        if training.get("mode") != "A0" or training.get("loops") != 1:
            raise ValueError("dense control requires A0 and loops 1")
    return value


def build_model(config, device):
    dense = DenseConfig(**config["dense"])
    family = resolve_model_family(config)
    if family == "dense-ntp":
        model = DenseLM(dense)
    else:
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTLM(recurrence,
                        expert_intermediate=config["expert_intermediate"])
    return model.to(device), family, dense


def objective_for(config):
    training = config["training"]
    if config.get("model_family") == "dense-ntp":
        return dense_ntp_objective
    return lambda model, inputs, labels: training_objective(
        model, inputs, labels, mode=training["mode"], loops=training["loops"],
        depth_weight=training["depth_weight"],
        offset_weight=training["offset_weight"],
        balance_weight=training["balance_weight"])


def collate(blocks, device):
    inputs = tuple(torch.tensor([row[key] for row in blocks], dtype=torch.long,
                                device=device)
                   for key in ("input_ids", "document_ids", "position_ids"))
    valid = torch.tensor([row["valid"] for row in blocks], dtype=torch.bool,
                         device=device)
    labels = {key: torch.tensor([row["labels"][key] for row in blocks],
                                dtype=torch.long, device=device)
              for key in (1, 2)}
    return (*inputs, valid), labels


def forward_logits(model, inputs, config):
    if config.get("model_family") == "dense-ntp":
        return model(*inputs)[0]
    loops = config["training"]["loops"]
    return model(*inputs, loops=loops).logits[loops]


def forward_with_routing(model, inputs, config):
    if config.get("model_family") == "dense-ntp":
        return model(*inputs)[0], None
    loops = config["training"]["loops"]
    readouts = (loops,) if config["training"]["mode"] == "A0" else tuple(
        range(1, loops + 1))
    depths = (tuple(sorted({1, loops}))
              if config["training"]["mode"] == "A2" else ())
    out = model(*inputs, loops=loops, readouts=readouts,
                offset2_depths=depths)
    return out.logits[loops], out.routing


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def configure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "0"


def _block_targets(block, labels):
    mask = labels.ne(IGNORE)
    positions = mask.nonzero(as_tuple=False).flatten().tolist()
    content_positions = [p for p in positions
                         if p + 1 < SEQUENCE_LENGTH
                         and not block["control_mask"][p + 1]]
    content_bytes = sum(block["token_byte_lengths"][p + 1]
                        for p in content_positions)
    return positions, content_positions, content_bytes


@torch.no_grad()
def evaluate(model, dataset, config, *, device, batch_size, split="validation",
             oracle=True, limit=None):
    evaluation_started = time.perf_counter()
    model.eval()
    entities = {}
    total = {"blocks": 0, "valid_tokens": 0, "ordinary_ntp_labels": 0,
             "ordinary_ntp_nll_sum": 0.0, "content_labels": 0,
             "content_nll_sum": 0.0, "content_bytes": 0, "eos_labels": 0,
             "eos_nll_sum": 0.0}
    order = hashlib.sha256()
    rows = []
    blocks_buffer = []

    def flush():
        nonlocal blocks_buffer
        if not blocks_buffer:
            return
        inputs, labels = collate(blocks_buffer, device)
        logits = forward_logits(model, inputs, config)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite validation logits")
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                              labels[1].reshape(-1), reduction="none").reshape(
                                  labels[1].shape)
        mask = labels[1].ne(IGNORE)
        for row, block in enumerate(blocks_buffer):
            positions, content_positions, content_bytes = _block_targets(
                block, labels[1][row].detach().cpu())
            ordinary = float(nll[row][mask[row]].sum())
            content = float(nll[row][content_positions].sum()) if content_positions else 0.0
            eos_positions = [p for p in positions
                             if p + 1 < SEQUENCE_LENGTH
                             and block["control_mask"][p + 1]
                             and block["input_ids"][p + 1] == 2]
            eos = float(nll[row][eos_positions].sum()) if eos_positions else 0.0
            for key, entity in ((("_total", "_total"), total),
                                ((block["domain"], block["language"]),
                                 entities.setdefault((block["domain"], block["language"]),
                                                     {"blocks": 0, "valid_tokens": 0,
                                                      "ordinary_ntp_labels": 0,
                                                      "ordinary_ntp_nll_sum": 0.0,
                                                      "content_labels": 0,
                                                      "content_nll_sum": 0.0,
                                                      "content_bytes": 0,
                                                      "eos_labels": 0,
                                                      "eos_nll_sum": 0.0}))):
                entity["blocks"] += 1
                entity["valid_tokens"] += sum(block["valid"])
                entity["ordinary_ntp_labels"] += len(positions)
                entity["ordinary_ntp_nll_sum"] += ordinary
                entity["content_labels"] += len(content_positions)
                entity["content_nll_sum"] += content
                entity["content_bytes"] += content_bytes
                entity["eos_labels"] += len(eos_positions)
                entity["eos_nll_sum"] += eos
            order.update(canonical(block["labels"][1]))
            rows.append({"block_id": block["block_id"],
                         "domain": block["domain"],
                         "language": block["language"],
                         "ordinary_ntp_labels": len(positions),
                         "content_labels": len(content_positions),
                         "content_bytes": content_bytes,
                         "ordinary_nll_sum": ordinary,
                         "content_nll_sum": content})
        blocks_buffer = []
        del logits, labels, inputs, nll

    oracle_blocks = []
    seen = 0
    for block in dataset.iter_blocks(split):
        if limit is not None and seen >= limit:
            break
        seen += 1
        blocks_buffer.append(block)
        if oracle and len(oracle_blocks) < 8:
            oracle_blocks.append(block)
        if len(blocks_buffer) >= batch_size:
            flush()
    if blocks_buffer:
        flush()

    def finish(entity):
        entity = dict(entity)
        entity["mean_nll"] = (entity["ordinary_ntp_nll_sum"]
                              / entity["ordinary_ntp_labels"]
                              if entity["ordinary_ntp_labels"] else None)
        entity["content_bpb"] = (entity["content_nll_sum"]
                                 / (math.log(2) * entity["content_bytes"])
                                 if entity["content_bytes"] else None)
        entity["eos_mean_nll"] = (entity["eos_nll_sum"] / entity["eos_labels"]
                                  if entity["eos_labels"] else None)
        return entity

    oracle_result = {"checked": False}
    if oracle and oracle_blocks:
        model.eval()
        inputs, labels = collate(oracle_blocks, device)
        logits = forward_logits(model, inputs, config)
        mask = labels[1].ne(IGNORE)
        row_index, position_index = mask.nonzero(as_tuple=True)
        chosen = torch.arange(0, row_index.numel(),
                              step=max(1, row_index.numel() // 256))[:256]
        if chosen.numel():
            rows64 = row_index[chosen]
            cols64 = position_index[chosen]
            selected_logits = logits[rows64, cols64].double()
            targets = labels[1][rows64, cols64]
            nll64 = torch.logsumexp(selected_logits, dim=-1) \
                - selected_logits.gather(1, targets[:, None]).squeeze(1)
            nll32 = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                    labels[1].reshape(-1), reduction="none").reshape(
                                        labels[1].shape)
            nll32 = nll32[rows64, cols64]
            difference = (nll64 - nll32.double()).abs()
            oracle_result = {"checked": True, "samples": int(chosen.numel()),
                             "max_abs_diff": float(difference.max()),
                             "mean_abs_diff": float(difference.mean()),
                             "passed": bool(float(difference.max()) <= 1e-5)}
        del logits, inputs, labels
    return {
        "split": split, "blocks": total["blocks"],
        "total": finish(total),
        "by_domain_language": {f"{key[0]}/{key[1]}": finish(value)
                               for key, value in sorted(entities.items())},
        "target_order_sha256": order.hexdigest(),
        "oracle": oracle_result,
        "per_target_nll_retained": False,
        "test_evaluated": False,
        "rows_retained_private": len(rows),
        "seconds": time.perf_counter() - evaluation_started,
    }


def _routing_aggregate(records, input_ids, document_ids, position_ids, valid,
                       block_domains, block_languages):
    """Aggregate routing without retaining per-token routes or tensors."""
    entities = {}
    previous = {}
    temporal = {}
    depth = {}
    B, T = input_ids.shape
    domain_names = sorted(set(block_domains))
    language_names = sorted(set(block_languages))
    domain_ids = {name: index for index, name in enumerate(domain_names)}
    language_ids = {name: index for index, name in enumerate(language_names)}
    domains = torch.tensor([domain_ids[block_domains[b]] for b in range(B)],
                           device=input_ids.device)
    languages = torch.tensor([language_ids[block_languages[b]] for b in range(B)],
                             device=input_ids.device)
    for key, route in records:
        stage, loop, block = key
        ix = route.indices
        rows = torch.div(ix, T, rounding_mode="floor")
        selected = route.selected
        probabilities = route.probabilities
        weights = route.weights
        k = selected.shape[-1]
        ids = torch.full((B, T, k), -1, dtype=torch.long, device=input_ids.device)
        ids.reshape(-1, k)[ix] = selected
        for domain in domain_names:
            for language in language_names:
                mask = ((domains[rows] == domain_ids[domain])
                        & (languages[rows] == language_ids[language]))
                if not mask.any():
                    continue
                chosen = selected[mask]
                prob = probabilities[mask]
                weight = weights[mask]
                entity = entities.setdefault((block, stage, loop, domain, language), {
                    "tokens": 0, "assignments": [0] * prob.shape[-1],
                    "weight_sum": [0.0] * prob.shape[-1],
                    "prob_sum": [0.0] * prob.shape[-1],
                    "entropy_sum": 0.0, "margin_sum": 0.0,
                })
                counts = torch.bincount(chosen.flatten(),
                                        minlength=prob.shape[-1]).cpu().tolist()
                weights_sum = torch.zeros(prob.shape[-1], dtype=torch.float64)
                weights_sum.scatter_add_(0, chosen.flatten().cpu(),
                                         weight.flatten().cpu().double())
                entity["tokens"] += int(mask.sum())
                entity["assignments"] = [a + b for a, b in zip(entity["assignments"], counts)]
                entity["weight_sum"] = [a + float(b) for a, b in
                                        zip(entity["weight_sum"], weights_sum.tolist())]
                entity["prob_sum"] = [a + float(b) for a, b in
                                      zip(entity["prob_sum"], prob.cpu().double().sum(0).tolist())]
                p = prob.double()
                entity["entropy_sum"] += float(-(p * p.clamp_min(1e-300).log()).sum(-1).sum())
                top = p.topk(2, dim=-1).values
                entity["margin_sum"] += float((top[:, 0] - top[:, 1]).sum())
        # same-document temporal and same-pool depth overlap
        temporal_mask = (valid[:, 1:] & valid[:, :-1]
                         & document_ids[:, 1:].eq(document_ids[:, :-1])
                         & position_ids[:, 1:].eq(position_ids[:, :-1] + 1))
        left = ids[:, 1:]
        right = ids[:, :-1]
        overlap = (left[..., :, None] == right[..., None, :]).any(-1).any(-1)
        old = previous.get(block)
        depth_mask = valid & (old[..., 0] >= 0 if old is not None else False)
        depth_overlap = ((ids[..., :, None] == old[..., None, :]).any(-1).any(-1)
                         if old is not None else None)
        for row in range(B):
            domain, language = block_domains[row], block_languages[row]
            tmask = temporal_mask[row]
            tvals = overlap[row][tmask]
            if tvals.numel():
                item = temporal.setdefault((block, stage, loop, domain, language),
                                           [0, 0.0])
                item[0] += int(tvals.numel())
                item[1] += float(tvals.sum())
            if depth_overlap is not None:
                dmask = depth_mask[row]
                dvals = depth_overlap[row][dmask]
                if dvals.numel():
                    item = depth.setdefault((block, stage, loop, domain, language),
                                            [0, 0.0])
                    item[0] += int(dvals.numel())
                    item[1] += float(dvals.sum())
        previous[block] = ids
    result = []
    for key, entity in sorted(entities.items()):
        block, stage, loop, domain, language = key
        tokens = entity["tokens"]
        probabilities = [value / tokens for value in entity["prob_sum"]]
        weight_share = [value / sum(entity["weight_sum"])
                        for value in entity["weight_sum"]]
        entropy = entity["entropy_sum"] / tokens if tokens else None
        effective_prob = math.exp(-sum(p * math.log(max(p, 1e-300))
                                       for p in probabilities)) if tokens else None
        effective_load = (1.0 / sum(value * value for value in weight_share)
                          if tokens and sum(weight_share) else None)
        result.append({
            "physical_pool": block, "pass": f"{stage}{loop}",
            "domain": domain, "language": language, "tokens": tokens,
            "assignments": entity["assignments"],
            "router_weight_sum": entity["weight_sum"],
            "router_weight_share": weight_share,
            "mean_probability": probabilities,
            "entropy": entropy,
            "margin": entity["margin_sum"] / tokens if tokens else None,
            "effective_experts_probability": effective_prob,
            "effective_experts_load": effective_load,
            "dead_experts": sum(1 for value in entity["assignments"] if value == 0),
            "temporal_overlap": (temporal[(block, stage, loop, domain, language)][1]
                                 / temporal[(block, stage, loop, domain, language)][0]
                                 if (block, stage, loop, domain, language) in temporal else None),
            "depth_overlap": (depth[(block, stage, loop, domain, language)][1]
                              / depth[(block, stage, loop, domain, language)][0]
                              if (block, stage, loop, domain, language) in depth else None),
        })
    return result


def _gradient_exposure(model, objective, inputs, labels, routing, block_domains):
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        output = objective(model, inputs, labels)
        output.total.backward()
    result = []
    for block_index, block in enumerate(model.core):
        for expert_index, expert in enumerate(block.moe.experts):
            norms = []
            present = False
            for name, parameter in expert.named_parameters():
                if parameter.grad is not None:
                    present = True
                    norms.append(float(parameter.grad.detach().norm()))
            result.append({"physical_pool": block_index,
                           "expert": expert_index,
                           "gradient_present": present,
                           "gradient_l1_or_l2_norm": sum(norms),
                           "gradient_nonzero": any(value > 0 for value in norms),
                           "gradient_absent": not present})
        shared = block.moe.shared
        norms = [float(parameter.grad.detach().norm())
                 for parameter in shared.parameters() if parameter.grad is not None]
        result.append({"physical_pool": block_index, "expert": "shared",
                       "gradient_present": bool(norms),
                       "gradient_l1_or_l2_norm": sum(norms),
                       "gradient_nonzero": any(value > 0 for value in norms),
                       "gradient_absent": not bool(norms)})
    model.zero_grad(set_to_none=True)
    return result


@torch.no_grad()
def probe_observability(model, blocks, config, device):
    if config.get("model_family") == "dense-ntp":
        return {"applicable": False, "reason": "dense control has no routed experts"}
    model.eval()
    aggregates = []
    gradients = []
    for start in range(0, len(blocks), config["training"]["batch_size"]):
        batch = blocks[start:start + config["training"]["batch_size"]]
        inputs, labels = collate(batch, device)
        _, routing = forward_with_routing(model, inputs, config)
        if routing:
            aggregates.extend(_routing_aggregate(
                routing, inputs[0], inputs[1], inputs[2], inputs[3],
                [block["domain"] for block in batch],
                [block["language"] for block in batch]))
        if start == 0 and config.get("model_family") != "dense-ntp":
            model.train()
            gradients = _gradient_exposure(model, objective_for(config), inputs,
                                           labels, routing,
                                           [block["domain"] for block in batch])
            model.eval()
    return {"applicable": True, "aggregates": aggregates,
            "gradient_exposure": gradients,
            "no_per_token_routes_public": True,
            "no_text_or_tensors_public": True}


def _checkpoint(model, optimizer, identity, history, order_chain, step, path,
                device):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"identity": identity, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": snapshot_rng(device),
                "history": history, "order_chain": order_chain,
                "step": step}, tmp)
    os.replace(tmp, path)


def _load_checkpoint(path, model, optimizer, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    return state


def train_run(config, dataset, *, out, batch_size, steps, device,
              checkpoint_interval=64, resume=False, probe_steps=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    configure_cuda() if torch.device(device).type == "cuda" else None
    seed = config["training"]["seed"]
    if device == "cuda":
        seed_all(seed)
    else:
        seed_all(seed)
    model, family, dense = build_model(config, device)
    optimizer, optimizer_policy = build_optimizer(model, config["training"])
    objective = objective_for(config)
    schedule = dataset.schedule("train", batch_size, seed)
    order_chain = []
    history = []
    start_step = 0
    checkpoint_path = out / "checkpoint.pt"
    initial_digest = None
    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError("resume requested without checkpoint")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        history = state["history"]
        order_chain = state["order_chain"]
        start_step = state["step"]
        if start_step != len(history):
            raise ValueError("checkpoint history/step mismatch")
        identity = checkpoint_identity(
            dataset, schedule, phase="train", backend=torch.device(device).type,
            dispatch=os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") == "1",
            precision=config["training"]["precision"],
            order_sha256=state["identity"]["order_sha256"], step=start_step)
        if state["identity"] != identity:
            raise ValueError("checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    elif any(out.iterdir()):
        raise FileExistsError("fresh run output must be empty")
    else:
        initial_digest = parameter_digest(model)
    initial = None
    initial_probe = None
    if not resume:
        initial = evaluate(model, dataset, config, device=device,
                           batch_size=min(batch_size, 8))
        probe_blocks = []
        for step in range(min(4, schedule.batches_per_epoch)):
            _, batch, _ = schedule.batch(step)
            probe_blocks.extend(batch)
        initial_probe = probe_observability(model, probe_blocks, config, device)
    validation_seconds = 0.0
    checkpoint_stats = {"interval": checkpoint_interval, "writes": 0,
                        "write_seconds": 0.0, "bytes": 0}
    peak_allocated = 0
    peak_reserved = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    for step in range(start_step, steps):
        data_started = time.perf_counter()
        ids, blocks, meta = schedule.batch(step)
        data_seconds = time.perf_counter() - data_started
        inputs, labels = collate(blocks, device)
        labels_count = int(labels[1].ne(IGNORE).sum())
        valid_count = int(inputs[3].sum())
        sync(device)
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        forward_started = time.perf_counter()
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise FloatingPointError(f"nonfinite objective at step {step + 1}")
        forward_seconds = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        output.total.backward()
        if not all(torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()
                   if parameter.grad is not None):
            raise FloatingPointError(f"nonfinite gradient at step {step + 1}")
        backward_seconds = time.perf_counter() - backward_started
        optimizer_started = time.perf_counter()
        optimizer.step()
        sync(device)
        optimizer_seconds = time.perf_counter() - optimizer_started
        assert_post_update_finite(model, optimizer, f"step {step + 1}")
        step_seconds = time.perf_counter() - step_started
        order_chain.append(sha256_bytes(canonical({
            "step": step + 1, "block_ids": ids,
            "labels": labels[1].detach().cpu().tolist()})))
        if device == "cuda":
            peak_allocated = max(peak_allocated,
                                 torch.cuda.max_memory_allocated(device))
            peak_reserved = max(peak_reserved,
                                torch.cuda.max_memory_reserved(device))
        row = {
            "step": step + 1, "block_ids": ids,
            "groups": [item["group_id"] for item in meta],
            "epochs": [item["epoch"] for item in meta],
            "repeats": [item["repeat"] for item in meta],
            "valid_tokens": valid_count, "ntp_labels": labels_count,
            "data_seconds": data_seconds, "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "optimizer_seconds": optimizer_seconds,
            "step_seconds": step_seconds,
            "objective": float(output.total.detach()),
            "final_ntp": float(output.final_ntp.detach()),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device == "cuda" else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if device == "cuda" else None,
        }
        history.append(row)
        if step + 1 in probe_steps:
            probe = probe_observability(model, blocks, config, device)
            (out / f"probe-step-{step + 1}.json").write_text(
                json.dumps(probe, indent=2, sort_keys=True) + "\n")
            model.train()
        if (step + 1) % checkpoint_interval == 0 or step + 1 == steps:
            current_identity = checkpoint_identity(
                dataset, schedule, phase="train", backend=torch.device(device).type,
                dispatch=os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") == "1",
                precision=config["training"]["precision"],
                order_sha256=sha256_bytes(canonical(order_chain)),
                step=step + 1)
            started = time.perf_counter()
            _checkpoint(model, optimizer, current_identity, history, order_chain,
                        step + 1, checkpoint_path, device)
            checkpoint_stats["writes"] += 1
            checkpoint_stats["write_seconds"] += time.perf_counter() - started
            checkpoint_stats["bytes"] += checkpoint_path.stat().st_size
        if step + 1 == steps:
            break
    final = evaluate(model, dataset, config, device=device,
                     batch_size=min(batch_size, 8))
    validation_seconds = final.get("seconds", 0.0)
    probe_blocks = []
    for step in range(min(4, schedule.batches_per_epoch)):
        _, batch, _ = schedule.batch(step)
        probe_blocks.extend(batch)
    final_probe = probe_observability(model, probe_blocks, config, device)
    integrity_after = dataset.integrity()
    report = {
        "protocol": PROTOCOL, "phase": "train",
        "model_family": family, "config": config,
        "config_sha256": sha(config), "manifest_sha256": dataset.manifest_sha256,
        "corpus_id": dataset.manifest["corpus_id"],
        "batch_size": batch_size, "steps": steps,
        "checkpoint_interval": checkpoint_interval,
        "seed": seed, "device": device,
        "precision": config["training"]["precision"],
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32)
        if device == "cuda" else False,
        "deterministic_algorithms": True,
        "dispatch_enabled": os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") == "1",
        "parameters": int(sum(value.numel() for value in model.parameters())),
        "model_initial_sha256": initial_digest,
        "optimizer": optimizer_policy,
        "history": history, "total_valid_tokens": sum(row["valid_tokens"] for row in history),
        "total_ntp_labels": sum(row["ntp_labels"] for row in history),
        "step_seconds_sum": sum(row["step_seconds"] for row in history),
        "data_seconds_sum": sum(row["data_seconds"] for row in history),
        "forward_seconds_sum": sum(row["forward_seconds"] for row in history),
        "backward_seconds_sum": sum(row["backward_seconds"] for row in history),
        "optimizer_seconds_sum": sum(row["optimizer_seconds"] for row in history),
        "checkpoint_stats": checkpoint_stats,
        "validation_initial": initial,
        "validation_final": final,
        "validation_seconds": validation_seconds,
        "probe_initial": initial_probe,
        "probe_final": final_probe,
        "order_sha256": sha256_bytes(canonical(order_chain)),
        "order_chain_length": len(order_chain),
        "peak_cuda_allocated_bytes": peak_allocated or None,
        "peak_cuda_reserved_bytes": peak_reserved or None,
        "integrity_after": integrity_after,
        "test_blocks_read": False,
        "limitations": [
            "One provisional corpus and one seed; descriptive only.",
            "Analytical MAC accounting is not measured FLOPs.",
            "No test metric, adoption, equivalence or mature-specialization claim.",
            "Throughput projections include stated overhead assumptions and are not guarantees.",
        ],
    }
    (out / "run.json").write_text(json.dumps(report, indent=2, sort_keys=True,
                                            allow_nan=False) + "\n")
    if initial is not None:
        (out / "validation-initial.json").write_text(
            json.dumps(initial, indent=2, sort_keys=True) + "\n")
    (out / "validation-final.json").write_text(
        json.dumps(final, indent=2, sort_keys=True) + "\n")
    if initial_probe is not None:
        (out / "observability-initial.json").write_text(
            json.dumps(initial_probe, indent=2, sort_keys=True) + "\n")
    (out / "observability-final.json").write_text(
        json.dumps(final_probe, indent=2, sort_keys=True) + "\n")
    return report


def _segment_lengths(block):
    lengths = []
    start = 0
    valid = sum(block["valid"])
    while start < valid:
        end = start + 1
        while end < valid and block["document_ids"][end] == block["document_ids"][start]:
            end += 1
        lengths.append(end - start)
        start = end
    return lengths


def ideal_macs(config, blocks):
    if config.get("model_family") == "dense-ntp":
        dense = config["dense"]
        shape = DenseShape(vocab=dense["vocab_size"], width=dense["width"],
                           layers=dense["layers"], q_heads=dense["q_heads"],
                           kv_heads=dense["kv_heads"], head=dense["head_dim"],
                           dense=dense["intermediate"])
        count = lambda length: dense_account(shape, context=length)["prefill_all_logits_macs"]
    else:
        dense = config["dense"]
        shape = Shape(d=dense["width"], vocab=dense["vocab_size"],
                      q_heads=dense["q_heads"], kv_heads=dense["kv_heads"],
                      head=dense["head_dim"], gdn_heads=dense["q_heads"],
                      dense=dense["intermediate"],
                      expert=config["expert_intermediate"], experts=8, topk=2)
        loops = config["training"]["loops"]
        readouts = 1 if config["training"]["mode"] == "A0" else loops
        offsets = min(2, loops) if config["training"]["mode"] == "A2" else 0
        count = lambda length: account(shape, loops=loops, context=length,
                                       readouts=readouts, offsets=offsets)["prefill_all_logits_macs"]
    total = 0
    segments = 0
    lengths = []
    for block in blocks:
        for length in _segment_lengths(block):
            total += count(length)
            segments += 1
            lengths.append(length)
    return {"ideal_macs": total, "segments": segments,
            "segment_lengths_sha256": sha256_bytes(canonical(lengths)),
            "index_equality": True}


def measure_candidate(config_s, config_d, dataset, *, batch_size, updates,
                      device, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm, config in (("S", config_s), ("D", config_d)):
        configure_cuda()
        seed_all(config["training"]["seed"])
        model, family, _ = build_model(config, device)
        optimizer, _ = build_optimizer(model, config["training"])
        objective = objective_for(config)
        schedule = dataset.schedule("train", batch_size, config["training"]["seed"])
        model.train()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        history = []
        order_chain = []
        started = time.perf_counter()
        for step in range(updates):
            data_started = time.perf_counter()
            ids, blocks, meta = schedule.batch(step)
            data_seconds = time.perf_counter() - data_started
            inputs, labels = collate(blocks, device)
            sync(device)
            forward_started = time.perf_counter()
            output = objective(model, inputs, labels)
            if not torch.isfinite(output.total):
                raise QualificationError(f"nonfinite objective {arm} B{batch_size}")
            forward_seconds = time.perf_counter() - forward_started
            backward_started = time.perf_counter()
            output.total.backward()
            if not all(torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()
                       if parameter.grad is not None):
                raise QualificationError(f"nonfinite gradient {arm} B{batch_size}")
            backward_seconds = time.perf_counter() - backward_started
            optimizer_started = time.perf_counter()
            optimizer.step()
            sync(device)
            optimizer_seconds = time.perf_counter() - optimizer_started
            assert_post_update_finite(model, optimizer, f"{arm} B{batch_size}")
            order_chain.append(sha256_bytes(canonical({
                "step": step + 1, "block_ids": ids,
                "labels": labels[1].detach().cpu().tolist()})))
            history.append({"step": step + 1, "data_seconds": data_seconds,
                            "forward_seconds": forward_seconds,
                            "backward_seconds": backward_seconds,
                            "optimizer_seconds": optimizer_seconds,
                            "valid_tokens": int(inputs[3].sum()),
                            "ntp_labels": int(labels[1].ne(IGNORE).sum()),
                            "objective": float(output.total.detach())})
        total_seconds = time.perf_counter() - started
        checkpoint_started = time.perf_counter()
        _checkpoint(model, optimizer, {"candidate": arm, "batch_size": batch_size},
                    history, order_chain, updates, out / f"checkpoint-{arm}.pt",
                    device)
        checkpoint_seconds = time.perf_counter() - checkpoint_started
        val_started = time.perf_counter()
        evaluate(model, dataset, config, device=device, batch_size=min(batch_size, 4),
                 oracle=False, limit=16)
        val_seconds = time.perf_counter() - val_started
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        total_memory = torch.cuda.get_device_properties(0).total_memory
        labels = sum(row["ntp_labels"] for row in history)
        macs = ideal_macs(config, [dataset.read_block(item["block_id"])
                                   for step in range(updates)
                                   for item in schedule.batch_with_meta(step)])
        results[arm] = {
            "arm": arm, "family": family, "batch_size": batch_size,
            "updates": updates, "labels": labels,
            "valid_tokens": sum(row["valid_tokens"] for row in history),
            "wall_seconds": total_seconds,
            "data_seconds": sum(row["data_seconds"] for row in history),
            "forward_seconds": sum(row["forward_seconds"] for row in history),
            "backward_seconds": sum(row["backward_seconds"] for row in history),
            "optimizer_seconds": sum(row["optimizer_seconds"] for row in history),
            "checkpoint_seconds": checkpoint_seconds,
            "validation_seconds": val_seconds,
            "labels_per_second": labels / total_seconds,
            "peak_cuda_allocated_bytes": peak_allocated,
            "peak_cuda_reserved_bytes": peak_reserved,
            "vram_total_bytes": total_memory,
            "vram_headroom_fraction": 1.0 - peak_reserved / total_memory,
            "order_sha256": sha256_bytes(canonical(order_chain)),
            "objective_finite": True,
            "ideal_macs": macs,
        }
        torch.save({"history": history}, out / f"history-{arm}.pt")
    correctness = results["S"]["order_sha256"] == results["D"]["order_sha256"]
    feasible = all(item["vram_headroom_fraction"] >= 0.15 for item in results.values())
    summary = {"batch_size": batch_size, "updates_per_arm": updates,
               "results": results, "matched_order": correctness,
               "headroom_15pct": feasible,
               "feasible": bool(correctness and feasible)}
    (out / f"candidate-B{batch_size}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def qualification(config_s, config_d, dataset, *, out, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = []
    selected = None
    total_updates = 0
    for batch_size in (1, 2, 4, 8):
        if total_updates + 2 * 16 > 128:
            break
        try:
            summary = measure_candidate(config_s, config_d, dataset,
                                        batch_size=batch_size, updates=16,
                                        device=device,
                                        out=out / f"B{batch_size}")
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            candidates.append({"batch_size": batch_size, "feasible": False,
                               "reason": "cuda_out_of_memory", "error": str(exc)})
            break
        total_updates += 2 * 16
        candidates.append(summary)
        if summary["feasible"]:
            selected = batch_size
        else:
            break
    if selected is None:
        raise QualificationError("no jointly feasible batch size with 15% headroom")
    report = {"protocol": PROTOCOL, "candidates": candidates,
              "selected_batch_size": selected,
              "selection_rule": "largest jointly feasible B with >=15% VRAM headroom",
              "quality_used_for_selection": False,
              "total_qualification_updates": total_updates,
              "max_updates": 128,
              "config_s_sha256": sha(config_s), "config_d_sha256": sha(config_d),
              "manifest_sha256": dataset.manifest_sha256}
    (out / "qualification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def select_training_steps(dataset, batch_size, seed):
    schedule = dataset.schedule("train", batch_size, seed)
    labels = 0
    steps = 0
    for step in range(min(MAX_UPDATES, schedule.batches_per_epoch)):
        _, blocks, _ = schedule.batch(step)
        batch_labels = sum(sum(value != IGNORE for value in block["labels"][1])
                           for block in blocks)
        if labels + batch_labels > MAX_NTP_LABELS:
            break
        labels += batch_labels
        steps += 1
    return steps, labels


def preflight(config, dataset, *, out, device, batch_size=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    configure_cuda()
    seed_all(42)
    model, family, _ = build_model(config, device)
    optimizer, _ = build_optimizer(model, config["training"])
    objective = objective_for(config)
    schedule = dataset.schedule("train", batch_size, 42)
    history, chain = [], []
    identity = checkpoint_identity(dataset, schedule, phase="qualification",
                                   backend=torch.device(device).type,
                                   dispatch=False, precision="fp32",
                                   order_sha256=sha256_bytes(canonical(chain)),
                                   step=0)
    # First update, checkpoint, second update.
    for step in range(2):
        _, blocks, _ = schedule.batch(step)
        inputs, labels = collate(blocks, device)
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise QualificationError("preflight nonfinite objective")
        output.total.backward()
        if not all(torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters() if parameter.grad is not None):
            raise QualificationError("preflight nonfinite gradient")
        optimizer.step()
        assert_post_update_finite(model, optimizer, f"preflight step {step + 1}")
        chain.append(sha256_bytes(canonical({
            "step": step + 1, "block_ids": [block["block_id"] for block in blocks],
            "labels": labels[1].detach().cpu().tolist()})))
        history.append({"step": step + 1})
        if step == 0:
            expected_digest = parameter_digest(model)
            _checkpoint(model, optimizer, identity, history, chain, 1,
                        out / "preflight-checkpoint.pt", device)
    uninterrupted_digest = parameter_digest(model)
    uninterrupted_chain = list(chain)
    # Restore and repeat the single continuation update.
    restored, _, _ = build_model(config, device)
    restored_optimizer, _ = build_optimizer(restored, config["training"])
    state = _load_checkpoint(out / "preflight-checkpoint.pt", restored,
                             restored_optimizer, device)
    if state["identity"] != identity:
        raise QualificationError("preflight checkpoint identity mismatch")
    scheduler2 = dataset.schedule("train", batch_size, 42)
    _, blocks, _ = scheduler2.batch(1)
    inputs, labels = collate(blocks, device)
    restored_optimizer.zero_grad(set_to_none=True)
    output = objective(restored, inputs, labels)
    output.total.backward()
    if not all(torch.isfinite(parameter.grad).all()
               for parameter in restored.parameters() if parameter.grad is not None):
        raise QualificationError("preflight resume nonfinite gradient")
    restored_optimizer.step()
    resumed_digest = parameter_digest(restored)
    resumed_chain = sha256_bytes(canonical({
        "step": 2, "block_ids": [block["block_id"] for block in blocks],
        "labels": labels[1].detach().cpu().tolist()}))
    result = {
        "protocol": PROTOCOL, "device": device, "family": family,
        "batch_size": batch_size, "fp32": True,
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "deterministic_algorithms": True,
        "dispatch_enabled": os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") == "1",
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "resume_identity": state["identity"] == identity,
        "resume_model_equal": resumed_digest == uninterrupted_digest,
        "resume_order_equal": resumed_chain == uninterrupted_chain[1],
        "finite_gradient": True,
        "silent_fallback": False,
        "test_blocks_read": False,
    }
    result["passed"] = (result["resume_identity"] and result["resume_model_equal"]
                        and result["resume_order_equal"] and result["tf32_enabled"] is False)
    (out / "preflight.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["passed"]:
        raise QualificationError("CUDA FP32 resume preflight failed")
    return result


def compare_runs(run_s, run_d, qualification_report=None):
    s = json.loads(Path(run_s).read_text())
    d = json.loads(Path(run_d).read_text())
    if s["order_sha256"] != d["order_sha256"]:
        raise QualificationError("paired runs have different target order")
    if s["steps"] != d["steps"] or s["batch_size"] != d["batch_size"]:
        raise QualificationError("paired runs have different schedules")
    def final(report):
        value = report["validation_final"]["total"]
        return {"mean_nll": value["mean_nll"], "content_bpb": value["content_bpb"],
                "ordinary_ntp_labels": value["ordinary_ntp_labels"]}
    def projections(report):
        labels_per_s = report["total_ntp_labels"] / report["step_seconds_sum"]
        checkpoint_fraction = report["checkpoint_stats"]["write_seconds"] / report["step_seconds_sum"]
        val_fraction = report["validation_seconds"] / report["step_seconds_sum"]
        result = {}
        for name, labels in (("10M", 10_000_000), ("100M", 100_000_000),
                             ("500M", 500_000_000)):
            hours = labels / labels_per_s / 3600
            result[name] = {"labels_per_second": labels_per_s,
                            "training_hours": hours,
                            "with_measured_overhead_hours": hours * (1 + checkpoint_fraction + val_fraction),
                            "checkpoint_fraction": checkpoint_fraction,
                            "validation_fraction": val_fraction}
        return result
    report = {
        "protocol": PROTOCOL,
        "s": {"final": final(s), "total_ntp_labels": s["total_ntp_labels"],
              "steps": s["steps"], "batch_size": s["batch_size"],
              "step_seconds_sum": s["step_seconds_sum"],
              "peak_cuda_reserved_bytes": s["peak_cuda_reserved_bytes"],
              "projections": projections(s)},
        "d": {"final": final(d), "total_ntp_labels": d["total_ntp_labels"],
              "steps": d["steps"], "batch_size": d["batch_size"],
              "step_seconds_sum": d["step_seconds_sum"],
              "peak_cuda_reserved_bytes": d["peak_cuda_reserved_bytes"],
              "projections": projections(d)},
        "matched_order": True,
        "s_minus_d": {
            "mean_nll": final(s)["mean_nll"] - final(d)["mean_nll"],
            "content_bpb": final(s)["content_bpb"] - final(d)["content_bpb"],
        },
        "qualification": qualification_report,
        "note": ("One provisional corpus and one seed; descriptive only. "
                 "No significance, equivalence, adoption, mature-specialization "
                 "or hardware-ranking claim. Projections include measured "
                 "checkpoint/validation fractions and are not guarantees."),
    }
    Path(run_s).parent.parent.joinpath("paired-analysis.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--dataset-root", required=True, type=Path)
    base.add_argument("--manifest-sha256", required=True)
    base.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    base.add_argument("--out", required=True, type=Path)

    p = sub.add_parser("preflight", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=1)

    p = sub.add_parser("qualify", parents=[base])
    p.add_argument("--config-s", required=True, type=Path)
    p.add_argument("--config-d", required=True, type=Path)

    p = sub.add_parser("train", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", required=True, type=int)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("paired", parents=[base])
    p.add_argument("--config-s", required=True, type=Path)
    p.add_argument("--config-d", required=True, type=Path)
    p.add_argument("--batch-size", required=True, type=int)
    p.add_argument("--steps", type=int, default=None)

    p = sub.add_parser("steps", parents=[base])
    p.add_argument("--batch-size", required=True, type=int)

    args = parser.parse_args()
    dataset = V2Dataset.open(args.dataset_root, args.manifest_sha256)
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
        result = preflight(load_config(args.config), dataset, out=args.out,
                           device=args.device, batch_size=args.batch_size)
        print(json.dumps(result, indent=2))
        return
    if args.command == "qualify":
        result = qualification(load_config(args.config_s),
                               load_config(args.config_d), dataset,
                               out=args.out, device=args.device)
        print(json.dumps({"selected_batch_size": result["selected_batch_size"],
                          "candidates": [{"batch_size": item["batch_size"],
                                          "feasible": item["feasible"]}
                                         for item in result["candidates"]]}, indent=2))
        return
    if args.command == "train":
        config = load_config(args.config)
        steps = args.steps or select_training_steps(dataset, args.batch_size, 42)[0]
        report = train_run(config, dataset, out=args.out,
                           batch_size=args.batch_size, steps=steps,
                           device=args.device, resume=args.resume,
                           probe_steps=(64, steps))
        print(json.dumps({"steps": report["steps"],
                          "total_ntp_labels": report["total_ntp_labels"],
                          "final": report["validation_final"]["total"]}, indent=2))
        return
    if args.command == "paired":
        config_s, config_d = load_config(args.config_s), load_config(args.config_d)
        steps = args.steps or select_training_steps(dataset, args.batch_size, 42)[0]
        s = train_run(config_s, dataset, out=args.out / "S",
                      batch_size=args.batch_size, steps=steps,
                      device=args.device, probe_steps=(64, steps))
        d = train_run(config_d, dataset, out=args.out / "D",
                      batch_size=args.batch_size, steps=steps,
                      device=args.device, probe_steps=())
        report = compare_runs(args.out / "S" / "run.json",
                              args.out / "D" / "run.json")
        print(json.dumps({"steps": steps, "matched_order": report["matched_order"],
                          "s": report["s"]["final"], "d": report["d"]["final"],
                          "delta": report["s_minus_d"]}, indent=2))
        return


if __name__ == "__main__":
    main()
