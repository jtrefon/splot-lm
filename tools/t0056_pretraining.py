"""T0056 conditional 10M paired qualification on the real bridged corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
from experiment import (assert_post_update_finite, parameter_digest,
                        restore_rng, seed_all, snapshot_rng)
from pretraining_stream import IGNORE
from pretraining_stream_v3 import canonical, sha256_bytes

PROTOCOL = "T0056-real-10m-v1"
TARGET_CONTENT = 10_000_000
MAX_CONTENT = 10_010_000


class QualificationError(RuntimeError):
    pass


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_config(path):
    value = json.loads(Path(path).read_text())
    if value["training"].get("precision") != "fp32":
        raise ValueError("T0056 retains FP32")
    if value["training"].get("data") != "pretraining-stream-v4":
        raise ValueError("T0056 requires the real v4 bridge")
    return value


def set_reference_mode(enabled=True):
    os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "0"
    os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "0"
    os.environ["SPLOT_GDN_EXACT_OPT"] = "1" if enabled else "0"


def plan_batches(dataset, batch_size, seed):
    """One sequential epoch pass; no per-batch schedule rescan."""
    schedule = dataset.schedule("train", batch_size, seed)
    plan = []
    total = 0
    seen = set()
    batch = []
    for item in schedule.epoch_order(0):
        batch.append(item)
        if len(batch) < batch_size:
            continue
        ids = [entry["block_id"] for entry in batch]
        blocks = [dataset.read_block(block_id) for block_id in ids]
        content = sum(block["content_tokens"] for block in blocks)
        if total + content > MAX_CONTENT:
            break
        plan.append({"step": len(plan), "block_ids": ids,
                     "content_before": total, "content": content,
                     "content_after": total + content,
                     "epochs": [entry["epoch"] for entry in batch],
                     "repeats": [entry["repeat"] for entry in batch],
                     "groups": [entry["group_id"] for entry in batch]})
        total += content
        for block_id in ids:
            if block_id in seen:
                raise QualificationError("repeated block inside one stage")
            seen.add(block_id)
        batch = []
    if total < TARGET_CONTENT:
        raise QualificationError("insufficient unique content for 10M stage")
    if total > MAX_CONTENT:
        raise QualificationError("content budget exceeded")
    return plan, total

def evaluate_real(model, dataset, config, *, device, batch_size=8):
    model.eval()
    totals = {"blocks": 0, "valid_tokens": 0, "ntp_labels": 0,
              "content_labels": 0, "content_nll": 0.0,
              "content_bytes": 0, "eos_labels": 0, "eos_nll": 0.0}
    entities = {}
    order = hashlib.sha256()
    source_blocks = list(dataset.iter_blocks("validation"))
    with torch.no_grad():
        for start in range(0, len(source_blocks), batch_size):
            blocks = source_blocks[start:start + batch_size]
            inputs, labels = t52.collate(blocks, device)
            logits = t50.forward_logits(model, inputs, config)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite validation logits")
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                  labels[1].reshape(-1), reduction="none").reshape(
                                      labels[1].shape)
            mask = labels[1].ne(IGNORE)
            order.update(canonical(labels[1].detach().cpu().tolist()))
            for row, block in enumerate(blocks):
                positions, content_positions, content_bytes = t50._block_targets(
                    block, labels[1][row].detach().cpu())
                content_nll = float(nll[row][content_positions].sum()) \
                    if content_positions else 0.0
                eos_positions = [p for p in positions
                                 if p + 1 < 512
                                 and block["control_mask"][p + 1]
                                 and block["input_ids"][p + 1] == 2]
                eos_nll = float(nll[row][eos_positions].sum()) \
                    if eos_positions else 0.0
                ordinary = int(mask[row].sum())
                data = {"blocks": 1, "valid_tokens": int(inputs[3][row].sum()),
                        "ntp_labels": ordinary, "content_labels":
                        len(content_positions), "content_nll": content_nll,
                        "content_bytes": content_bytes,
                        "eos_labels": len(eos_positions), "eos_nll": eos_nll}
                for key, value in (("_total", totals),
                                   (f"{block['domain']}|{block['language']}",
                                    entities.setdefault("domain_language", {})
                                    .setdefault((block["domain"], block["language"]),
                                                _entity())),
                                   (f"source|{block['source_id']}",
                                    entities.setdefault("source", {})
                                    .setdefault(block["source_id"], _entity())),
                                   (f"group|{block['group_id']}",
                                    entities.setdefault("group", {})
                                    .setdefault(block["group_id"], _entity()))):
                    _add(value, data)
    def finish(entity):
        value = dict(entity)
        value["mean_nll"] = (value["content_nll"] / value["content_labels"]
                             if value["content_labels"] else None)
        value["content_bpb"] = (value["content_nll"]
                               / (math.log(2) * value["content_bytes"])
                               if value["content_bytes"] else None)
        value["eos_mean_nll"] = (value["eos_nll"] / value["eos_labels"]
                                 if value["eos_labels"] else None)
        return value
    return {"split": "validation", "blocks": totals["blocks"],
            "total": finish(totals),
            "by_domain_language": {f"{k[0]}/{k[1]}": finish(v)
                                   for k, v in sorted(entities["domain_language"].items())},
            "by_source": {k: finish(v) for k, v in sorted(entities["source"].items())},
            "by_group": {k: finish(v) for k, v in sorted(entities["group"].items())},
            "target_order_sha256": order.hexdigest(),
            "test_evaluated": False}


def _entity():
    return {"blocks": 0, "valid_tokens": 0, "ntp_labels": 0,
            "content_labels": 0, "content_nll": 0.0, "content_bytes": 0,
            "eos_labels": 0, "eos_nll": 0.0}


def _add(entity, data):
    for key in entity:
        entity[key] += data[key]


def probe_routing(model, blocks, config, device):
    """Aggregate pool/pass/domain/language/source/group routes without tokens."""
    if config.get("model_family") == "dense-ntp":
        return {"applicable": False, "reason": "dense control has no routed experts"}
    model.eval()
    aggregates = {}
    with torch.no_grad():
        for start in range(0, len(blocks), config["training"]["batch_size"]):
            batch = blocks[start:start + config["training"]["batch_size"]]
            inputs, _ = t52.collate(batch, device)
            _, routing = t50.forward_with_routing(model, inputs, config)
            for key, route in routing:
                stage, loop, pool = key
                rows = torch.div(route.indices, 512, rounding_mode="floor")
                selected = route.selected
                probabilities = route.probabilities
                weights = route.weights
                for row, block in enumerate(batch):
                    mask = rows == row
                    if not mask.any():
                        continue
                    chosen = selected[mask]
                    prob = probabilities[mask]
                    weight = weights[mask]
                    ekey = (pool, f"{stage}{loop}", block["domain"],
                            block["language"], block["source_id"],
                            block["group_id"])
                    entity = aggregates.setdefault(ekey, {
                        "tokens": 0, "assignments": [0] * prob.shape[-1],
                        "weight_sum": [0.0] * prob.shape[-1],
                        "entropy_sum": 0.0, "margin_sum": 0.0,
                        "temporal_count": 0, "temporal_sum": 0.0})
                    counts = torch.bincount(chosen.flatten(),
                                            minlength=prob.shape[-1]).cpu().tolist()
                    entity["tokens"] += int(mask.sum())
                    entity["assignments"] = [a + b for a, b in
                                             zip(entity["assignments"], counts)]
                    entity["weight_sum"] = [
                        a + float(b) for a, b in zip(
                            entity["weight_sum"],
                            torch.zeros(prob.shape[-1], dtype=torch.float64)
                            .scatter_add_(0, chosen.flatten().cpu(),
                                          weight.flatten().cpu().double()).tolist())]
                    p = prob.double()
                    entity["entropy_sum"] += float(
                        -(p * p.clamp_min(1e-300).log()).sum(-1).sum())
                    top = p.topk(2, dim=-1).values
                    entity["margin_sum"] += float((top[:, 0] - top[:, 1]).sum())
            # Same-document adjacent-position route overlap (coactivation proxy).
            ids = torch.full((inputs[0].shape[0], inputs[0].shape[1],
                              route.selected.shape[-1]), -1,
                             dtype=torch.long, device=device)
            ids.reshape(-1, route.selected.shape[-1])[route.indices] = route.selected
            temporal_mask = (inputs[3][:, 1:] & inputs[3][:, :-1]
                             & inputs[1][:, 1:].eq(inputs[1][:, :-1])
                             & inputs[2][:, 1:].eq(inputs[2][:, :-1] + 1))
            left = ids[:, 1:]
            right = ids[:, :-1]
            overlap = (left[..., :, None] == right[..., None, :]).any(-1).any(-1)
            for row, block in enumerate(batch):
                mask = temporal_mask[row]
                values = overlap[row][mask]
                if not values.numel():
                    continue
                ekey = (pool, f"{stage}{loop}", block["domain"],
                        block["language"], block["source_id"],
                        block["group_id"])
                entity = aggregates.setdefault(ekey, {
                    "tokens": 0, "assignments": [0] * route.probabilities.shape[-1],
                    "weight_sum": [0.0] * route.probabilities.shape[-1],
                    "entropy_sum": 0.0, "margin_sum": 0.0,
                    "temporal_count": 0, "temporal_sum": 0.0})
                entity["temporal_count"] += int(values.numel())
                entity["temporal_sum"] += float(values.sum())
    result = []
    for key, entity in sorted(aggregates.items()):
        pool, passed, domain, language, source, group = key
        tokens = entity["tokens"]
        total_weight = sum(entity["weight_sum"])
        result.append({
            "physical_pool": pool, "pass": passed, "domain": domain,
            "language": language, "source": source, "group": group,
            "tokens": tokens, "assignments": entity["assignments"],
            "router_weight_share": [value / total_weight
                                    for value in entity["weight_sum"]],
            "entropy": entity["entropy_sum"] / tokens if tokens else None,
            "margin": entity["margin_sum"] / tokens if tokens else None,
            "dead_experts": sum(1 for value in entity["assignments"] if value == 0),
            "effective_load": (1.0 / sum((value / total_weight) ** 2
                                         for value in entity["weight_sum"])
                               if total_weight else None),
            "temporal_overlap": (entity["temporal_sum"]
                                 / entity["temporal_count"]
                                 if entity["temporal_count"] else None),
        })
    return {"applicable": True, "aggregates": result,
            "no_per_token_routes_public": True,
            "no_text_or_tensors_public": True}


def _probe_blocks(dataset, config, count=16):
    schedule = dataset.schedule("validation", 8, config["training"]["seed"])
    blocks = []
    for step in range(min(2, schedule.batches_per_epoch)):
        blocks.extend(schedule.batch(step)[1])
    return blocks[:count]


def train_arm(config, dataset, plan, *, out, device, milestones=(1_000_000,
                                                                5_000_000,
                                                                10_000_000)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("arm output must be empty")
    if torch.device(device).type == "cuda":
        t50.configure_cuda()
    set_reference_mode(False)
    seed_all(config["training"]["seed"])
    model, family, optimizer, optimizer_policy, objective = t52.build(
        config, device)
    schedule = dataset.schedule("train", 8, config["training"]["seed"])
    history = t52.JsonlLog(out / "history.jsonl", fresh=True)
    order = t52.JsonlLog(out / "order.jsonl", fresh=True)
    probe_set = _probe_blocks(dataset, config)
    initial = evaluate_real(model, dataset, config, device=device)
    (out / "validation-initial.json").write_text(
        json.dumps(initial, indent=2, sort_keys=True, allow_nan=False) + "\n")
    initial_probe = probe_routing(model, probe_set, config, device)
    (out / "routing-initial.json").write_text(
        json.dumps(initial_probe, indent=2, sort_keys=True, allow_nan=False) + "\n")
    checkpoint_path = out / "checkpoint.pt"
    checkpoint_stats = {"writes": 0, "write_seconds": 0.0, "bytes": 0,
                        "milestones": {}}
    rows = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    started = time.perf_counter()
    cumulative = 0
    milestone_index = 0
    for item in plan:
        step = item["step"]
        ids = item["block_ids"]
        blocks = [dataset.read_block(block_id) for block_id in ids]
        inputs, labels = t52.collate(blocks, device)
        labels_count = int(labels[1].ne(IGNORE).sum())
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
        cumulative = item["content_after"]
        order.append({"step": step + 1, "block_ids": ids,
                      "labels": labels[1].detach().cpu().tolist()})
        row = {"step": step + 1, "block_ids": ids,
               "groups": item["groups"], "epochs": item["epochs"],
               "repeats": item["repeats"],
               "content_tokens": item["content"], "content_after": cumulative,
               "valid_tokens": int(inputs[3].sum()),
               "ntp_labels": labels_count,
               "forward_seconds": forward_seconds,
               "backward_seconds": backward_seconds,
               "optimizer_seconds": optimizer_seconds,
               "step_seconds": step_seconds,
               "objective": float(output.total.detach())}
        history.append(row)
        rows.append(row)
        while milestone_index < len(milestones) and cumulative >= milestones[milestone_index]:
            milestone = milestones[milestone_index]
            history.sync(); order.sync()
            identity = t52._identity(
                dataset, schedule, config, phase="train",
                backend=torch.device(device).type, dispatch="reference",
                step=step + 1, history=history, order=order,
                rng_sha=t52.rng_digest(snapshot_rng(device)))
            state = {"identity": identity, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "rng": snapshot_rng(device), "step": step + 1,
                     "content_tokens": cumulative,
                     "history_sha256": history.digest(),
                     "history_count": history.count,
                     "order_sha256": order.digest(),
                     "order_count": order.count}
            ckpt = out / f"checkpoint-{milestone}.pt"
            write_started = time.perf_counter()
            info = t52.atomic_checkpoint(ckpt, state)
            checkpoint_stats["writes"] += 1
            checkpoint_stats["write_seconds"] += time.perf_counter() - write_started
            checkpoint_stats["bytes"] += info["bytes"]
            checkpoint_stats["milestones"][str(milestone)] = {
                "step": step + 1, "content_tokens": cumulative,
                "sha256": info["sha256"], "bytes": info["bytes"]}
            probe = probe_routing(model, probe_set, config, device)
            (out / f"routing-{milestone}.json").write_text(
                json.dumps(probe, indent=2, sort_keys=True, allow_nan=False) + "\n")
            model.train()
            milestone_index += 1
    total_seconds = time.perf_counter() - started
    history.sync(); order.sync()
    final = evaluate_real(model, dataset, config, device=device)
    (out / "validation-final.json").write_text(
        json.dumps(final, indent=2, sort_keys=True, allow_nan=False) + "\n")
    final_probe = probe_routing(model, probe_set, config, device)
    (out / "routing-final.json").write_text(
        json.dumps(final_probe, indent=2, sort_keys=True, allow_nan=False) + "\n")
    # Final checkpoint (may duplicate the last milestone).
    history.sync(); order.sync()
    final_step = plan[-1]["step"] + 1
    identity = t52._identity(dataset, schedule, config, phase="train",
                             backend=torch.device(device).type,
                             dispatch="reference", step=final_step,
                             history=history, order=order,
                             rng_sha=t52.rng_digest(snapshot_rng(device)))
    state = {"identity": identity, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "rng": snapshot_rng(device),
             "step": final_step, "content_tokens": cumulative,
             "history_sha256": history.digest(), "history_count": history.count,
             "order_sha256": order.digest(), "order_count": order.count}
    final_info = t52.atomic_checkpoint(out / "checkpoint-final.pt", state)
    checkpoint_stats["writes"] += 1
    checkpoint_stats["bytes"] += final_info["bytes"]
    report = {"protocol": PROTOCOL, "phase": "train", "family": family,
              "config": config, "config_sha256": sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "batch_size": 8, "steps": len(plan),
              "unique_content_targets": cumulative,
              "total_ntp_labels": sum(row["ntp_labels"] for row in rows),
              "total_valid_tokens": sum(row["valid_tokens"] for row in rows),
              "step_seconds_sum": sum(row["step_seconds"] for row in rows),
              "wall_seconds": total_seconds,
              "history": rows, "history_sha256": history.digest(),
              "order_sha256": order.digest(),
              "order_count": order.count,
              "checkpoint_stats": checkpoint_stats,
              "final_checkpoint_sha256": final_info["sha256"],
              "model_digest": parameter_digest(model),
              "optimizer": optimizer_policy,
              "parameters": int(sum(value.numel() for value in model.parameters())),
              "validation_initial": initial, "validation_final": final,
              "routing_initial": initial_probe, "routing_final": final_probe,
              "probe_blocks": [block["block_id"] for block in probe_set],
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
              if device == "cuda" else None,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)
              if device == "cuda" else None,
              "test_blocks_read": False,
              "limitations": ["One seed, descriptive provisional 10M qualification; no frontier/test/adoption claim."]}
    (out / "run.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    history.close(); order.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config-splot", required=True, type=Path)
    parser.add_argument("--config-dense", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--arm", choices=("splot", "dense", "both"), default="both")
    args = parser.parse_args()
    import corpus_bridge_v4 as bridge
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    dataset.verify_all_shards()
    config_s = load_config(args.config_splot)
    config_d = load_config(args.config_dense)
    plan, total = plan_batches(dataset, 8, 42)
    if args.plan_only:
        print(json.dumps({"steps": len(plan), "content_targets": total,
                          "first": plan[0], "last": plan[-1]}, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    splot = None
    dense = None
    if args.arm in ("splot", "both"):
        splot = train_arm(config_s, dataset, plan, out=args.out / "splot",
                          device=args.device)
    if args.arm in ("dense", "both"):
        dense = train_arm(config_d, dataset, plan, out=args.out / "dense",
                          device=args.device)
    if splot is not None and dense is not None:
        if splot["order_sha256"] != dense["order_sha256"]:
            raise QualificationError("paired order mismatch")
    if splot is None or dense is None:
        print(json.dumps({"arm": args.arm, "result": (splot or dense)},
                         indent=2))
        return
    s_blocks = [dataset.read_block(i) for item in plan for i in item["block_ids"]]
    d_blocks = s_blocks
    macs_s = t50.ideal_macs(config_s, s_blocks)
    macs_d = t50.ideal_macs(config_d, d_blocks)
    speedup = 1.0 - dense["step_seconds_sum"] / splot["step_seconds_sum"]
    summary = {"protocol": PROTOCOL, "phase": "matched_10m",
               "steps": len(plan), "content_targets": total,
               "labels_each": splot["total_ntp_labels"],
               "unique_content_each": splot["unique_content_targets"],
               "matched_order": True,
               "splot": {"config_sha256": sha(config_s),
                         "final_bpb": splot["validation_final"]["total"]["content_bpb"],
                         "final_nll": splot["validation_final"]["total"]["mean_nll"],
                         "step_seconds_sum": splot["step_seconds_sum"],
                         "wall_seconds": splot["wall_seconds"],
                         "peak_cuda_reserved_bytes": splot["peak_cuda_reserved_bytes"],
                         "final_checkpoint_sha256": splot["final_checkpoint_sha256"],
                         "macs": macs_s},
               "dense": {"config_sha256": sha(config_d),
                         "final_bpb": dense["validation_final"]["total"]["content_bpb"],
                         "final_nll": dense["validation_final"]["total"]["mean_nll"],
                         "step_seconds_sum": dense["step_seconds_sum"],
                         "wall_seconds": dense["wall_seconds"],
                         "peak_cuda_reserved_bytes": dense["peak_cuda_reserved_bytes"],
                         "final_checkpoint_sha256": dense["final_checkpoint_sha256"],
                         "macs": macs_d},
               "dense_splot_mac_ratio": macs_d["ideal_macs"] / macs_s["ideal_macs"],
               "speedup_fraction": speedup,
               "bpb_delta": splot["validation_final"]["total"]["content_bpb"]
               - dense["validation_final"]["total"]["content_bpb"],
               "test_metric": False}
    (args.out / "matched-10m.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
