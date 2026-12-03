"""T0089 attempt-002 full held-validation evaluator.

Runs the six preserved P/F/L 12M/24M checkpoints on the full frozen 3,663-block
validation inventory in master FP32 and W4-dequantized reference modes.  Labels,
masks and target bytes are reconstructed independently from raw shards.  The
64-block attempt-001 panel is reported separately and is never mixed with the
full inventory.  No sealed test text is read and no checkpoint is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common
import t0050_pretraining as t50
import t0066_mtp_common as mtp
from experiment import parameter_digest
from splot.qat import (deployed_state, select_expert_qat, unpack_packed)

PAD, BOS, EOS = 0, 1, 2
IGNORE = -100
PTQ_POLICY = {
    "enabled": True,
    "policy": "w4a32_group64_expert_only",
    "version": 1,
    "group_size": 64,
    "selection": "routed_experts",
    "total_updates": 1,
    "switch_update": 1,
}


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    common.write_json(path, value)


def sha_file(path):
    return common.sha256_file(path)


def tensors(block, device):
    inputs = tuple(torch.tensor([block[key]], dtype=torch.long, device=device)
                   for key in ("input_ids", "document_ids", "position_ids"))
    valid = torch.tensor([block["valid"]], dtype=torch.bool, device=device)
    labels = {key: torch.tensor([block["labels"][key]], dtype=torch.long,
                                device=device) for key in (1, 2)}
    return inputs, valid, labels


def score(logits, labels, mask, target_bytes):
    labels = labels.reshape(-1)
    if not isinstance(mask, torch.Tensor):
        mask = torch.tensor(mask, dtype=torch.bool, device=logits.device)
    mask = mask.reshape(-1)
    selected = mask & labels.ne(IGNORE)
    count = int(selected.sum())
    if count == 0:
        return {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0}
    nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                          labels, reduction="none", ignore_index=IGNORE)
    total = float(nll[selected].sum())
    byte_tensor = torch.as_tensor(target_bytes, dtype=torch.long,
                                  device=logits.device).reshape(-1)
    if byte_tensor.numel() != labels.numel():
        raise ValueError("target byte length mismatch")
    byte_count = int(byte_tensor[selected].sum())
    correct = int((logits.argmax(-1).reshape(-1)[selected]
                   == labels[selected]).sum())
    return {"count": count, "nll_sum": total, "bytes": byte_count,
            "correct": correct}


def empty_totals():
    return {
        "content": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
        "eos": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
        "offset2_depth1": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
        "offset2_depth1_eos": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
        "offset2_depth2": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
        "offset2_depth2_eos": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
    }


def add_totals(target, source):
    for key, value in source.items():
        target[key]["count"] += value["count"]
        target[key]["nll_sum"] += value["nll_sum"]
        target[key]["bytes"] += value["bytes"]
        target[key]["correct"] += value["correct"]


def summarize_totals(totals):
    result = {}
    for key, value in totals.items():
        result[key] = {
            "count": value["count"],
            "nll_sum_nats": value["nll_sum"],
            "bytes": value["bytes"],
            "nats_per_byte": common.nats_per_byte(value["nll_sum"],
                                                  value["bytes"]),
            "bits_per_byte": common.bits_per_byte(value["nll_sum"],
                                                  value["bytes"]),
            "accuracy": (value["correct"] / value["count"]
                         if value["count"] else None),
        }
    return result


def route_accumulator():
    return {
        "ordered_top1": None,
        "topk_set": None,
        "prob_top1": None,
        "selected_order_sha256": hashlib.sha256(),
        "selected_order_mismatch": 0,
        "top1_probability_mismatch": 0,
        "route_calls": 0,
        "selected_rows": 0,
    }


def route_update(acc, routing, vocab_experts):
    for _, route in routing:
        selected = route.selected.detach()
        ordered = selected[:, 0].reshape(-1)
        topk = selected.reshape(-1)
        probs_top1 = route.probabilities.detach().argmax(-1).reshape(-1)
        acc["ordered_top1"] = (torch.bincount(
            ordered, minlength=vocab_experts).cpu()
            if acc["ordered_top1"] is None else
            acc["ordered_top1"] + torch.bincount(
                ordered, minlength=vocab_experts).cpu())
        acc["topk_set"] = (torch.bincount(
            topk, minlength=vocab_experts).cpu()
            if acc["topk_set"] is None else
            acc["topk_set"] + torch.bincount(
                topk, minlength=vocab_experts).cpu())
        acc["prob_top1"] = (torch.bincount(
            probs_top1, minlength=vocab_experts).cpu()
            if acc["prob_top1"] is None else
            acc["prob_top1"] + torch.bincount(
                probs_top1, minlength=vocab_experts).cpu())
        acc["selected_order_sha256"].update(
            selected.cpu().contiguous().numpy().tobytes())
        expected = route.probabilities.detach().topk(
            selected.shape[-1], dim=-1).indices
        if not torch.equal(selected, expected):
            acc["selected_order_mismatch"] += 1
        if not torch.equal(ordered, probs_top1):
            acc["top1_probability_mismatch"] += 1
        acc["route_calls"] += 1
        acc["selected_rows"] += int(selected.shape[0])


def merge_route(target, source):
    for key in ("ordered_top1", "topk_set", "prob_top1"):
        target[key] = (source[key] if target[key] is None
                       else target[key] + source[key])
    target["selected_order_sha256"].update(
        source["selected_order_sha256"].digest())
    for key in ("selected_order_mismatch", "top1_probability_mismatch",
                "route_calls", "selected_rows"):
        target[key] += source[key]


def route_summary(acc, vocab_experts):
    result = {}
    for key in ("ordered_top1", "topk_set", "prob_top1"):
        values = (acc[key] if acc[key] is not None
                  else torch.zeros(vocab_experts, dtype=torch.long))
        result[key] = {
            "loads": [int(value) for value in values.tolist()],
            "dead": int((values == 0).sum()),
            "total": int(values.sum()),
        }
    result["selected_order_sha256"] = acc["selected_order_sha256"].hexdigest()
    result["selected_order_mismatch"] = acc["selected_order_mismatch"]
    result["top1_probability_mismatch"] = acc["top1_probability_mismatch"]
    result["route_calls"] = acc["route_calls"]
    result["selected_rows"] = acc["selected_rows"]
    result["label_note"] = (
        "ordered_top1 is selected[:,0]; topk_set counts every selected ID; "
        "prob_top1 is probabilities.argmax. Attempt-001 only reported a "
        "top-k-set-like label; this record separates the three.")
    return result


def aggregate_by(rows, key):
    table = {}
    for row in rows:
        name = row[key]
        entry = table.setdefault(name, empty_totals())
        add_totals(entry, {field: row[field] for field in entry})
    return {name: summarize_totals(value) for name, value in sorted(table.items())}


def group_rows(rows, block_to_group):
    groups = {}
    for row in rows:
        name = block_to_group[row["block_id"]]
        entry = groups.setdefault(name, empty_totals())
        add_totals(entry, {field: row[field] for field in entry})
    return groups


def evaluate(model, stream, block_ids, panel_ids, device, vocab_experts,
             stage=None, liveness=None):
    model.eval()
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    rows = []
    totals = empty_totals()
    panel_totals = empty_totals()
    routes = route_accumulator()
    heartbeat = mtp.Heartbeat(liveness) if liveness else None
    if heartbeat is not None:
        heartbeat.start()
    try:
        with torch.inference_mode():
            for index, block_id in enumerate(block_ids):
                block = stream.read_block(block_id)
                inputs, valid, labels = tensors(block, device)
                out = model(*inputs, valid, loops=2, readouts=(1, 2),
                            offset2_depths=(1, 2))
                final = out.logits[2]
                content = score(final, labels[1], block["content_mask"][1],
                                block["target_bytes"][1])
                eos = score(final, labels[1], block["eos_mask"][1],
                            block["target_bytes"][1])
                offset1 = score(out.offset2[1], labels[2],
                                block["content_mask"][2],
                                block["target_bytes"][2])
                offset1_eos = score(out.offset2[1], labels[2],
                                    block["eos_mask"][2],
                                    block["target_bytes"][2])
                offset2 = score(out.offset2[2], labels[2],
                                block["content_mask"][2],
                                block["target_bytes"][2])
                offset2_eos = score(out.offset2[2], labels[2],
                                    block["eos_mask"][2],
                                    block["target_bytes"][2])
                row = {
                    "block_id": block_id,
                    "domain": block["meta"]["domain"],
                    "language": block["meta"]["language"],
                    "group_id": block["meta"]["group_id"],
                    "panel": block_id in panel_ids,
                    "content": content,
                    "eos": eos,
                    "offset2_depth1": offset1,
                    "offset2_depth1_eos": offset1_eos,
                    "offset2_depth2": offset2,
                    "offset2_depth2_eos": offset2_eos,
                }
                rows.append(row)
                add_totals(totals, {field: row[field] for field in totals})
                if row["panel"]:
                    add_totals(panel_totals,
                               {field: row[field] for field in panel_totals})
                route_update(routes, out.routing, vocab_experts)
                if stage is not None and (index + 1) % 16 == 0:
                    mtp.write_atomic(stage, {
                        "updated_monotonic": time.monotonic(),
                        "phase": "eval", "blocks": index + 1,
                        "total": len(block_ids)})
            if is_cuda:
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
    finally:
        if heartbeat is not None:
            heartbeat.stop()
    peak_allocated = (int(torch.cuda.max_memory_allocated(device))
                      if is_cuda else None)
    peak_reserved = (int(torch.cuda.max_memory_reserved(device))
                     if is_cuda else None)
    return {
        "rows": rows,
        "totals": totals,
        "panel_totals": panel_totals,
        "routes": routes,
        "seconds": seconds,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
    }


def checkpoint_identity(state, config, manifest_sha, plan=None,
                        plan_sha=None, arm=None):
    identity = state.get("identity", {})
    result = {
        "config_sha256": identity.get("config_sha256"),
        "config_match": identity.get("config_sha256")
        == common.sha256_bytes(common.canonical(config)),
        "manifest_sha256": identity.get("manifest_sha256"),
        "manifest_match": identity.get("manifest_sha256") == manifest_sha,
        "objective": identity.get("objective"),
        "arm": identity.get("arm"),
    }
    if plan is not None:
        result["plan_sha256"] = identity.get("plan_sha256")
        result["plan_match"] = identity.get("plan_sha256") == plan_sha
        result["plan_order_match"] = (
            identity.get("plan_order_sha256") == plan["order_sha256"])
    if arm is not None:
        result["arm_match"] = identity.get("arm") == arm
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--panel-only", action="store_true")
    parser.add_argument("--label-filter", default=None)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries = load(args.checkpoints)
    if args.label_filter:
        entries = [row for row in entries if row["label"] == args.label_filter]
    stream = common.IndependentStream.open(args.dataset_root,
                                           args.manifest_sha256)
    if len(stream.block_ids("validation")) != stream.block_count("validation"):
        raise RuntimeError("validation block range mismatch")
    panel_doc = load(args.panel)
    panel_ids = set(panel_doc["block_ids"])
    validation_ids = stream.block_ids("validation")
    if not panel_ids.issubset(set(validation_ids)):
        raise RuntimeError("panel is not a subset of validation")
    plan = load(args.plan) if args.plan else None
    plan_sha = sha_file(args.plan) if args.plan else None
    if args.panel_only:
        block_ids = sorted(panel_ids)
    else:
        block_ids = validation_ids[:args.limit] if args.limit else validation_ids
    if args.device == "cuda":
        t50.configure_cuda()
        total_memory = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            args.allocator_fraction, torch.cuda.current_device())
    else:
        total_memory = 0
    summary = {
        "schema": "splot-t0089-full-eval-v2",
        "dataset_manifest_sha256": args.manifest_sha256,
        "panel_sha256": sha_file(args.panel),
        "panel_blocks": len(panel_ids),
        "validation_blocks": len(validation_ids),
        "scored_blocks": len(block_ids),
        "device": args.device,
        "allocator_cap_bytes": int(total_memory * args.allocator_fraction)
        if args.device == "cuda" else None,
        "checkpoints": {},
        "test_blocks_read": False,
    }
    for index, entry in enumerate(entries):
        label = entry["label"]
        config = load(entry["config"])
        state = torch.load(entry["path"], map_location="cpu", weights_only=True)
        t50.seed_all(config["training"]["seed"])
        model, family, _ = t50.build_model(config, args.device)
        if family != "splot":
            raise RuntimeError("SPLOT model required")
        model.load_state_dict(state["model"])
        model.eval()
        model_digest = parameter_digest(model)
        identity = checkpoint_identity(
            state, config, args.manifest_sha256,
            plan=(plan if entry.get("kind") == "arm" else None),
            plan_sha=(plan_sha if entry.get("kind") == "arm" else None),
            arm=entry.get("arm"))
        record = {
            "label": label,
            "kind": entry.get("kind"),
            "checkpoint_bytes": Path(entry["path"]).stat().st_size,
            "checkpoint_sha256": sha_file(entry["path"]),
            "config_sha256": common.sha256_bytes(common.canonical(config)),
            "model_digest": model_digest,
            "model_parameters": sum(parameter.numel()
                                    for parameter in model.parameters()),
            "identity": identity,
            "master": {},
            "deployed": {},
            "payload_bytes": None,
            "payload_sha256": None,
        }
        for mode in ("master", "deployed"):
            if mode == "master":
                context = None
                run = evaluate(model, stream, block_ids, panel_ids, args.device,
                               model.core[0].moe.router.weight.shape[0],
                               stage=args.stage, liveness=args.liveness)
            else:
                qat_state = select_expert_qat(model, PTQ_POLICY)
                payload, metadata = qat_state.pack()
                record["payload_bytes"] = len(payload)
                record["payload_sha256"] = common.sha256_bytes(payload)
                record["qat_inventory"] = metadata
                context = deployed_state(model, qat_state, payload)
                context.__enter__()
                run = evaluate(model, stream, block_ids, panel_ids, args.device,
                               model.core[0].moe.router.weight.shape[0],
                               stage=args.stage, liveness=args.liveness)
            if context is not None:
                context.__exit__(None, None, None)
            rows = run["rows"]
            totals = run["totals"]
            panel_totals = run["panel_totals"]
            groups = group_rows(rows, {row["block_id"]: row["group_id"]
                                       for row in rows})
            record[mode] = {
                "totals": summarize_totals(totals),
                "panel_totals": summarize_totals(panel_totals),
                "by_domain": aggregate_by(rows, "domain"),
                "by_language": aggregate_by(rows, "language"),
                "routes": route_summary(run["routes"],
                                        model.core[0].moe.router.weight.shape[0]),
                "seconds": run["seconds"],
                "peak_allocated_bytes": run["peak_allocated_bytes"],
                "peak_reserved_bytes": run["peak_reserved_bytes"],
                "blocks_per_second": (len(rows) / run["seconds"]
                                      if run["seconds"] else None),
                "group_count": len(groups),
            }
            group_doc = {name: summarize_totals(value)
                         for name, value in sorted(groups.items())}
            common.write_json(out / f"groups-{label}-{mode}.json", group_doc)
            panel_groups = group_rows(
                [row for row in rows if row["panel"]],
                {row["block_id"]: row["group_id"] for row in rows})
            panel_group_doc = {name: summarize_totals(value)
                               for name, value in sorted(panel_groups.items())}
            common.write_json(out / f"groups-panel-{label}-{mode}.json",
                              panel_group_doc)
            record[mode]["panel_group_count"] = len(panel_group_doc)
            block_path = out / f"blocks-{label}-{mode}.jsonl"
            with block_path.open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row, sort_keys=True,
                                            allow_nan=False) + "\n")
            record[mode]["block_rows_sha256"] = sha_file(block_path)
            record[mode]["block_rows_bytes"] = block_path.stat().st_size
            record[mode]["block_rows_published"] = False
        if parameter_digest(model) != model_digest:
            raise RuntimeError("master weights were not restored after deployed run")
        record["master_restored_exact"] = True
        summary["checkpoints"][label] = record
        common.write_json(out / f"eval-{label}.json", record)
        print(json.dumps({
            "label": label,
            "master_bits_per_byte": record["master"]["totals"]["content"]["bits_per_byte"],
            "deployed_bits_per_byte": record["deployed"]["totals"]["content"]["bits_per_byte"],
            "master_seconds": record["master"]["seconds"],
            "deployed_seconds": record["deployed"]["seconds"],
        }, indent=2), flush=True)
    common.write_json(out / "full-eval-summary.json", summary)
    print(json.dumps({
        "checkpoints": sorted(summary["checkpoints"]),
        "scored_blocks": summary["scored_blocks"],
        "panel_blocks": summary["panel_blocks"],
    }, indent=2))


if __name__ == "__main__":
    main()
