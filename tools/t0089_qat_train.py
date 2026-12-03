"""T0089 fresh 24M-per-arm expert W4A32 QAT comparison (P/F/L).

One owned worker trains one arm on the frozen v4 pilot stream.  The three arms
share the initial model, plan, optimizer partition, objective and evaluation.
No baseline or source code is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import t0073_common as common
from splot.qat import (QATController, QATSchedule, deployed_state,
                       select_expert_qat, validate_policy)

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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(common.canonical(value)).hexdigest()


def collate(blocks, device):
    return t52.collate(blocks, device)


def target_bytes(block, offset):
    lengths = block["token_byte_lengths"]
    return [lengths[index + offset] if index + offset < 512 else 0
            for index in range(512)]


def score(logits, labels, mask, byte_lengths):
    labels = labels.reshape(-1)
    mask = mask.reshape(-1)
    selected = mask & labels.ne(IGNORE)
    count = int(selected.sum())
    if count == 0:
        return {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0}
    nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                          labels, reduction="none", ignore_index=IGNORE)
    total = float(nll[selected].sum())
    byte_lengths = torch.tensor(byte_lengths, dtype=torch.long,
                                device=logits.device).reshape(-1)
    byte_count = int(byte_lengths[selected].sum())
    correct = int((logits.argmax(-1).reshape(-1)[selected]
                   == labels[selected]).sum())
    return {"count": count, "nll_sum": total, "bytes": byte_count,
            "correct": correct}


def evaluate(model, dataset, block_ids, device):
    model.eval()
    per_block = []
    by_domain = {}
    by_language = {}
    loads = None
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for block_id in block_ids:
            block = dataset.read_block(block_id)
            inputs, labels = collate([block], device)
            out = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
            final = out.logits[2]
            content = score(final, labels[1],
                            (labels[1] != IGNORE) & (labels[1] != EOS),
                            target_bytes(block, 1))
            eos = score(final, labels[1], labels[1] == EOS,
                        target_bytes(block, 1))
            offset1 = score(out.offset2[1], labels[2],
                            (labels[2] != IGNORE) & (labels[2] != EOS),
                            target_bytes(block, 2))
            offset2 = score(out.offset2[2], labels[2],
                            (labels[2] != IGNORE) & (labels[2] != EOS),
                            target_bytes(block, 2))
            per_block.append({
                "block_id": block_id,
                "domain": block["domain"],
                "language": block["language"],
                "content": content,
                "eos": eos,
                "offset2_depth1": offset1,
                "offset2_depth2": offset2,
            })
            for table, key in ((by_domain, block["domain"]),
                               (by_language, block["language"])):
                entry = table.setdefault(key, {
                    "content": {"count": 0, "nll_sum": 0.0, "bytes": 0},
                    "eos": {"count": 0, "nll_sum": 0.0},
                })
                entry["content"]["count"] += content["count"]
                entry["content"]["nll_sum"] += content["nll_sum"]
                entry["content"]["bytes"] += content["bytes"]
                entry["eos"]["count"] += eos["count"]
                entry["eos"]["nll_sum"] += eos["nll_sum"]
            for _, route in out.routing:
                counts = torch.bincount(route.selected.reshape(-1),
                                        minlength=route.probabilities.shape[-1])
                loads = counts if loads is None else loads + counts
        if is_cuda:
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
    total_content = {
        "count": sum(row["content"]["count"] for row in per_block),
        "nll_sum": sum(row["content"]["nll_sum"] for row in per_block),
        "bytes": sum(row["content"]["bytes"] for row in per_block),
    }
    total_eos = {
        "count": sum(row["eos"]["count"] for row in per_block),
        "nll_sum": sum(row["eos"]["nll_sum"] for row in per_block),
    }
    total_offset = {}
    for depth in (1, 2):
        total_offset[f"depth{depth}"] = {
            "count": sum(row[f"offset2_depth{depth}"]["count"] for row in per_block),
            "nll_sum": sum(row[f"offset2_depth{depth}"]["nll_sum"] for row in per_block),
            "bytes": sum(row[f"offset2_depth{depth}"]["bytes"] for row in per_block),
            "correct": sum(row[f"offset2_depth{depth}"]["correct"] for row in per_block),
        }
    return {
        "per_block": per_block,
        "content": total_content,
        "eos": total_eos,
        "offset2": total_offset,
        "by_domain": by_domain,
        "by_language": by_language,
        "route_loads": loads.tolist() if loads is not None else None,
        "route_dead": int(loads.eq(0).sum()) if loads is not None else None,
        "eval_seconds": seconds,
        "peak_allocated_bytes": (int(torch.cuda.max_memory_allocated(device))
                                 if is_cuda else None),
        "peak_reserved_bytes": (int(torch.cuda.max_memory_reserved(device))
                                if is_cuda else None),
    }


def summarize(evaluation):
    content = evaluation["content"]
    eos = evaluation["eos"]
    return {
        "content_bpb": (content["nll_sum"] / content["bytes"]
                        if content["bytes"] else None),
        "content_nll": content["nll_sum"],
        "content_targets": content["count"],
        "content_bytes": content["bytes"],
        "eos_nll": eos["nll_sum"],
        "eos_count": eos["count"],
        "offset2": {
            key: {
                "nll": value["nll_sum"],
                "count": value["count"],
                "bpb": (value["nll_sum"] / value["bytes"]
                        if value["bytes"] else None),
                "accuracy": (value["correct"] / value["count"]
                             if value["count"] else None),
            } for key, value in evaluation["offset2"].items()
        },
        "route_dead": evaluation["route_dead"],
        "eval_seconds": evaluation["eval_seconds"],
        "peak_allocated_bytes": evaluation["peak_allocated_bytes"],
        "peak_reserved_bytes": evaluation["peak_reserved_bytes"],
    }


def checkpoint_state(identity, model, optimizer, device, step, content_tokens,
                     history, order_sha):
    return {
        "identity": identity,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": t52.snapshot_rng(device),
        "step": step,
        "content_tokens": content_tokens,
        "history": history,
        "history_sha256": hashlib.sha256(
            common.canonical(history)).hexdigest(),
        "history_count": len(history),
        "order_sha256": order_sha,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--identity", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("P", "F", "L"))
    parser.add_argument("--eval-blocks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        raise FileExistsError("arm output must be empty")
    config = load(args.config)
    plan_doc = load(args.plan)
    plan = plan_doc["plan"]
    if sum(row["content"] for row in plan) != plan_doc["total"]:
        raise RuntimeError("plan content summary mismatch")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    if dataset.manifest_sha256 != args.manifest_sha256:
        raise RuntimeError("manifest mismatch")
    eval_blocks = load(args.eval_blocks)
    if eval_blocks["manifest_sha256"] != args.manifest_sha256:
        raise RuntimeError("eval block manifest mismatch")
    if args.device == "cuda":
        t50.configure_cuda()
        total_memory = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            args.allocator_fraction, torch.cuda.current_device())
    else:
        total_memory = 0
    t50.seed_all(config["training"]["seed"])
    model, family, optimizer, optimizer_policy, objective = t52.build(
        config, args.device)
    if family != "splot":
        raise RuntimeError("SPLOT required")
    qat_policy = config["training"].get("qat")
    controller = QATController(model, qat_policy) if qat_policy else None
    if controller is not None:
        validate_policy(qat_policy)
        if controller.schedule.total_updates != len(plan):
            raise RuntimeError("QAT schedule total does not match plan")
    identity = {
        "schema": "splot-t0089-arm-identity-v1",
        "arm": args.arm,
        "manifest_sha256": dataset.manifest_sha256,
        "config_sha256": canonical_sha(config),
        "plan_sha256": sha_file(args.plan),
        "plan_order_sha256": plan_doc["order_sha256"],
        "eval_blocks_sha256": sha_file(args.eval_blocks),
        "qat": qat_policy,
        "seed": config["training"]["seed"],
        "batch_size": config["training"]["batch_size"],
        "objective": f"{config['training']['mode']}-loops{config['training']['loops']}",
        "test_blocks_read": False,
    }
    checkpoint_path = out / "checkpoint.pt"
    history = []
    order_rows = []
    start_step = 0
    if args.resume and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu",
                           weights_only=True)
        if state["identity"] != identity:
            raise RuntimeError("resume identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        t52.restore_rng(state["rng"])
        history = state["history"]
        start_step = state["step"]
        if start_step > len(plan):
            raise RuntimeError("resume step exceeds plan")
        for index, row in enumerate(history):
            if row["block_ids"] != plan[index]["block_ids"]:
                raise RuntimeError("resume history does not match plan")
        order_rows = [{"step": row["step"], "block_ids": row["block_ids"],
                       "content_after": row["content_after"]}
                      for row in history]
    order_path = out / "order.jsonl"
    history_path = out / "history.jsonl"
    if not args.resume:
        order_path.write_text("")
        history_path.write_text("")
    else:
        if not order_path.exists():
            with order_path.open("w") as handle:
                for row in order_rows:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
        if not history_path.exists():
            with history_path.open("w") as handle:
                for row in history:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")

    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()
    stop = threading.Event()

    def progress():
        while not stop.wait(2.0):
            if args.stage is not None:
                mtp.write_atomic(args.stage, {
                    "updated_monotonic": time.monotonic(),
                    "phase": "train",
                    "step": len(history),
                    "updates": len(plan),
                    "content_after": history[-1]["content_after"] if history else 0,
                })

    thread = threading.Thread(target=progress, daemon=True)
    thread.start()
    marks = plan_doc["checkpoints"]
    milestone_steps = {
        int(value["step"]): (key, value)
        for key, value in marks.items()
    }
    if args.resume:
        for step, (key, _) in milestone_steps.items():
            if step <= start_step and not (out / f"eval-{key}.json").exists():
                raise RuntimeError(f"resume passed unsaved milestone {key}")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    last_content = history[-1]["content_after"] if history else 0
    try:
        for step in range(start_step, len(plan)):
            item = plan[step]
            blocks = [dataset.read_block(block_id) for block_id in item["block_ids"]]
            inputs, labels = collate(blocks, args.device)
            qat_applied = (controller.prepare_step(step)
                           if controller is not None else False)
            if torch.cuda.is_available() and args.device == "cuda":
                torch.cuda.reset_peak_memory_stats(args.device)
            t50.sync(args.device)
            step_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = objective(model, inputs, labels)
            if not torch.isfinite(output.total):
                raise FloatingPointError(f"nonfinite objective at step {step + 1}")
            output.total.backward()
            if not all(torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()
                       if parameter.grad is not None):
                raise FloatingPointError(f"nonfinite gradient at step {step + 1}")
            optimizer.step()
            t50.sync(args.device)
            step_seconds = time.perf_counter() - step_started
            if not all(torch.isfinite(parameter).all()
                       for parameter in model.parameters()):
                raise FloatingPointError(f"nonfinite parameter at step {step + 1}")
            last_content = item["content_after"]
            row = {
                "step": step + 1,
                "block_ids": item["block_ids"],
                "content": item["content"],
                "content_after": last_content,
                "valid_tokens": int(inputs[3].sum()),
                "ntp_labels": int(labels[1].ne(IGNORE).sum()),
                "offset2_labels": int(labels[2].ne(IGNORE).sum()),
                "objective": float(output.total.detach()),
                "final_ntp": float(output.final_ntp.detach()),
                "early_ntp": float(output.early_ntp.detach()),
                "offset2": float(output.offset2.detach()),
                "balance": float(output.balance.detach()),
                "qat_applied": bool(qat_applied),
                "step_seconds": step_seconds,
                "peak_allocated_bytes": (torch.cuda.max_memory_allocated(args.device)
                                         if args.device == "cuda" else None),
                "peak_reserved_bytes": (torch.cuda.max_memory_reserved(args.device)
                                        if args.device == "cuda" else None),
            }
            history.append(row)
            order_rows.append({"step": step + 1,
                               "block_ids": item["block_ids"],
                               "content_after": last_content})
            with history_path.open("a") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            with order_path.open("a") as handle:
                handle.write(json.dumps(order_rows[-1], sort_keys=True) + "\n")
            if (step + 1) % args.checkpoint_interval == 0:
                state = checkpoint_state(identity, model, optimizer, args.device,
                                         step + 1, last_content, history,
                                         plan_doc["order_sha256"])
                t52.atomic_checkpoint(checkpoint_path, state)
            if step + 1 in milestone_steps:
                milestone_key, milestone_value = milestone_steps[step + 1]
                state = checkpoint_state(identity, model, optimizer, args.device,
                                         step + 1, last_content, history,
                                         plan_doc["order_sha256"])
                milestone_path = out / f"checkpoint-{milestone_key}.pt"
                t52.atomic_checkpoint(milestone_path, state)
                if controller is not None:
                    controller.finish()
                master = evaluate(model, dataset, eval_blocks["block_ids"], args.device)
                if controller is not None:
                    qat_state = controller.state
                    payload, metadata = controller.pack()
                else:
                    qat_state = select_expert_qat(model, PTQ_POLICY)
                    payload, metadata = qat_state.pack()
                with deployed_state(model, qat_state, payload):
                    deployed = evaluate(model, dataset, eval_blocks["block_ids"],
                                        args.device)
                report = qat_state.report(
                    sum(parameter.numel() for parameter in model.parameters()),
                    packed=(payload, metadata))
                write(out / f"eval-{milestone_key}.json", {
                    "schema": "splot-t0089-arm-eval-v1",
                    "arm": args.arm,
                    "milestone": milestone_value["content_after"],
                    "step": step + 1,
                    "master": master,
                    "deployed": deployed,
                    "master_summary": summarize(master),
                    "deployed_summary": summarize(deployed),
                    "qat_report": report,
                    "payload_sha256": hashlib.sha256(payload).hexdigest(),
                    "payload_bytes": len(payload),
                    "test_blocks_read": False,
                })
                if controller is not None and step + 1 < len(plan):
                    controller.prepare_step(step + 1)
                model.train()
        if len(history) == len(plan):
            state = checkpoint_state(identity, model, optimizer, args.device,
                                     len(plan), last_content, history,
                                     plan_doc["order_sha256"])
            t52.atomic_checkpoint(checkpoint_path, state)
            final_path = out / f"checkpoint-{plan_doc['total']}.pt"
            t52.atomic_checkpoint(final_path, state)
        report = {
            "schema": "splot-t0089-arm-run-v1",
            "arm": args.arm,
            "identity": identity,
            "config": config,
            "plan": {key: plan_doc[key] for key in
                     ("total", "steps", "unique_blocks", "checkpoints",
                      "order_sha256")},
            "qat": (controller.report(
                sum(parameter.numel() for parameter in model.parameters()))
                if controller is not None else None),
            "history": history,
            "history_sha256": hashlib.sha256(
                common.canonical(history)).hexdigest(),
            "steps": len(history),
            "content_targets": last_content,
            "wall_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": (torch.cuda.max_memory_allocated(args.device)
                                     if args.device == "cuda" else None),
            "peak_reserved_bytes": (torch.cuda.max_memory_reserved(args.device)
                                    if args.device == "cuda" else None),
            "allocator_fraction": args.allocator_fraction,
            "allocator_cap_bytes": int(total_memory * args.allocator_fraction),
            "checkpoint_inventory": [
                {"name": path.name, "bytes": path.stat().st_size,
                 "sha256": sha_file(path)}
                for path in sorted(out.glob("checkpoint*.pt"))
            ],
            "test_blocks_read": False,
        }
        write(out / "run.json", report)
        if heartbeat is not None:
            heartbeat.stop()
        if args.stage is not None:
            mtp.write_atomic(args.stage, {
                "updated_monotonic": time.monotonic(), "phase": "done",
                "step": len(history), "updates": len(plan),
                "content_after": last_content})
        print(json.dumps({"arm": args.arm, "steps": len(history),
                          "content_targets": last_content,
                          "wall_seconds": report["wall_seconds"]}, indent=2))
    finally:
        stop.set()
        thread.join(timeout=3.0)
        if heartbeat is not None:
            heartbeat.stop()


if __name__ == "__main__":
    main()
