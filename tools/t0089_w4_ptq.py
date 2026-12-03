"""T0089 expert W4A32 PTQ pack/deploy diagnostics on a frozen checkpoint.

No training, no native INT4 claim and no mutation of the source checkpoint.
The packed artifact is written only to a private local path; evidence publishes
its hash and byte count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0050_pretraining as t50
import t0066_mtp_common as mtp
from splot.fast_decode import DeviceRunner, decode_d2_joint
from splot.qat import (QATSchedule, deployed_state, fake_quantize_weight,
                       pack_quantized, quantize_weight, select_expert_qat,
                       unpack_packed)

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
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_tokens(tokens):
    return hashlib.sha256(json.dumps(list(tokens), separators=(",", ":")).encode()).hexdigest()


def collate(block, device):
    inputs = tuple(torch.tensor([block[key]], dtype=torch.long, device=device)
                   for key in ("input_ids", "document_ids", "position_ids"))
    valid = torch.tensor([block["valid"]], dtype=torch.bool, device=device)
    labels = {key: torch.tensor([block["labels"][key]], dtype=torch.long,
                                device=device) for key in (1, 2)}
    return (*inputs, valid), labels


def target_bytes(block, offset):
    lengths = block["token_byte_lengths"]
    result = [0] * 512
    for index in range(512 - offset):
        result[index] = lengths[index + offset]
    return result


def score(logits, labels, mask, byte_lengths):
    labels = labels.reshape(-1)
    mask = mask.reshape(-1)
    selected = mask & labels.ne(IGNORE)
    count = int(selected.sum())
    if count == 0:
        return {"count": 0, "nll_sum": 0.0, "bytes": 0, "bpb": None,
                "accuracy": None}
    nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                          labels, reduction="none", ignore_index=IGNORE)
    total = float(nll[selected].sum())
    byte_lengths = torch.tensor(byte_lengths, dtype=torch.long,
                                device=logits.device).reshape(-1)
    byte_count = int(byte_lengths[selected].sum())
    correct = int((logits.argmax(-1).reshape(-1)[selected]
                   == labels[selected]).sum())
    return {"count": count, "nll_sum": total, "bytes": byte_count,
            "bpb": total / byte_count if byte_count else None,
            "accuracy": correct / count}


def evaluate(model, dataset, block_ids, device, prompts, decode=True):
    model.eval()
    totals = {
        "content": {"count": 0, "nll_sum": 0.0, "bytes": 0},
        "eos": {"count": 0, "nll_sum": 0.0},
        "offset2_depth1": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
        "offset2_depth2": {"count": 0, "nll_sum": 0.0, "bytes": 0, "correct": 0},
    }
    by_domain = {}
    by_language = {}
    routes = []
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for block_id in block_ids:
            block = dataset.read_block(block_id)
            inputs, labels = collate(block, device)
            out = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
            final = out.logits[2]
            content_mask = (labels[1] != IGNORE) & (labels[1] != EOS)
            eos_mask = labels[1] == EOS
            content = score(final, labels[1], content_mask,
                            target_bytes(block, 1))
            eos = score(final, labels[1], eos_mask,
                        target_bytes(block, 1))
            for key in ("content", "eos"):
                totals[key]["count"] += content["count"] if key == "content" else eos["count"]
                totals[key]["nll_sum"] += content["nll_sum"] if key == "content" else eos["nll_sum"]
                if key == "content":
                    totals[key]["bytes"] += content["bytes"]
            for depth in (1, 2):
                result = score(out.offset2[depth], labels[2],
                               (labels[2] != IGNORE) & (labels[2] != EOS),
                               target_bytes(block, 2))
                entry = totals[f"offset2_depth{depth}"]
                entry["count"] += result["count"]
                entry["nll_sum"] += result["nll_sum"]
                entry["bytes"] += result["bytes"]
                entry["correct"] += int((result["accuracy"] or 0.0)
                                        * result["count"])
            for table, key in ((by_domain, block["domain"]),
                               (by_language, block["language"])):
                entry = table.setdefault(key, {"count": 0, "nll_sum": 0.0,
                                               "bytes": 0})
                entry["count"] += content["count"]
                entry["nll_sum"] += content["nll_sum"]
                entry["bytes"] += content["bytes"]
            routes.append({str(key): route.selected.detach().cpu()
                           for key, route in out.routing})
        torch.cuda.synchronize(device)
        eval_seconds = time.perf_counter() - started
        decode_result = None
        if decode:
            runner = DeviceRunner(model, loops=2, readouts=(1, 2),
                                  offset2_depths=(1,))
            runs = []
            for row in prompts["old_prompts"]:
                tokens = row["tokens"]
                for context in (128, 512):
                    result = decode_d2_joint(runner, tokens[:context], 32)
                    runs.append({
                        "group_id": row["group_id"],
                        "language": row["language"],
                        "context": context,
                        "tokens_sha256": sha_tokens(result.tokens),
                        "accepted": result.accepted,
                        "rejected": result.rejected,
                        "proposed": result.proposed,
                        "target_calls": result.target_calls,
                        "shallow_calls": result.shallow_calls,
                    })
            decode_result = runs
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    return {
        "totals": totals,
        "by_domain": by_domain,
        "by_language": by_language,
        "routes": routes,
        "decode": decode_result,
        "eval_seconds": eval_seconds,
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_reserved,
    }


def route_agreement(master, deployed):
    exact = 0
    total = 0
    jaccard = []
    for left, right in zip(master, deployed):
        if set(left) != set(right):
            raise RuntimeError("route key mismatch")
        for key in left:
            a = left[key]
            b = right[key]
            if a.shape != b.shape:
                raise RuntimeError("route shape mismatch")
            exact += int((a == b).all(-1).sum())
            total += a.shape[0]
            for row_a, row_b in zip(a.tolist(), b.tolist()):
                set_a, set_b = set(row_a), set(row_b)
                jaccard.append(len(set_a & set_b) / max(1, len(set_a | set_b)))
    return {"top1_exact_fraction": exact / max(1, total),
            "mean_jaccard": statistics.mean(jaccard) if jaccard else None,
            "tokens": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--eval-blocks", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--artifact-out", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()

    def stage(phase, **extra):
        if args.stage is not None:
            value = {"updated_monotonic": time.monotonic(), "phase": phase}
            value.update(extra)
            mtp.write_atomic(args.stage, value)

    stage("start")
    checkpoint_sha = sha_file(args.checkpoint)
    if checkpoint_sha != args.expected_checkpoint_sha256:
        raise RuntimeError("checkpoint hash mismatch")
    config = load(args.config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["identity"].get("config_sha256") != mtp.sha(config):
        raise RuntimeError("checkpoint config mismatch")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    blocks = load(args.eval_blocks)
    if blocks["manifest_sha256"] != dataset.manifest_sha256:
        raise RuntimeError("eval block manifest mismatch")
    prompts = load(args.prompts)
    t50.configure_cuda()
    model, family, _ = t50.build_model(config, args.device)
    if family != "splot":
        raise RuntimeError("SPLOT required")
    model.load_state_dict(state["model"])
    qat = select_expert_qat(model, PTQ_POLICY)
    schedule = QATSchedule.from_policy(PTQ_POLICY)
    if schedule.mode != "ptq":
        raise RuntimeError("PTQ schedule required")

    # Independent codec/fake-quant oracle on every selected tensor.
    codec_checks = []
    for name, weight in qat.selected_weights():
        dequant, codes, scales = quantize_weight(weight)
        fake = fake_quantize_weight(weight)
        if not torch.equal(dequant, fake):
            raise RuntimeError(f"fake-quant mismatch: {name}")
        if codes.min().item() < -7 or codes.max().item() > 7:
            raise RuntimeError(f"code range mismatch: {name}")
        if not torch.isfinite(scales).all():
            raise RuntimeError(f"scale not finite: {name}")
        codec_checks.append({"name": name, "shape": list(weight.shape),
                             "numel": weight.numel()})
    stage("codec", tensors=len(codec_checks))
    pack_started = time.perf_counter()
    payload, metadata = qat.pack()
    pack_seconds = time.perf_counter() - pack_started
    decoded = unpack_packed(payload)
    if decoded["metadata"]["sha256"] != hashlib.sha256(payload).hexdigest():
        raise RuntimeError("codec digest mismatch")
    for name, weight in qat.selected_weights():
        row = decoded["tensors"][name]
        reference = fake_quantize_weight(weight).detach().cpu()
        observed = torch.tensor(row["dequant"], dtype=torch.float32).reshape(row["shape"])
        if not torch.equal(reference, observed):
            raise RuntimeError(f"decoded weight mismatch: {name}")
    args.artifact_out.parent.mkdir(parents=True, exist_ok=True)
    args.artifact_out.write_bytes(payload)

    stage("pack", bytes=len(payload))
    stage("master")
    master = evaluate(model, dataset, blocks["block_ids"], args.device, prompts)
    stage("deployed")
    with deployed_state(model, qat, payload):
        deployed = evaluate(model, dataset, blocks["block_ids"], args.device, prompts)
    if sha_file(args.checkpoint) != checkpoint_sha:
        raise RuntimeError("source checkpoint was mutated")
    master_routes = master.pop("routes")
    deployed_routes = deployed.pop("routes")

    report = qat.report(sum(p.numel() for p in model.parameters()),
                        packed=(payload, metadata))
    result = {
        "schema": "splot-t0089-w4-ptq-v1",
        "checkpoint_sha256": checkpoint_sha,
        "config_sha256": mtp.sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "eval_blocks_sha256": sha_file(args.eval_blocks),
        "prompts_sha256": sha_file(args.prompts),
        "policy": PTQ_POLICY,
        "schedule": schedule.report(),
        "codec": {
            "tensor_count": len(codec_checks),
            "tensors": codec_checks,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "payload_bytes": len(payload),
            "pack_seconds": pack_seconds,
            "strict_decode": {"sha256": decoded["metadata"]["sha256"],
                              "tensor_count": decoded["metadata"]["tensor_count"],
                              "total_bytes": decoded["metadata"]["total_bytes"]},
            "fake_quant_equal": True,
        },
        "report": report,
        "master": master,
        "deployed": deployed,
        "route_agreement": route_agreement(master_routes, deployed_routes),
        "master_minus_deployed": {
            "content_nll": master["totals"]["content"]["nll_sum"]
            - deployed["totals"]["content"]["nll_sum"],
            "content_bpb": (
                (master["totals"]["content"]["nll_sum"]
                 / master["totals"]["content"]["bytes"])
                - (deployed["totals"]["content"]["nll_sum"]
                   / deployed["totals"]["content"]["bytes"])),
            "eos_nll": master["totals"]["eos"]["nll_sum"]
            - deployed["totals"]["eos"]["nll_sum"],
        },
        "decode_identity": {
            "runs": len(master["decode"] or []),
            "exact": sum(a["tokens_sha256"] == b["tokens_sha256"]
                         for a, b in zip(master["decode"], deployed["decode"])),
            "master_accepted": sum(row["accepted"] for row in master["decode"]),
            "deployed_accepted": sum(row["accepted"] for row in deployed["decode"]),
        },
        "notes": [
            "Dequantized FP32 reference; no native INT4 kernel.",
            "Packed bytes are artifact bytes, not resident VRAM.",
            "Source checkpoint is immutable and was not modified.",
        ],
        "test_blocks_read": False,
    }
    if heartbeat is not None:
        heartbeat.stop()
    stage("done")
    write(args.out, result)
    print(json.dumps({
        "checkpoint": checkpoint_sha[:12],
        "payload_bytes": len(payload),
        "master_content_bpb": master["totals"]["content"]["nll_sum"]
        / master["totals"]["content"]["bytes"],
        "deployed_content_bpb": deployed["totals"]["content"]["nll_sum"]
        / deployed["totals"]["content"]["bytes"],
        "route_exact": result["route_agreement"]["top1_exact_fraction"],
        "decode_exact": result["decode_identity"]["exact"],
    }, indent=2))


if __name__ == "__main__":
    main()
