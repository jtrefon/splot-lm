"""T0073 checkpoint evaluation: full validation, corrected MTP, routing, natural continuation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import t0069_byte_accounting as acc
import t0066_mtp_common as mtp
import t0073_common as common
import corpus_bridge_v4 as bridge
from experiment import parameter_digest, seed_all
from pretraining_stream import IGNORE
from splot.dense import segments
from splot.fast_decode import DeviceRunner, decode_d0

SPECIAL = {0, 1, 2, 3, 4, 5, 6, 7}
LN2 = math.log(2)


def tokens_for_prompt(dataset, row):
    block = dataset.read_block(row["block_id"])
    inputs, _ = t52.collate([block], "cpu")
    plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
    runs = sorted(((len(ix), ix) for ix, _ in plans[0]), reverse=True)
    tokens = [block["input_ids"][i] for i in runs[0][1]][:512]
    digest = hashlib.sha256(json.dumps(
        tokens, separators=(",", ":")).encode()).hexdigest()
    if digest != row["token_sha256"]:
        raise RuntimeError("prompt token hash mismatch")
    return tokens


def panel_metrics(model, dataset, panel, config, device, batch_size=8):
    model.eval()
    blocks = [dataset.read_block(i) for i in panel["block_ids"]]
    totals = {
        "blocks": 0, "content_labels": 0, "content_nll": 0.0,
        "content_bytes": 0, "ordinary_labels": 0, "ordinary_nll": 0.0,
        "ordinary_correct": 0, "eos_labels": 0, "eos_nll": 0.0,
        "eos_correct": 0, "early_content_labels": 0,
        "early_content_nll": 0.0, "early_content_bytes": 0,
        "early_correct": 0,
        "depth": {1: {"labels": 0, "nll": 0.0, "bytes": 0, "correct": 0},
                  2: {"labels": 0, "nll": 0.0, "bytes": 0, "correct": 0}},
    }
    cells = {}
    bins = {1: [[0, 0, 0.0] for _ in range(10)],
            2: [[0, 0, 0.0] for _ in range(10)]}
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch = blocks[start:start + batch_size]
            inputs, labels = t52.collate(batch, device)
            out = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
            nll_final = F.cross_entropy(
                out.logits[2].float().reshape(-1, out.logits[2].shape[-1]),
                labels[1].reshape(-1), reduction="none").reshape(labels[1].shape)
            nll_early = F.cross_entropy(
                out.logits[1].float().reshape(-1, out.logits[1].shape[-1]),
                labels[1].reshape(-1), reduction="none").reshape(labels[1].shape)
            nll_off = {d: F.cross_entropy(
                out.offset2[d].float().reshape(-1, out.offset2[d].shape[-1]),
                labels[2].reshape(-1), reduction="none").reshape(labels[2].shape)
                for d in (1, 2)}
            probs = {d: out.offset2[d].float().softmax(-1) for d in (1, 2)}
            for row, block in enumerate(batch):
                accounted = acc.account_block(
                    block, offsets=(1, 2), special_ids=SPECIAL)
                a1, a2 = accounted[1], accounted[2]
                content1 = [t for t in a1["targets"] if t["category"] == "content"]
                content2 = [t for t in a2["targets"] if t["category"] == "content"]
                eos = [t for t in a1["targets"] if t["category"] == "eos"]
                pos1 = [t["position"] for t in content1]
                bytes1 = sum(t["bytes"] for t in content1)
                labels_row = labels[1][row]
                ordinary = labels_row.ne(IGNORE)
                totals["blocks"] += 1
                totals["content_labels"] += len(content1)
                totals["content_bytes"] += bytes1
                totals["ordinary_labels"] += int(ordinary.sum())
                totals["eos_labels"] += len(eos)
                if pos1:
                    idx = torch.tensor(pos1, device=device)
                    totals["content_nll"] += float(nll_final[row][idx].sum())
                    totals["early_content_nll"] += float(nll_early[row][idx].sum())
                    totals["early_content_labels"] += len(pos1)
                    totals["early_content_bytes"] += bytes1
                    totals["early_correct"] += int(
                        (out.logits[1][row].argmax(-1)[idx]
                         == labels_row[idx]).sum())
                    totals["depth"][2]["labels"] += len(pos1)
                    totals["depth"][2]["nll"] += float(nll_final[row][idx].sum())
                    totals["depth"][2]["bytes"] += bytes1
                    totals["depth"][2]["correct"] += int(
                        (out.logits[2][row].argmax(-1)[idx]
                         == labels_row[idx]).sum())
                    totals["depth"][1]["labels"] += len(pos1)
                    totals["depth"][1]["nll"] += float(nll_early[row][idx].sum())
                    totals["depth"][1]["bytes"] += bytes1
                    totals["depth"][1]["correct"] += int(
                        (out.logits[1][row].argmax(-1)[idx]
                         == labels_row[idx]).sum())
                    key = (block["domain"], block["language"],
                           block["source_id"])
                    cell = cells.setdefault(key, {"labels": 0, "nll": 0.0,
                                                  "bytes": 0})
                    cell["labels"] += len(pos1)
                    cell["nll"] += float(nll_final[row][idx].sum())
                    cell["bytes"] += bytes1
                if ordinary.any():
                    totals["ordinary_nll"] += float(nll_final[row][ordinary].sum())
                    totals["ordinary_correct"] += int(
                        (out.logits[2][row].argmax(-1)[ordinary]
                         == labels_row[ordinary]).sum())
                if eos:
                    epos = torch.tensor([t["position"] for t in eos],
                                        device=device)
                    totals["eos_nll"] += float(nll_final[row][epos].sum())
                    totals["eos_correct"] += int(
                        (out.logits[2][row].argmax(-1)[epos]
                         == labels_row[epos]).sum())
                pos2 = [t["position"] for t in content2]
                bytes2 = sum(t["bytes"] for t in content2)
                if pos2:
                    idx2 = torch.tensor(pos2, device=device)
                    for d in (1, 2):
                        nll_d = nll_off[d][row][idx2]
                        conf = probs[d][row].max(-1).values[idx2]
                        correct = (out.offset2[d][row].argmax(-1)[idx2]
                                   == labels[2][row][idx2])
                        for c, ok in zip(conf.tolist(), correct.tolist()):
                            b = bins[d][min(9, int(c * 10))]
                            b[0] += 1
                            b[1] += int(ok)
                            b[2] += c
                        totals.setdefault(f"offset2_depth{d}", {
                            "labels": 0, "nll": 0.0, "bytes": 0,
                            "correct": 0})["labels"] += len(pos2)
                        totals[f"offset2_depth{d}"]["nll"] += float(nll_d.sum())
                        totals[f"offset2_depth{d}"]["bytes"] += bytes2
                        totals[f"offset2_depth{d}"]["correct"] += int(correct.sum())

    def bpb(nll, byte_count):
        return nll / (LN2 * byte_count) if byte_count else None

    def ece(d):
        total = sum(x[0] for x in bins[d])
        return (sum(x[0] / total * abs(x[2] / x[0] - x[1] / x[0])
                    for x in bins[d] if x[0]) if total else None)

    out = {
        "blocks": totals["blocks"],
        "ntp": {
            "content_labels": totals["content_labels"],
            "content_bytes": totals["content_bytes"],
            "content_nll": totals["content_nll"],
            "content_bpb": bpb(totals["content_nll"], totals["content_bytes"]),
            "ordinary_labels": totals["ordinary_labels"],
            "ordinary_nll": totals["ordinary_nll"],
            "ordinary_mean_nll": totals["ordinary_nll"] / totals["ordinary_labels"]
            if totals["ordinary_labels"] else None,
            "ordinary_accuracy": totals["ordinary_correct"]
            / totals["ordinary_labels"] if totals["ordinary_labels"] else None,
            "eos_labels": totals["eos_labels"],
            "eos_nll": totals["eos_nll"],
            "eos_mean_nll": totals["eos_nll"] / totals["eos_labels"]
            if totals["eos_labels"] else None,
            "eos_accuracy": totals["eos_correct"] / totals["eos_labels"]
            if totals["eos_labels"] else None,
        },
        "readout1": {
            "content_labels": totals["early_content_labels"],
            "content_bytes": totals["early_content_bytes"],
            "content_nll": totals["early_content_nll"],
            "content_bpb": bpb(totals["early_content_nll"],
                              totals["early_content_bytes"]),
            "content_accuracy": totals["early_correct"]
            / totals["early_content_labels"]
            if totals["early_content_labels"] else None,
        },
        "offset2": {
            f"depth{d}": {
                "content_labels": totals[f"offset2_depth{d}"]["labels"],
                "content_bytes": totals[f"offset2_depth{d}"]["bytes"],
                "content_nll": totals[f"offset2_depth{d}"]["nll"],
                "content_bpb": bpb(totals[f"offset2_depth{d}"]["nll"],
                                  totals[f"offset2_depth{d}"]["bytes"]),
                "accuracy": totals[f"offset2_depth{d}"]["correct"]
                / totals[f"offset2_depth{d}"]["labels"]
                if totals[f"offset2_depth{d}"]["labels"] else None,
                "ece": ece(d),
            } for d in (1, 2)
        },
        "r2_minus_r1_content_nll": totals["content_nll"]
        - totals["early_content_nll"],
        "cells": {f"{k[0]}|{k[1]}|{k[2]}": {
            **v, "content_bpb": bpb(v["nll"], v["bytes"])}
            for k, v in sorted(cells.items())},
    }
    return out


def routing_depth(model, dataset, config, device):
    probe = t56._probe_blocks(dataset, config)
    model.eval()
    stats = {"pools": {}, "r1_r2": {"positions": 0, "overlap": 0,
                                    "exact": 0},
             "hidden": {"tokens": 0, "delta_norm_sum": 0.0,
                        "r1_norm_sum": 0.0, "relative_sum": 0.0},
             "readout": {"content_labels": 0, "r1_nll": 0.0, "r2_nll": 0.0}}
    with torch.no_grad():
        for start in range(0, len(probe), 8):
            batch = probe[start:start + 8]
            inputs, labels = t52.collate(batch, device)
            out = model(*inputs, loops=2, readouts=(1, 2))
            valid = inputs[3]
            h1, h2 = out.hidden[1], out.hidden[2]
            delta = (h2 - h1).norm(dim=-1)
            base = h1.norm(dim=-1).clamp_min(1e-30)
            stats["hidden"]["tokens"] += int(valid.sum())
            stats["hidden"]["delta_norm_sum"] += float(delta[valid].sum())
            stats["hidden"]["r1_norm_sum"] += float(base[valid].sum())
            stats["hidden"]["relative_sum"] += float((delta[valid] / base[valid]).sum())
            nll1 = F.cross_entropy(out.logits[1].float().reshape(-1, out.logits[1].shape[-1]),
                                   labels[1].reshape(-1), reduction="none").reshape(labels[1].shape)
            nll2 = F.cross_entropy(out.logits[2].float().reshape(-1, out.logits[2].shape[-1]),
                                   labels[1].reshape(-1), reduction="none").reshape(labels[1].shape)
            for row, block in enumerate(batch):
                a = acc.account_block(block, offsets=(1,), special_ids=SPECIAL)[1]
                pos = [t["position"] for t in a["targets"] if t["category"] == "content"]
                if pos:
                    idx = torch.tensor(pos, device=device)
                    stats["readout"]["content_labels"] += len(pos)
                    stats["readout"]["r1_nll"] += float(nll1[row][idx].sum())
                    stats["readout"]["r2_nll"] += float(nll2[row][idx].sum())
            selections = {}
            for key, route in out.routing:
                stage, depth, pool = key
                if stage != "C":
                    continue
                ids = torch.full((inputs[0].shape[0], inputs[0].shape[1],
                                  route.selected.shape[-1]), -1,
                                 dtype=torch.long, device=device)
                ids.reshape(-1, route.selected.shape[-1])[route.indices] = route.selected
                selections[(depth, pool)] = ids
                item = stats["pools"].setdefault(f"{pool}-R{depth}", {
                    "tokens": 0, "assignments": [0] * route.probabilities.shape[-1],
                    "entropy": 0.0})
                counts = torch.bincount(route.selected.flatten(),
                                        minlength=route.probabilities.shape[-1])
                item["assignments"] = [a + b for a, b in zip(
                    item["assignments"], counts.cpu().tolist())]
                p = route.probabilities.double()
                item["entropy"] += float(-(p.clamp_min(1e-300).log() * p).sum(-1).sum())
                item["tokens"] += int(route.indices.numel())
            for pool in range(4):
                if (1, pool) not in selections or (2, pool) not in selections:
                    continue
                a, b = selections[(1, pool)], selections[(2, pool)]
                for row in range(a.shape[0]):
                    for t in range(a.shape[1]):
                        if not bool(valid[row, t]) or a[row, t, 0] < 0 or b[row, t, 0] < 0:
                            continue
                        sa, sb = set(a[row, t].tolist()), set(b[row, t].tolist())
                        stats["r1_r2"]["positions"] += 1
                        stats["r1_r2"]["overlap"] += bool(sa & sb)
                        stats["r1_r2"]["exact"] += sa == sb
    pos = stats["r1_r2"]["positions"]
    stats["r1_r2"]["overlap_rate"] = stats["r1_r2"]["overlap"] / pos if pos else None
    stats["r1_r2"]["exact_set_rate"] = stats["r1_r2"]["exact"] / pos if pos else None
    h = stats["hidden"]
    stats["hidden"]["mean_relative_delta"] = (h["relative_sum"] / h["tokens"]
                                              if h["tokens"] else None)
    stats["hidden"]["mean_delta_norm"] = (h["delta_norm_sum"] / h["tokens"]
                                          if h["tokens"] else None)
    r = stats["readout"]
    stats["readout"]["r1_content_bpb"] = (r["r1_nll"] / (LN2 * r["content_labels"])
                                          if r["content_labels"] else None)
    stats["readout"]["r2_content_bpb"] = (r["r2_nll"] / (LN2 * r["content_labels"])
                                          if r["content_labels"] else None)
    return stats


def natural_continuation(model, dataset, prompts, device):
    model.eval()
    rows = []
    started = time.perf_counter()
    with torch.no_grad():
        for prompt_row in prompts["old_prompts"] + prompts["new_prompts"]:
            tokens = tokens_for_prompt(dataset, prompt_row)
            for context, continuation in ((128, 32), (384, 64)):
                prompt = tokens[:context]
                natural = tokens[context:context + continuation]
                runner = DeviceRunner(model, loops=2, readouts=(2,))
                state = runner.advance(None, prompt)
                losses, correct = [], 0
                for target in natural:
                    logits = state.next_logits.detach()
                    losses.append(float(F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        torch.tensor([target], device=device)).item()))
                    correct += int(int(logits.argmax(-1).item()) == target)
                    state = runner.advance(state, [int(target)])
                prefix = runner.advance(None, prompt)
                decoded = decode_d0(runner, prompt, 32, prefix=prefix)
                generated = [int(x) for x in decoded.tokens]
                bigrams = list(zip(generated, generated[1:]))
                rows.append({
                    "prompt_id": prompt_row["block_id"],
                    "family_id": prompt_row["group_id"],
                    "context": context,
                    "continuation": continuation,
                    "teacher_forced_nll": sum(losses) / len(losses) if losses else None,
                    "teacher_forced_accuracy": correct / len(losses) if losses else None,
                    "greedy_tokens": generated,
                    "generated_unique": len(set(generated)),
                    "generated_bigrams": len(bigrams),
                    "repeated_bigrams": len(bigrams) - len(set(bigrams)),
                    "repeated_bigram_rate": (len(bigrams) - len(set(bigrams)))
                    / len(bigrams) if bigrams else None,
                    "eos_count": generated.count(2),
                    "output_sha256": hashlib.sha256(
                        json.dumps(generated, separators=(",", ":")).encode()).hexdigest(),
                })
    return {"prompts": len(rows),
            "natural_wall_seconds": time.perf_counter() - started,
            "teacher_forced_nll": statistics.fmean(
                [r["teacher_forced_nll"] for r in rows]),
            "teacher_forced_accuracy": statistics.fmean(
                [r["teacher_forced_accuracy"] for r in rows]),
            "generated_unique_mean": statistics.fmean(
                [r["generated_unique"] for r in rows]),
            "repeated_bigram_rate": statistics.fmean(
                [r["repeated_bigram_rate"] for r in rows]),
            "eos_total": sum(r["eos_count"] for r in rows),
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoints", default="1000000,3000000,final")
    parser.add_argument("--initial", action="store_true")
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--natural-initial", action="store_true")
    parser.add_argument("--skip-full-final", action="store_true")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("evaluation output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.strict_load(args.config)
    panel = common.strict_load(args.panel)
    prompts = common.strict_load(args.prompts)
    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()

    def stage(phase, tag, **extra):
        if args.stage is not None:
            payload = {"updated_monotonic": time.monotonic(),
                       "phase": phase, "tag": tag}
            payload.update(extra)
            mtp.write_atomic(args.stage, payload)

    t50.configure_cuda()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(args.device)
    results = {}
    checkpoints = [x for x in args.checkpoints.split(",") if x]
    if args.initial:
        stage("initial", "initial")
        seed_all(config["training"]["seed"])
        model, family, _ = t50.build_model(config, args.device)
        model.eval()
        results["initial"] = {
            "family": family,
            "model_digest": parameter_digest(model),
            "panel": panel_metrics(model, dataset, panel, config, args.device),
            "routing": routing_depth(model, dataset, config, args.device),
        }
        if args.natural_initial:
            results["initial"]["natural"] = natural_continuation(
                model, dataset, prompts, args.device)
        del model
        torch.cuda.empty_cache()
    for tag in checkpoints:
        stage("checkpoint", tag)
        path = args.arm_dir / (f"checkpoint-{tag}.pt" if tag.isdigit()
                               else "checkpoint-final.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        identity = state.get("identity", {})
        if identity.get("config_sha256") != common.canonical_sha(config):
            raise RuntimeError(f"checkpoint config identity mismatch: {tag}")
        model, family, _ = t50.build_model(config, args.device)
        model.load_state_dict(state["model"])
        model.eval()
        result = {
            "family": family,
            "step": state.get("step"),
            "content_tokens": state.get("content_tokens"),
            "model_digest": parameter_digest(model),
            "panel": panel_metrics(model, dataset, panel, config, args.device),
            "routing": routing_depth(model, dataset, config, args.device),
        }
        if not (args.skip_full_final and tag == "final"):
            result["full_validation"] = t56.evaluate_real(
                model, dataset, config, device=args.device)
        if args.natural and tag == "final":
            stage("natural", tag)
            result["natural"] = natural_continuation(model, dataset, prompts,
                                                     args.device)
        results[tag] = result
        del model
        torch.cuda.empty_cache()
    stage("done", "done")
    if heartbeat is not None:
        heartbeat.stop()
    common.write_json(out / "diagnostics.json", {
        "schema": "splot-t0073-diagnostics-v1",
        "config_sha256": common.canonical_sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "panel_raw_sha256": common.raw_sha(args.panel),
        "results": results,
        "test_blocks_read": False,
    })
    print(json.dumps({tag: {"step": value.get("step"),
                            "full_bpb": value["full_validation"]["total"]["content_bpb"]
                            if "full_validation" in value else None,
                            "panel_bpb": value["panel"]["ntp"]["content_bpb"],
                            "r1r2_exact": value["routing"]["r1_r2"]["exact_set_rate"]}
                      for tag, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
