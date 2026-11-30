"""T0058 checkpoint diagnostics, corrected routing and matched-load ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
from experiment import seed_all
from pretraining_stream import IGNORE
import corpus_bridge_v4 as bridge
import splot.moe as moe


class DiagnosticError(RuntimeError):
    pass


def sha(value):
    return hashlib.sha256(bridge.canonical(value)).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def segment_metadata(dataset, split="validation"):
    meta = {}
    for row in dataset.iter_segments(split):
        meta[row["segment_id"]] = {
            "doc_id": row["doc_id"], "source_id": row["source_id"],
            "group_id": row.get("source_group_id") or row["group_id"],
            "domain": row["domain"], "language": row["language"],
        }
    return meta


def _block_positions(block, meta):
    """Map every token position to its segment metadata and document run."""
    result = []
    for ref in block["documents"]:
        info = meta.get(ref["segment_id"])
        if info is None:
            raise DiagnosticError("panel segment metadata missing")
        result.extend([(info, ref["ordinal"])] * (ref["count"] + 2))
    result.extend([(None, None)] * (512 - len(result)))
    return result


def evaluate_blocks(model, blocks, config, meta, device, batch_size=8):
    model.eval()
    totals = {"blocks": 0, "content_labels": 0, "content_nll": 0.0,
              "content_bytes": 0}
    entities = {}
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch = blocks[start:start + batch_size]
            inputs, labels = t52.collate(batch, device)
            logits = t50.forward_logits(model, inputs, config)
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                  labels[1].reshape(-1), reduction="none").reshape(
                                      labels[1].shape)
            for row, block in enumerate(batch):
                positions, content_positions, content_bytes = t50._block_targets(
                    block, labels[1][row].detach().cpu())
                value = float(nll[row][content_positions].sum())
                key = (block["domain"], block["language"], block["source_id"],
                       block["group_id"])
                item = entities.setdefault(key, {"content_labels": 0,
                                                "content_nll": 0.0,
                                                "content_bytes": 0,
                                                "blocks": 0})
                item["content_labels"] += len(content_positions)
                item["content_nll"] += value
                item["content_bytes"] += content_bytes
                item["blocks"] += 1
                totals["content_labels"] += len(content_positions)
                totals["content_nll"] += value
                totals["content_bytes"] += content_bytes
                totals["blocks"] += 1
    for item in entities.values():
        item["content_bpb"] = (item["content_nll"]
                               / (math.log(2) * item["content_bytes"])
                               if item["content_bytes"] else None)
    totals["content_bpb"] = (totals["content_nll"]
                             / (math.log(2) * totals["content_bytes"])
                             if totals["content_bytes"] else None)
    return {"total": totals,
            "cells": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v
                      for k, v in sorted(entities.items())}}


def instrument_routes(model, blocks, config, meta, device, batch_size=8):
    """Pool/pass aggregates over actual content targets and segment metadata."""
    model.eval()
    entities = {}
    global_assign = {}
    temporal = {}
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch = blocks[start:start + batch_size]
            inputs, labels = t52.collate(batch, device)
            _, routing = t50.forward_with_routing(model, inputs, config)
            for key, route in routing:
                stage, loop, pool = key
                flat = route.selected
                rows = torch.div(route.indices, 512, rounding_mode="floor")
                positions = route.indices % 512
                probs = route.probabilities
                weights = route.weights
                experts_n = probs.shape[-1]
                ids = torch.full((len(batch), 512, flat.shape[-1]), -1,
                                 dtype=torch.long, device=device)
                ids.reshape(-1, flat.shape[-1])[route.indices] = flat
                for row, block in enumerate(batch):
                    row_positions = positions[rows == row]
                    row_selected = flat[rows == row]
                    row_probs = probs[rows == row]
                    row_weights = weights[rows == row]
                    if not row_positions.numel():
                        continue
                    label_row = labels[1][row]
                    control = block["control_mask"]
                    # actual content targets: target is a content token
                    keep = []
                    for pos in row_positions.tolist():
                        if label_row[pos].item() == IGNORE:
                            continue
                        if pos + 1 < 512 and control[pos + 1]:
                            continue
                        keep.append(pos)
                    if not keep:
                        continue
                    index = torch.tensor([i for i, pos in enumerate(row_positions.tolist())
                                          if pos in set(keep)], device=device)
                    if not index.numel():
                        continue
                    selected = row_selected.index_select(0, index)
                    probs_keep = row_probs.index_select(0, index)
                    weights_keep = row_weights.index_select(0, index)
                    mapping = _block_positions(block, meta)
                    global_assign.setdefault((pool, f"{stage}{loop}"),
                                             [0] * experts_n)
                    kept_counts = torch.bincount(selected.reshape(-1),
                                                 minlength=experts_n).cpu().tolist()
                    global_assign[(pool, f"{stage}{loop}")] = [
                        a + b for a, b in zip(
                            global_assign[(pool, f"{stage}{loop}")],
                            kept_counts)]
                    for local_idx, pos in enumerate(keep):
                        info = mapping[pos][0] if pos < len(mapping) else None
                        if info is None:
                            continue
                        ekey = (pool, f"{stage}{loop}", info["domain"],
                                info["language"], info["source_id"],
                                info["group_id"])
                        item = entities.setdefault(ekey, {
                            "tokens": 0, "assignments": [0] * experts_n,
                            "weight_sum": [0.0] * experts_n,
                            "entropy": 0.0, "margin": 0.0,
                            "pair_counts": Counter(), "temporal_n": 0,
                            "temporal_sum": 0.0})
                        chosen = selected[local_idx]
                        p = probs_keep[local_idx].double()
                        w = weights_keep[local_idx]
                        item["tokens"] += 1
                        item["assignments"] = [a + int(b) for a, b in zip(
                            item["assignments"],
                            torch.bincount(chosen, minlength=experts_n).cpu().tolist())]
                        item["weight_sum"] = [a + float(b) for a, b in zip(
                            item["weight_sum"],
                            torch.zeros(experts_n, dtype=torch.float64)
                            .scatter_add_(0, chosen.cpu(), w.cpu().double()).tolist())]
                        item["entropy"] += float(-(p * p.clamp_min(1e-300).log()).sum())
                        top = p.topk(min(2, p.numel())).values
                        if top.numel() == 2:
                            item["margin"] += float(top[0] - top[1])
                            pair = tuple(sorted(chosen.cpu().tolist()))
                            item["pair_counts"][pair] += 1
                    # temporal overlap inside this pool/pass only
                    if len(keep) > 1:
                        for left, right in zip(keep, keep[1:]):
                            if right != left + 1:
                                continue
                            li, ri = mapping[left][0], mapping[right][0]
                            if li is None or ri is None or li["doc_id"] != ri["doc_id"]:
                                continue
                            lset = set(ids[row, left][ids[row, left] >= 0].tolist())
                            rset = set(ids[row, right][ids[row, right] >= 0].tolist())
                            if not lset or not rset:
                                continue
                            info = li
                            ekey = (pool, f"{stage}{loop}", info["domain"],
                                    info["language"], info["source_id"],
                                    info["group_id"])
                            item = entities.setdefault(ekey, {
                                "tokens": 0, "assignments": [0] * experts_n,
                                "weight_sum": [0.0] * experts_n,
                                "entropy": 0.0, "margin": 0.0,
                                "pair_counts": Counter(), "temporal_n": 0,
                                "temporal_sum": 0.0})
                            item["temporal_n"] += 1
                            item["temporal_sum"] += len(lset & rset) / max(len(lset), 1)

    rows_out = []
    for key, item in sorted(entities.items()):
        pool, passed, domain, language, source, group = key
        tokens = item["tokens"]
        total_weight = sum(item["weight_sum"])
        share = [v / total_weight for v in item["weight_sum"]] if total_weight else []
        rows_out.append({
            "physical_pool": pool, "pass": passed, "domain": domain,
            "language": language, "source": source, "group": group,
            "content_tokens": tokens,
            "assignments": item["assignments"],
            "assignment_count": sum(item["assignments"]),
            "expected_assignments": 2 * tokens,
            "router_weight_share": share,
            "entropy": item["entropy"] / tokens if tokens else None,
            "margin": item["margin"] / tokens if tokens else None,
            "effective_load": (1.0 / sum(v * v for v in share)
                               if share else None),
            "dead_cell_experts": sum(1 for v in item["assignments"] if v == 0),
            "coactivation_pairs": {"|".join(map(str, k)): v
                                   for k, v in sorted(item["pair_counts"].items())},
            "temporal_overlap": (item["temporal_sum"] / item["temporal_n"]
                                 if item["temporal_n"] else None),
        })
    return {"rows": rows_out,
            "global_assignments": {f"{k[0]}|{k[1]}": v
                                   for k, v in sorted(global_assign.items())},
            "global_dead": {f"{k[0]}|{k[1]}": sum(1 for v in values if v == 0)
                            for k, values in sorted(global_assign.items())},
            "no_per_token_routes_public": True}


class ExpertPermutation:
    """Preserve routes/load/position but replace selected expert IDs."""
    def __init__(self, model, draw):
        self.model = model
        self.draw = draw
        self.original = moe.SparseFFN.forward
        self.generators = {}
        for name, module in model.named_modules():
            if isinstance(module, moe.SparseFFN):
                gen = torch.Generator().manual_seed(10_000 + draw * 100 + len(self.generators))
                self.generators[name] = torch.randperm(
                    len(module.experts), generator=gen).to(
                        next(module.parameters()).device)

    def __enter__(self):
        owner = self

        def forward(module, x, valid):
            if x.ndim != 3 or valid.shape != x.shape[:2] or valid.dtype != torch.bool:
                raise ValueError("expected [B,T,d] and bool valid [B,T]")
            flat = x.reshape(-1, x.shape[-1])
            ix = valid.reshape(-1).nonzero().flatten()
            h = flat.index_select(0, ix)
            with torch.autocast(device_type=x.device.type, enabled=False):
                logits = F.linear(moe._accum(h), moe._accum(module.router.weight))
                p = logits.softmax(-1)
                chosen = p.argsort(dim=-1, descending=True, stable=True)[:, :module.topk]
                w = p.gather(1, chosen)
                w = w / w.sum(-1, keepdim=True)
            if not ix.numel():
                return torch.zeros_like(x), moe.Route(ix, p, chosen, w)
            perm = owner.generators.get(_module_name(owner.model, module), None)
            if perm is None:
                perm = torch.arange(len(module.experts), device=h.device)
            mapped = perm[chosen]
            y = moe._accum(module.shared(h))
            for e, expert in enumerate(module.experts):
                rows, slots = (mapped == e).nonzero(as_tuple=True)
                if rows.numel():
                    y = y.index_add(
                        0, rows,
                        moe._accum(expert(h.index_select(0, rows)))
                        * w[rows, slots, None])
            return torch.zeros_like(flat).index_copy(
                0, ix, y.to(flat.dtype)).reshape_as(x), moe.Route(ix, p, mapped, w)

        moe.SparseFFN.forward = forward
        return self

    def __exit__(self, *args):
        moe.SparseFFN.forward = self.original


def _module_name(model, target):
    for name, module in model.named_modules():
        if module is target:
            return name
    return ""


def load_splot(config, path, device):
    model, family, _, _, _ = t52.build(config, device)
    if path is not None:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    return model


def group_bootstrap(base, perm, *, draws=1000, seed=117):
    """Descriptive group bootstrap of total content-BPB delta."""
    keys = sorted(set(base["cells"]) & set(perm["cells"]))
    if not keys:
        return {"draws": 0, "mean": None, "ci95": None}
    deltas = []
    weights = []
    for key in keys:
        a, b = base["cells"][key], perm["cells"][key]
        if not a["content_bytes"] or not b["content_bytes"]:
            continue
        deltas.append(b["content_bpb"] - a["content_bpb"])
        weights.append(min(a["content_bytes"], b["content_bytes"]))
    if not deltas:
        return {"draws": 0, "mean": None, "ci95": None}
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [rng.randrange(len(deltas)) for _ in deltas]
        total_w = sum(weights[i] for i in sample)
        means.append(sum(deltas[i] * weights[i] for i in sample) / total_w)
    means.sort()
    return {"draws": draws, "mean": sum(means) / len(means),
            "ci95": [means[int(0.025 * (len(means) - 1))],
                     means[int(0.975 * (len(means) - 1))]]}


def run_diagnostics(dataset, config, panel, *, out, checkpoint_root, device="cuda"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = [dataset.read_block(block_id) for block_id in panel["block_ids"]]
    meta = segment_metadata(dataset)
    t56.set_reference_mode(False)
    t50.configure_cuda() if torch.device(device).type == "cuda" else None
    checkpoint_root = Path(checkpoint_root)
    checkpoints = {
        "initial": None,
        "1000000": checkpoint_root / "checkpoint-1000000.pt",
        "5000000": checkpoint_root / "checkpoint-5000000.pt",
        "10000000": checkpoint_root / "checkpoint-10000000.pt",
        "final": checkpoint_root / "checkpoint-final.pt",
    }
    results = {}
    for label, path in checkpoints.items():
        if label == "initial":
            seed_all(42)
            model = load_splot(config, None, device)
        else:
            model = load_splot(config, path, device)
        base = evaluate_blocks(model, blocks, config, meta, device)
        routing = instrument_routes(model, blocks, config, meta, device)
        for row in routing["rows"]:
            if row["assignment_count"] != row["expected_assignments"]:
                raise DiagnosticError("assignment count invariant failed")
        ablate = {}
        for draw in range(3):
            with ExpertPermutation(model, draw):
                value = evaluate_blocks(model, blocks, config, meta, device)
            ablate[str(draw)] = {
                "total": value["total"],
                "delta_bpb": value["total"]["content_bpb"]
                - base["total"]["content_bpb"],
                "bootstrap": group_bootstrap(base, value),
                "cells": value["cells"],
            }
        results[label] = {
            "checkpoint": None if path is None else str(path),
            "checkpoint_sha256": None if path is None
            else hashlib.sha256(path.read_bytes()).hexdigest(),
            "baseline": base,
            "routing": routing,
            "ablations": ablate,
        }
        write_json(out / f"checkpoint-{label}.json", results[label])
        print(json.dumps({"checkpoint": label,
                          "content_bpb": base["total"]["content_bpb"],
                          "routing_rows": len(routing["rows"]),
                          "ablation_deltas": [v["delta_bpb"] for v in ablate.values()]},
                         indent=2), flush=True)
    summary = {"schema": "splot-t0058-checkpoint-probes-v1",
               "panel_blocks": len(blocks), "panel_domains": panel["domains"],
               "panel_groups": panel["groups"],
               "checkpoints": {label: {
                   "content_bpb": value["baseline"]["total"]["content_bpb"],
                   "routing_rows": len(value["routing"]["rows"]),
                   "ablation_mean_delta_bpb": sum(
                       v["delta_bpb"] for v in value["ablations"].values()) / 3,
                   "ablation_ci95": [v["bootstrap"]["ci95"]
                                    for v in value["ablations"].values()],
               } for label, value in results.items()},
               "routing_invariant": "assignment_count == 2 * content_tokens",
               "no_parameter_updates": True,
               "test_blocks_read": False}
    write_json(out / "probe-summary.json", summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = load_json(args.config)
    panel = load_json(args.panel)
    run_diagnostics(dataset, config, panel, out=args.out,
                    checkpoint_root=args.checkpoint_root, device=args.device)


if __name__ == "__main__":
    main()
