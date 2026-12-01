"""T0060 fresh-cohort checkpoint probes and corrected load-preserving controls."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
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
import t0058_diagnostics as t58
import corpus_bridge_v4 as bridge
import splot.moe as moe
from experiment import seed_all


class DiagnosticError(RuntimeError):
    pass


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positions_for_block(block, meta):
    """Segment metadata for every token position, using the block component group."""
    result = []
    for ref in block["documents"]:
        info = meta.get(ref["segment_id"])
        if info is None:
            raise DiagnosticError("panel segment metadata missing")
        info = dict(info)
        info["group_id"] = block["group_id"]
        info["component_id"] = ref.get("component_id") or info.get("component_id")
        result.extend([(info, ref["ordinal"])] * (ref["count"] + 2))
    if len(result) > 512:
        raise DiagnosticError("block metadata exceeds sequence length")
    result.extend([(None, None)] * (512 - len(result)))
    return result


def evaluate_blocks(model, blocks, config, meta, device, batch_size=8,
                    on_batch=None):
    model.eval()
    totals = {"blocks": 0, "content_labels": 0, "content_nll": 0.0,
              "content_bytes": 0}
    entities = {}
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch = blocks[start:start + batch_size]
            if on_batch is not None:
                on_batch(batch)
            inputs, labels = t52.collate(batch, device)
            logits = t50.forward_logits(model, inputs, config)
            nll = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                labels[1].reshape(-1), reduction="none").reshape(labels[1].shape)
            for row, block in enumerate(batch):
                _, content_positions, content_bytes = t50._block_targets(
                    block, labels[1][row].detach().cpu())
                value = float(nll[row][content_positions].sum())
                key = (block["domain"], block["language"], block["source_id"],
                       block["group_id"])
                item = entities.setdefault(key, {
                    "content_labels": 0, "content_nll": 0.0,
                    "content_bytes": 0, "blocks": 0})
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


class LoadPreserving:
    """Reassign complete top-k route sets inside group strata.

    Each physical pool/pass module receives the same number of assignments and
    the same multiset of top-k sets; the normalized weights move with the route
    set. The shared expert is untouched. Draw -1 is the exact identity control.
    """

    def __init__(self, model, draw, modules=None, stratum="group"):
        if stratum not in ("group", "group_position", "group_segment_position"):
            raise ValueError("unknown stratum")
        self.model = model
        self.draw = draw
        self.stratum = stratum
        self.original = moe.SparseFFN.forward
        pairs = sorted(
            [(name, module) for name, module in model.named_modules()
             if isinstance(module, moe.SparseFFN)],
            key=lambda item: item[0])
        self.module_names = {name: index for index, (name, _) in enumerate(pairs)}
        self.name_by_id = {id(module): name for name, module in pairs}
        self.selected_modules = (None if modules is None
                                 else frozenset(modules))
        if self.selected_modules is not None:
            missing = self.selected_modules - set(self.module_names)
            if missing:
                raise DiagnosticError(f"unknown intervention modules: {missing}")
        self.meta = None
        self.batch_meta = None
        self.stats = {
            "tokens": 0, "assignments": 0, "calls": 0,
            "counts_equal": True, "topk_multiset_equal": True,
            "weights_moved_exactly": True, "weights_normalized": True,
            "strata": 0, "permuted_strata": 0, "singleton_strata": 0,
            "tokens_permuted": 0, "tokens_singleton": 0,
            "unknown_tokens": 0, "modules": {},
        }

    def set_batch(self, blocks):
        if self.meta is None:
            raise DiagnosticError("segment metadata not attached to hook")
        self.batch_meta = [positions_for_block(block, self.meta)
                           for block in blocks]

    def _key(self, flat_index, position):
        if self.batch_meta is None:
            return ("__unknown__", None)
        row = flat_index // 512
        pos = flat_index % 512
        mapping = self.batch_meta[row] if row < len(self.batch_meta) else None
        info = mapping[pos][0] if mapping is not None and pos < len(mapping) else None
        if info is None:
            return ("__unknown__", row, pos)
        if self.stratum == "group":
            return (info["group_id"],)
        if self.stratum == "group_position":
            return (info["group_id"], pos)
        return (info["group_id"], info["doc_id"], pos)

    def _permutation(self, module, ix):
        n = ix.numel()
        if self.draw < 0:
            return torch.arange(n, device=ix.device)
        index = self.module_names[self.name_by_id[id(module)]]
        generator = torch.Generator()
        generator.manual_seed(60_000 + 1000 * self.draw + index)
        perm = torch.arange(n)
        strata = defaultdict(list)
        for local in range(n):
            strata[self._key(int(ix[local]), local)].append(local)
        permuted = 0
        singleton = 0
        for key, members in strata.items():
            self.stats["strata"] += 1
            if len(members) < 2:
                self.stats["singleton_strata"] += 1
                singleton += len(members)
                continue
            order = torch.tensor(members)[torch.randperm(len(members),
                                                         generator=generator)]
            perm[torch.tensor(members)] = order
            self.stats["permuted_strata"] += 1
            permuted += len(members)
        self.stats["tokens_permuted"] += permuted
        self.stats["tokens_singleton"] += singleton
        return perm.to(ix.device)

    def __enter__(self):
        owner = self

        def forward(module, x, valid):
            name = owner.name_by_id.get(id(module))
            if owner.selected_modules is not None and name not in owner.selected_modules:
                return owner.original(module, x, valid)
            if x.ndim != 3 or valid.shape != x.shape[:2] or valid.dtype != torch.bool:
                raise ValueError("expected [B,T,d] and bool valid [B,T]")
            flat = x.reshape(-1, x.shape[-1])
            ix = valid.reshape(-1).nonzero().flatten()
            h = flat.index_select(0, ix)
            with torch.autocast(device_type=x.device.type, enabled=False):
                logits = F.linear(moe._accum(h), moe._accum(module.router.weight))
                p = logits.softmax(-1)
                chosen = p.argsort(dim=-1, descending=True,
                                   stable=True)[:, :module.topk]
                w = p.gather(1, chosen)
                w = w / w.sum(-1, keepdim=True)
            if not ix.numel():
                return torch.zeros_like(x), moe.Route(ix, p, chosen, w)
            perm = owner._permutation(module, ix)
            mapped = chosen.index_select(0, perm)
            moved_w = w.index_select(0, perm)
            before_counts = torch.bincount(chosen.flatten(),
                                           minlength=len(module.experts))
            after_counts = torch.bincount(mapped.flatten(),
                                          minlength=len(module.experts))
            counts_equal = torch.equal(before_counts, after_counts)
            topk_equal = (Counter(tuple(sorted(row)) for row in chosen.cpu().tolist())
                          == Counter(tuple(sorted(row)) for row in mapped.cpu().tolist()))
            owner.stats["tokens"] += int(ix.numel())
            owner.stats["assignments"] += int(ix.numel()) * module.topk
            owner.stats["calls"] += 1
            owner.stats["counts_equal"] &= bool(counts_equal)
            owner.stats["topk_multiset_equal"] &= bool(topk_equal)
            owner.stats["weights_moved_exactly"] &= bool(
                torch.equal(moved_w, w.index_select(0, perm)))
            owner.stats["weights_normalized"] &= bool(
                torch.allclose(moved_w.sum(-1),
                               torch.ones_like(moved_w.sum(-1))))
            module_stats = owner.stats["modules"].setdefault(name, {
                "tokens": 0, "assignments": 0, "calls": 0,
                "counts_equal": True, "topk_multiset_equal": True})
            module_stats["tokens"] += int(ix.numel())
            module_stats["assignments"] += int(ix.numel()) * module.topk
            module_stats["calls"] += 1
            module_stats["counts_equal"] &= bool(counts_equal)
            module_stats["topk_multiset_equal"] &= bool(topk_equal)
            if not counts_equal:
                raise DiagnosticError("load-preserving permutation changed counts")
            if not topk_equal:
                raise DiagnosticError("load-preserving permutation changed top-k sets")
            y = moe._accum(module.shared(h))
            for e, expert in enumerate(module.experts):
                rows, slots = (mapped == e).nonzero(as_tuple=True)
                if rows.numel():
                    y = y.index_add(
                        0, rows,
                        moe._accum(expert(h.index_select(0, rows)))
                        * moved_w[rows, slots, None])
            return torch.zeros_like(flat).index_copy(
                0, ix, y.to(flat.dtype)).reshape_as(x), moe.Route(
                    ix, p, mapped, moved_w)

        moe.SparseFFN.forward = forward
        return self

    def __exit__(self, *args):
        moe.SparseFFN.forward = self.original


def domain_summary(value):
    result = {}
    for key, cell in value["cells"].items():
        domain = key.split("|", 1)[0]
        item = result.setdefault(domain, {"content_nll": 0.0,
                                          "content_bytes": 0,
                                          "content_labels": 0,
                                          "blocks": 0})
        item["content_nll"] += cell["content_nll"]
        item["content_bytes"] += cell["content_bytes"]
        item["content_labels"] += cell["content_labels"]
        item["blocks"] += cell["blocks"]
    for item in result.values():
        item["content_bpb"] = (item["content_nll"]
                               / (math.log(2) * item["content_bytes"])
                               if item["content_bytes"] else None)
    return result


def domain_deltas(base, value):
    a = domain_summary(base)
    b = domain_summary(value)
    result = {}
    for domain in sorted(set(a) & set(b)):
        if not a[domain]["content_bytes"] or not b[domain]["content_bytes"]:
            continue
        result[domain] = {
            "baseline_bpb": a[domain]["content_bpb"],
            "control_bpb": b[domain]["content_bpb"],
            "delta_bpb": b[domain]["content_bpb"] - a[domain]["content_bpb"],
            "content_bytes": a[domain]["content_bytes"],
        }
    return result


def _headline(evaluation):
    total = evaluation["total"]
    return {"content_bpb": total["content_bpb"],
            "content_nll": total["content_nll"],
            "content_bytes": total["content_bytes"],
            "content_labels": total["content_labels"],
            "blocks": total["blocks"]}


def run_controls(model, blocks, config, meta, device, *, base=None,
                 draws=3, modules=None, stratum="group",
                 include_identity=True):
    if base is None:
        base = evaluate_blocks(model, blocks, config, meta, device)
    identity = None
    identity_exact = None
    if include_identity:
        with LoadPreserving(model, -1, modules=modules, stratum=stratum) as hook:
            hook.meta = meta
            identity = evaluate_blocks(model, blocks, config, meta, device,
                                       on_batch=hook.set_batch)
        identity_exact = (
            identity["total"]["content_nll"] == base["total"]["content_nll"]
            and identity["total"]["content_bytes"] == base["total"]["content_bytes"]
            and identity["total"]["content_labels"] == base["total"]["content_labels"])
    controls = {}
    for draw in range(draws):
        with LoadPreserving(model, draw, modules=modules, stratum=stratum) as hook:
            hook.meta = meta
            value = evaluate_blocks(model, blocks, config, meta, device,
                                    on_batch=hook.set_batch)
        controls[str(draw)] = {
            "total": _headline(value),
            "delta_bpb": value["total"]["content_bpb"] - base["total"]["content_bpb"],
            "group_cluster_bootstrap": t58.group_bootstrap(base, value),
            "domains": domain_deltas(base, value),
            "invariants": dict(hook.stats),
        }
    return {
        "baseline": _headline(base),
        "identity": None if identity is None else _headline(identity),
        "identity_exact": identity_exact,
        "controls": controls,
        "stratum": stratum,
        "draws": draws,
        "modules": None if modules is None else sorted(modules),
        "no_parameter_updates": True,
    }


def route_signature(model, blocks, config, device, hook=None, batch_size=8):
    model.eval()
    totals = defaultdict(lambda: [0] * 8)
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch = blocks[start:start + batch_size]
            if hook is not None:
                hook.set_batch(batch)
            inputs, _ = t52.collate(batch, device)
            _, routing = t50.forward_with_routing(model, inputs, config)
            for key, route in routing:
                stage, loop, pool = key
                totals[f"{pool}|{stage}{loop}"] = [
                    a + b for a, b in zip(
                        totals[f"{pool}|{stage}{loop}"],
                        torch.bincount(route.selected.flatten(),
                                       minlength=route.probabilities.shape[-1])
                        .cpu().tolist())]
    return dict(sorted(totals.items()))


def signature_distance(base, other):
    result = {}
    for key in sorted(base):
        a = base[key]
        b = other.get(key)
        if b is None:
            result[key] = None
            continue
        total = max(sum(a), sum(b), 1)
        result[key] = sum(abs(x - y) for x, y in zip(a, b)) / (2 * total)
    return result


def run_single_module(model, blocks, config, meta, device, base,
                      module_names, draws=3):
    result = {}
    for name in module_names:
        value = run_controls(model, blocks, config, meta, device, base=base,
                             draws=draws, modules={name}, stratum="group")
        with LoadPreserving(model, 0, modules={name}, stratum="group") as hook:
            hook.meta = meta
            signature = route_signature(model, blocks, config, device, hook)
        value["downstream_signature_l1"] = signature_distance(
            route_signature(model, blocks, config, device), signature)
        result[name] = value
    return result


def alignment(models, blocks, configs, meta, device):
    signatures = {}
    for seed, model in models.items():
        routing = t58.instrument_routes(model, blocks, configs[seed], meta, device)
        table = {}
        for row in routing["rows"]:
            key = f"{row['physical_pool']}|{row['pass']}"
            item = table.setdefault(key, {"tokens": 0,
                                          "assignments": [0] * 8,
                                          "weight_sum": [0.0] * 8})
            item["tokens"] += row["content_tokens"]
            item["assignments"] = [a + b for a, b in zip(
                item["assignments"], row["assignments"])]
            item["weight_sum"] = [a + b for a, b in zip(
                item["weight_sum"], row["router_weight_share"])]
        for key, item in table.items():
            total = sum(item["assignments"]) or 1
            item["assignment_share"] = [v / total for v in item["assignments"]]
            total = sum(item["weight_sum"]) or 1
            item["weight_share"] = [v / total for v in item["weight_sum"]]
        signatures[seed] = table
    out = {}
    for seed in sorted(signatures):
        if seed == 42:
            continue
        per_pool = {}
        for key in sorted(signatures[42]):
            if key not in signatures[seed]:
                continue
            item = {}
            for metric in ("assignment_share", "weight_share"):
                a = signatures[42][key][metric]
                b = signatures[seed][key][metric]
                na = math.sqrt(sum(v * v for v in a))
                nb = math.sqrt(sum(v * v for v in b))
                best = (-2.0, None)
                second = (-2.0, None)
                identity = None
                for perm in itertools.permutations(range(8)):
                    dot = sum(a[i] * b[perm[i]] for i in range(8)) / (na * nb or 1)
                    if perm == tuple(range(8)):
                        identity = dot
                    if dot > best[0]:
                        second = best
                        best = (dot, perm)
                    elif dot > second[0]:
                        second = (dot, perm)
                item[metric] = {
                    "best_correlation": best[0],
                    "best_permutation": list(best[1]),
                    "second_correlation": second[0],
                    "correlation_gap": best[0] - second[0],
                    "identity_correlation": identity,
                    "tokens": signatures[42][key]["tokens"],
                }
            per_pool[key] = item
        out[str(seed)] = per_pool
    return {"schema": "splot-t0060-alignment-v1",
            "reference_seed": 42, "per_pool": out,
            "permutation_uncertainty": "best vs second-best over 8! arrangements; small gaps mean ambiguous expert identity",
            "no_per_token_routes_public": True}


CHECKPOINTS = {
    "initial": None,
    "1000000": "checkpoint-1000000.pt",
    "5000000": "checkpoint-5000000.pt",
    "9000000": "checkpoint-9000000.pt",
    "final": "checkpoint-final.pt",
}


def verify_checkpoint(run, run_root, label):
    if label == "initial":
        return None
    path = Path(run_root) / CHECKPOINTS[label]
    expected = (run["checkpoint_stats"]["milestones"][str(label)]["sha256"]
                if label != "final" else run["final_checkpoint_sha256"])
    actual = file_sha(path)
    if actual != expected:
        raise DiagnosticError(f"checkpoint {label} hash mismatch")
    return {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def run_seed(run_root, panel, out, device, *, control_all=True,
             position_sensitivity=True):
    run_root = Path(run_root)
    run = load_json(run_root / "run.json")
    config = run["config"]
    seed = int(config["training"]["seed"])
    import corpus_bridge_v4 as bridge_module
    dataset = bridge_module.V4Dataset.open(
        Path(panel["dataset_root"]), panel["manifest_sha256"])
    blocks = [dataset.read_block(block_id) for block_id in panel["block_ids"]]
    meta = t58.segment_metadata(dataset)
    t56.set_reference_mode(False)
    t50.configure_cuda()
    opt_ins = (os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") != "0"
               or os.environ.get("SPLOT_MOE_GROUPED_DISPATCH", "0") != "0")
    if opt_ins:
        raise DiagnosticError("T0060 requires all MoE dispatch opt-ins off")
    results = {}
    for label, filename in CHECKPOINTS.items():
        if label == "initial":
            seed_all(seed)
            model = t58.load_splot(config, None, device)
            checkpoint = None
        else:
            checkpoint = verify_checkpoint(run, run_root, label)
            model = t58.load_splot(config, checkpoint["path"], device)
        base = evaluate_blocks(model, blocks, config, meta, device)
        routing = t58.instrument_routes(model, blocks, config, meta, device)
        for row in routing["rows"]:
            if row["assignment_count"] != row["expected_assignments"]:
                raise DiagnosticError("routing assignment invariant failed")
        controls = None
        if control_all or label in ("initial", "final"):
            controls = run_controls(model, blocks, config, meta, device,
                                    base=base, draws=3, stratum="group")
        result = {
            "seed": seed, "checkpoint": label,
            "checkpoint_file": checkpoint,
            "config_sha256": run["config_sha256"],
            "baseline": _headline(base),
            "baseline_domains": domain_summary(base),
            "routing": {
                "rows": len(routing["rows"]),
                "global_assignments": routing["global_assignments"],
                "global_dead": routing["global_dead"],
                "invariant": "assignment_count == 2 * content_tokens",
            },
            "controls": controls,
        }
        if label == "final":
            result["routing"]["rows_detail"] = routing["rows"]
            if position_sensitivity:
                result["position_stratified_sensitivity"] = run_controls(
                    model, blocks, config, meta, device, base=base, draws=1,
                    stratum="group_position", include_identity=False)
        results[label] = result
        write_json(out / f"seed{seed}-{label}.json", result)
        print(json.dumps({
            "seed": seed, "checkpoint": label,
            "content_bpb": base["total"]["content_bpb"],
            "routing_rows": len(routing["rows"]),
            "identity_exact": None if controls is None else controls["identity_exact"],
            "control_deltas": None if controls is None else [
                v["delta_bpb"] for v in controls["controls"].values()],
        }, indent=2), flush=True)
    summary = {
        "schema": "splot-t0060-checkpoint-probes-v1",
        "seed": seed,
        "run_root": str(run_root),
        "manifest_sha256": panel["manifest_sha256"],
        "config_sha256": run["config_sha256"],
        "panel_blocks": len(blocks),
        "panel_domains": panel["domains"],
        "panel_groups": panel["groups"],
        "checkpoints": {
            label: {
                "content_bpb": value["baseline"]["content_bpb"],
                "routing_rows": value["routing"]["rows"],
                "identity_exact": None if value["controls"] is None
                else value["controls"]["identity_exact"],
                "control_mean_delta_bpb": None if value["controls"] is None
                else sum(v["delta_bpb"] for v in value["controls"]["controls"].values())
                / value["controls"]["draws"],
            } for label, value in results.items()
        },
        "no_parameter_updates": True,
        "test_blocks_read": False,
    }
    write_json(out / "probe-summary.json", summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probes")
    probe.add_argument("--run-root", required=True, type=Path)
    probe.add_argument("--panel", required=True, type=Path)
    probe.add_argument("--out", required=True, type=Path)
    probe.add_argument("--device", default="cuda")
    probe.add_argument("--final-only-controls", action="store_true")

    single = sub.add_parser("single-module")
    single.add_argument("--run-root", required=True, type=Path)
    single.add_argument("--panel", required=True, type=Path)
    single.add_argument("--out", required=True, type=Path)
    single.add_argument("--device", default="cuda")
    single.add_argument("--module", action="append", required=True)

    align = sub.add_parser("alignment")
    align.add_argument("--run-root", action="append", required=True,
                       help="SEED=PATH")
    align.add_argument("--panel", required=True, type=Path)
    align.add_argument("--out", required=True, type=Path)
    align.add_argument("--device", default="cuda")

    args = parser.parse_args()
    panel = load_json(args.panel)
    if args.command == "probes":
        run_seed(args.run_root, panel, args.out, args.device,
                 control_all=not args.final_only_controls)
    elif args.command == "single-module":
        run_root = args.run_root
        run = load_json(run_root / "run.json")
        config = run["config"]
        dataset = bridge.V4Dataset.open(Path(panel["dataset_root"]),
                                        panel["manifest_sha256"])
        blocks = [dataset.read_block(block_id) for block_id in panel["block_ids"]]
        meta = t58.segment_metadata(dataset)
        t56.set_reference_mode(False)
        t50.configure_cuda()
        model = t58.load_splot(config, run_root / "checkpoint-final.pt",
                               args.device)
        base = evaluate_blocks(model, blocks, config, meta, args.device)
        result = {
            "schema": "splot-t0060-single-module-v1",
            "seed": config["training"]["seed"],
            "baseline": _headline(base),
            "modules": run_single_module(model, blocks, config, meta,
                                         args.device, base, args.module),
            "downstream_note": "Only the named module is intervened; downstream routes change because activations change and are measured by L1 signature distance.",
            "no_parameter_updates": True,
        }
        write_json(Path(args.out) / "single-module.json", result)
        print(json.dumps({name: {
            "identity_exact": value["identity_exact"],
            "deltas": [v["delta_bpb"] for v in value["controls"].values()],
        } for name, value in result["modules"].items()}, indent=2))
    else:
        models = {}
        configs = {}
        for item in args.run_root:
            seed_text, path = item.split("=", 1)
            seed = int(seed_text)
            run = load_json(Path(path) / "run.json")
            configs[seed] = run["config"]
            models[seed] = t58.load_splot(configs[seed],
                                          Path(path) / "checkpoint-final.pt",
                                          args.device)
        dataset = bridge.V4Dataset.open(Path(panel["dataset_root"]),
                                        panel["manifest_sha256"])
        blocks = [dataset.read_block(block_id) for block_id in panel["block_ids"]]
        meta = t58.segment_metadata(dataset)
        t56.set_reference_mode(False)
        t50.configure_cuda()
        result = alignment(models, blocks, configs, meta, args.device)
        result["panel_blocks"] = len(blocks)
        write_json(Path(args.out) / "alignment.json", result)
        print(json.dumps(result, indent=2)[:4000])


if __name__ == "__main__":
    main()
