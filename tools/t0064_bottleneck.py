"""T0064 post-capture module bottleneck profile (one bounded mixed update)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0064_common as common
import corpus_bridge_v4 as bridge
from splot.dense import GQA
from splot.gdn import GatedDeltaNet
from splot.moe import SparseFFN


def hook_modules(model):
    modules = {"gdn": [], "gqa": [], "moe": []}
    for name, module in model.named_modules():
        if isinstance(module, GatedDeltaNet):
            modules["gdn"].append((name, module))
        elif isinstance(module, GQA):
            modules["gqa"].append((name, module))
        elif isinstance(module, SparseFFN):
            modules["moe"].append((name, module))
    forward = {key: [] for kind in modules for key in
               [(kind, name) for name, _ in modules[kind]]}
    backward = {key: [] for key in forward}
    stacks = {key: [] for key in forward}
    for kind, items in modules.items():
        for name, module in items:
            key = (kind, name)

            def pre(mod, args, _key=key):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                forward[_key].append([event, None])

            def post(mod, args, output, _key=key):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                forward[_key][-1][1] = event

            def bpre(mod, grad_output, _key=key):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                stacks[_key].append(event)

            def bpost(mod, grad_input, grad_output, _key=key):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                backward[_key].append((stacks[_key].pop(), event))

            module.register_forward_pre_hook(pre)
            module.register_forward_hook(post)
            module.register_full_backward_pre_hook(bpre)
            module.register_full_backward_hook(bpost)
    return modules, forward, backward


def elapsed(pairs):
    return sum(start.elapsed_time(end) for start, end in pairs) / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--budget-gib", type=float, default=16.0)
    parser.add_argument("--capture-limit-gib", type=float, default=4.0)
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.load(args.config)
    plan = common.load(args.plan)
    blocks = [dataset.read_block(i) for i in plan["block_ids"][0]]
    inputs, labels = t52.collate(blocks, args.device)
    t50.configure_cuda()
    model, family, optimizer, objective, _ = common.build(
        config, args.device, args.checkpoint)
    if family != "splot":
        raise RuntimeError("SPLOT-only bottleneck profile")
    model.train()
    pool = model.enable_delta_graph(
        length=512, pool_size=args.pool_size,
        budget_bytes=int(args.budget_gib * 1024 ** 3),
        capture_limit_bytes=int(args.capture_limit_gib * 1024 ** 3))
    torch.cuda.synchronize(args.device)
    modules, forward, backward = hook_modules(model)
    data_started = time.perf_counter()
    blocks = [dataset.read_block(i) for i in plan["block_ids"][0]]
    inputs, labels = t52.collate(blocks, args.device)
    data_seconds = time.perf_counter() - data_started
    model.begin_delta_graph_step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(args.device)
    forward_started = time.perf_counter()
    output = objective(model, inputs, labels)
    torch.cuda.synchronize(args.device)
    forward_seconds = time.perf_counter() - forward_started
    backward_started = time.perf_counter()
    output.total.backward()
    torch.cuda.synchronize(args.device)
    backward_seconds = time.perf_counter() - backward_started
    optimizer_started = time.perf_counter()
    optimizer.step()
    torch.cuda.synchronize(args.device)
    optimizer_seconds = time.perf_counter() - optimizer_started
    check_started = time.perf_counter()
    common.assert_post_update_finite(model, optimizer, "bottleneck")
    check_seconds = time.perf_counter() - check_started
    model.end_delta_graph_step()
    inclusive = {}
    for kind, items in modules.items():
        for name, _ in items:
            key = (kind, name)
            inclusive[f"{kind}|{name}"] = {
                "forward_seconds": elapsed(forward[key]),
                "backward_seconds": elapsed(backward[key]),
                "forward_calls": len(forward[key]),
                "backward_calls": len(backward[key]),
            }
    totals = {"gdn": {"forward_seconds": 0.0, "backward_seconds": 0.0},
              "gqa": {"forward_seconds": 0.0, "backward_seconds": 0.0},
              "moe": {"forward_seconds": 0.0, "backward_seconds": 0.0}}
    for name, value in inclusive.items():
        kind = name.split("|", 1)[0]
        totals[kind]["forward_seconds"] += value["forward_seconds"]
        totals[kind]["backward_seconds"] += value["backward_seconds"]
    step_seconds = forward_seconds + backward_seconds + optimizer_seconds \
        + check_seconds + data_seconds
    for kind in totals:
        totals[kind]["forward_share"] = totals[kind]["forward_seconds"] / step_seconds
        totals[kind]["backward_share"] = totals[kind]["backward_seconds"] / step_seconds
        totals[kind]["inclusive_share"] = (
            totals[kind]["forward_seconds"] + totals[kind]["backward_seconds"]) \
            / step_seconds
    result = {
        "schema": "splot-t0064-bottleneck-v1",
        "batch": 0,
        "sequence_length": 512,
        "valid_tokens": int(inputs[3].sum()),
        "steps": 1,
        "components": {
            "data_seconds": data_seconds,
            "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "optimizer_seconds": optimizer_seconds,
            "check_seconds": check_seconds,
            "step_seconds": step_seconds,
        },
        "modules": totals,
        "inclusive": inclusive,
        "graph": pool.stats(),
        "test_blocks_read": False,
    }
    result["next_bottleneck"] = max(
        totals, key=lambda kind: totals[kind]["inclusive_share"])
    common.write(args.out, result)
    print(json.dumps({key: result[key] for key in
                      ("components", "modules", "next_bottleneck", "graph")},
                     indent=2)[:6000])


if __name__ == "__main__":
    main()
