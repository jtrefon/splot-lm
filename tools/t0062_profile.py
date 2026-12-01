"""T0062 synchronized profile of the reference and graph-pool candidate."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0058_diagnostics as t58
import t0060_diagnostics as t60
import t0062_delta_graph as graph
import corpus_bridge_v4 as bridge
from experiment import assert_post_update_finite, seed_all
from splot.dense import GQA, segments
from splot.gdn import GatedDeltaNet
from splot.moe import SparseFFN


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def long_batch(dataset, block_ids, rows=2, blocks_per_row=4):
    blocks = []
    for row in range(rows):
        chunks = [dataset.read_block(i) for i in
                  block_ids[row * blocks_per_row:(row + 1) * blocks_per_row]]
        length = sum(len(chunk["input_ids"]) for chunk in chunks)
        item = {
            "block_id": 10_000 + row,
            "input_ids": sum((list(chunk["input_ids"]) for chunk in chunks), []),
            "document_ids": [row] * length,
            "position_ids": list(range(length)),
            "valid": [True] * length,
            "control_mask": [False] * length,
            "token_byte_lengths": sum((list(chunk["token_byte_lengths"])
                                        for chunk in chunks), []),
            "token_byte_offsets": sum((list(chunk["token_byte_offsets"])
                                        for chunk in chunks), []),
            "labels": {1: sum((list(chunk["labels"][1]) for chunk in chunks), []),
                       2: sum((list(chunk["labels"][2]) for chunk in chunks), [])},
        }
        blocks.append(item)
    return blocks


def hook_modules(model):
    modules = {"gdn": [], "gqa": [], "moe": []}
    for name, module in model.named_modules():
        if isinstance(module, GatedDeltaNet):
            modules["gdn"].append((name, module))
        elif isinstance(module, GQA):
            modules["gqa"].append((name, module))
        elif isinstance(module, SparseFFN):
            modules["moe"].append((name, module))
    forward = {key: [] for kind in modules for key in [(kind, name) for name, _ in modules[kind]]}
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
    parser.add_argument("--order-run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--mode", choices=("reference", "candidate"), required=True)
    parser.add_argument("--shape", choices=("512", "2048"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = load(args.config)
    run = load(args.order_run)
    first = run["history"][0]["block_ids"]
    if args.shape == "512":
        blocks = [dataset.read_block(i) for i in first]
        tokens_per_row = 512
        rows = 8
    else:
        blocks = long_batch(dataset, first, rows=2, blocks_per_row=4)
        tokens_per_row = 2048
        rows = 2
    inputs, labels = t52.collate(blocks, args.device)
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, _, optimizer, _, objective = t52.build(config, args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    model.train()
    model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer_state = copy.deepcopy(optimizer.state_dict())

    def restore():
        model.load_state_dict(model_state)
        optimizer.load_state_dict(copy.deepcopy(optimizer_state))

    def update():
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        output.total.backward()
        optimizer.step()
        assert_post_update_finite(model, optimizer, "profile")
        return float(output.total.detach())

    # Warm and capture outside the timed region.
    restore()
    update()
    torch.cuda.synchronize(args.device)
    pool = None
    if args.mode == "candidate":
        pool = graph.enable(length=tokens_per_row,
                            heads=config["dense"]["q_heads"],
                            dim=config["dense"]["head_dim"],
                            pool_size=48 if tokens_per_row == 512 else 16,
                            device=args.device)
    restore()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    times = []
    for _ in range(5):
        restore()
        if pool is not None:
            pool.begin_step()
        torch.cuda.synchronize(args.device)
        started = time.perf_counter()
        update()
        torch.cuda.synchronize(args.device)
        times.append(time.perf_counter() - started)
    peak_allocated = torch.cuda.max_memory_allocated(args.device)
    peak_reserved = torch.cuda.max_memory_reserved(args.device)
    # One instrumented update for inclusive module times.
    restore()
    if pool is not None:
        pool.begin_step()
    modules, forward, backward = hook_modules(model)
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
    assert_post_update_finite(model, optimizer, "profile")
    check_seconds = time.perf_counter() - check_started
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
    forward_module = sum(v["forward_seconds"] for v in inclusive.values())
    backward_module = sum(v["backward_seconds"] for v in inclusive.values())
    plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,) * rows)
    lengths = Counter(len(ix) for runs in plans for ix, _ in runs)
    delta_calls = sum(lengths.values()) * 6
    delta_payload = sum(length * count * 6 * 64 * 4 * 4
                        for length, count in lengths.items()) * 6
    result = {
        "schema": "splot-t0062-profile-v1",
        "mode": args.mode,
        "shape": args.shape,
        "batch_rows": rows,
        "sequence_length": tokens_per_row,
        "valid_tokens": int(inputs[3].sum()),
        "config_sha256": t52.sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "step_seconds": {
            "n": len(times), "median": statistics.median(times),
            "mean": statistics.mean(times), "min": min(times), "max": max(times),
        },
        "tokens_per_second": int(inputs[3].sum()) / statistics.median(times),
        "components": {
            "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "optimizer_seconds": optimizer_seconds,
            "check_seconds": check_seconds,
        },
        "module_inclusive": inclusive,
        "forward_exclusive_seconds": max(0.0, forward_seconds - forward_module),
        "backward_exclusive_seconds": max(0.0, backward_seconds - backward_module),
        "document_runs": sum(lengths.values()),
        "run_lengths": dict(sorted(lengths.items())),
        "delta_calls": delta_calls,
        "estimated_delta_io_bytes": delta_payload,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "parameters": sum(p.numel() for p in model.parameters()),
        "routed_experts_per_token": 2,
        "physical_experts_per_pool": 8,
        "candidate": None if pool is None else pool.stats(),
        "gpu_utilization_snapshot": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True).strip(),
        "test_blocks_read": False,
    }
    write(out / "profile.json", result)
    if pool is not None:
        graph.disable(pool.original)
    print(json.dumps({k: result[k] for k in (
        "mode", "shape", "step_seconds", "tokens_per_second",
        "components", "forward_exclusive_seconds",
        "backward_exclusive_seconds", "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes", "candidate")}, indent=2))


if __name__ == "__main__":
    main()
