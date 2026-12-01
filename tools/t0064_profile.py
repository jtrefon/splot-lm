"""T0064 bounded pool-size / memory / throughput trade-off profile."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0064_common as common
import corpus_bridge_v4 as bridge
from experiment import seed_all


def long_batch(dataset, block_ids, rows=2, blocks_per_row=4):
    blocks = []
    for row in range(rows):
        chunks = [dataset.read_block(i) for i in
                  block_ids[row * blocks_per_row:(row + 1) * blocks_per_row]]
        length = sum(len(chunk["input_ids"]) for chunk in chunks)
        blocks.append({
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
        })
    return blocks


def single(args):
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.load(args.config)
    run = common.load(args.order_run)
    ids = run["history"][0]["block_ids"]
    if args.shape == "512":
        blocks = [dataset.read_block(i) for i in ids]
        rows = 8
    else:
        blocks = long_batch(dataset, ids, rows=2, blocks_per_row=4)
        rows = 2
    inputs, labels = t52.collate(blocks, args.device)
    t50.configure_cuda()
    model, family, optimizer, objective, _ = common.build(
        config, args.device, args.checkpoint)
    if family != "splot":
        raise RuntimeError("SPLOT-only profile")
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(args.device)
    common.update(model, optimizer, objective, inputs, labels, args.device)
    initial = common.snapshot(model, optimizer, args.device)
    pool = None
    if args.mode == "candidate":
        pool = model.enable_delta_graph(
            length=int(args.shape), pool_size=args.pool_size,
            budget_bytes=int(args.budget_gib * 1024 ** 3),
            capture_limit_bytes=int(args.capture_limit_gib * 1024 ** 3))
        torch.cuda.synchronize(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    times = []
    for _ in range(args.steps):
        common.restore(model, optimizer, initial)
        torch.cuda.synchronize(args.device)
        started = __import__("time").perf_counter()
        common.update(model, optimizer, objective, inputs, labels,
                      args.device, graph_mode=args.mode == "candidate")
        torch.cuda.synchronize(args.device)
        times.append(__import__("time").perf_counter() - started)
    result = {
        "schema": "splot-t0064-profile-single-v1",
        "mode": args.mode,
        "shape": args.shape,
        "rows": rows,
        "sequence_length": int(args.shape),
        "pool_size": args.pool_size,
        "steps": args.steps,
        "step_seconds": {
            "n": len(times), "median": statistics.median(times),
            "mean": statistics.mean(times), "min": min(times), "max": max(times),
        },
        "tokens_per_second": int(inputs[3].sum()) / statistics.median(times),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "config_sha256": common.sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "checkpoint_sha256": __import__("hashlib").sha256(
            Path(args.checkpoint).read_bytes()).hexdigest(),
        "graph": None if pool is None else pool.stats(),
        "gpu_utilization_snapshot": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True).strip(),
        "test_blocks_read": False,
    }
    common.write(args.out, result)
    print(json.dumps({key: result[key] for key in (
        "mode", "shape", "pool_size", "step_seconds",
        "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes")}, indent=2))


def parent(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output must be empty")
    configs = []
    for shape, pools in (("512", (8, 16, 32, 48)),
                         ("2048", (4, 8, 12, 16))):
        configs.append((shape, "reference", 0))
        configs.extend((shape, "candidate", pool) for pool in pools)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).resolve().parents[1] / "src"), str(TOOLS)]))
    results = {}
    for shape, mode, pool_size in configs:
        key = f"{shape}-{mode}-{pool_size}"
        path = out / f"{key}.json"
        command = [
            sys.executable, str(Path(__file__).resolve()), "--single",
            "--dataset-root", str(args.dataset_root),
            "--manifest-sha256", args.manifest_sha256,
            "--config", str(args.config), "--checkpoint", str(args.checkpoint),
            "--order-run", str(args.order_run), "--device", args.device,
            "--shape", shape, "--mode", mode, "--pool-size", str(pool_size),
            "--steps", str(args.steps), "--out", str(path),
            "--budget-gib", str(args.budget_gib),
            "--capture-limit-gib", str(args.capture_limit_gib),
        ]
        subprocess.run(command, check=True, env=env,
                       cwd=Path(__file__).resolve().parents[1])
        results[key] = common.load(path)
    summary = {"schema": "splot-t0064-profile-v1", "results": results,
               "tradeoffs": {}}
    for shape in ("512", "2048"):
        reference = results[f"{shape}-reference-0"]["step_seconds"]["median"]
        rows = []
        for mode, pool_size in [( "candidate", p) for p in
                                ((8, 16, 32, 48) if shape == "512"
                                 else (4, 8, 12, 16))]:
            item = results[f"{shape}-{mode}-{pool_size}"]
            graph = item["graph"]
            rows.append({
                "pool_size": pool_size,
                "median_seconds": item["step_seconds"]["median"],
                "speedup": reference / item["step_seconds"]["median"],
                "reduction": 1 - item["step_seconds"]["median"] / reference,
                "captured_slots": graph["captured_slots"],
                "graph_coverage": graph["graph_coverage"],
                "capture_seconds": graph["capture_seconds"],
                "capture_used_bytes": graph["capture_used_bytes"],
                "peak_allocated_bytes": item["peak_cuda_allocated_bytes"],
                "peak_reserved_bytes": item["peak_cuda_reserved_bytes"],
            })
        summary["tradeoffs"][shape] = {
            "reference_median_seconds": reference,
            "reference_peak_allocated_bytes":
                results[f"{shape}-reference-0"]["peak_cuda_allocated_bytes"],
            "reference_peak_reserved_bytes":
                results[f"{shape}-reference-0"]["peak_cuda_reserved_bytes"],
            "candidates": rows,
        }
    common.write(out / "profile.json", summary)
    print(json.dumps(summary["tradeoffs"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--order-run", required=True, type=Path)
    parser.add_argument("--shape", choices=("512", "2048"), default="512")
    parser.add_argument("--mode", choices=("reference", "candidate"),
                        default="reference")
    parser.add_argument("--pool-size", type=int, default=0)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--budget-gib", type=float, default=18.0)
    parser.add_argument("--capture-limit-gib", type=float, default=14.0)
    args = parser.parse_args()
    if args.single:
        single(args)
    else:
        parent(args)


if __name__ == "__main__":
    main()
