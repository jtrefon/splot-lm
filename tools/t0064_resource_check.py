"""T0064 benign resource-budget check: progressive capture must stop early."""
from __future__ import annotations

import argparse
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--headroom-gib", type=float, default=1.5,
                        help="capture allowance above the observed eager peak")
    parser.add_argument("--update-headroom-gib", type=float, default=6.0,
                        help="process-cap allowance for post-capture updates")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.load(args.config)
    plan = common.load(args.plan)
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, family, optimizer, objective, _ = common.build(config, args.device)
    if family != "splot":
        raise RuntimeError("SPLOT-only resource check")
    blocks = [dataset.read_block(i) for i in plan["block_ids"][0]]
    inputs, labels = t52.collate(blocks, args.device)
    model.train()
    torch.cuda.reset_peak_memory_stats(args.device)
    optimizer.zero_grad(set_to_none=True)
    warm = objective(model, inputs, labels)
    warm.total.backward()
    optimizer.step()
    t50.sync(args.device)
    peak_eager = torch.cuda.max_memory_allocated(args.device)
    reserved_eager = torch.cuda.memory_reserved(args.device)
    budget = (max(peak_eager, reserved_eager)
              + int(args.headroom_gib * 1024 ** 3)
              + int(args.update_headroom_gib * 1024 ** 3)
              + 512 * 1024 ** 2)
    capture_limit = int(args.headroom_gib * 1024 ** 3)
    del warm
    model.zero_grad(set_to_none=True)
    pool = model.enable_delta_graph(
        length=512, pool_size=args.pool_size, budget_bytes=budget,
        capture_limit_bytes=capture_limit)
    torch.cuda.synchronize(args.device)
    stats = pool.stats()
    model.begin_delta_graph_step()
    optimizer.zero_grad(set_to_none=True)
    output = objective(model, inputs, labels)
    output.total.backward()
    optimizer.step()
    t50.sync(args.device)
    model.end_delta_graph_step()
    stats_after = pool.stats()
    free, total = torch.cuda.mem_get_info(args.device)
    result = {
        "schema": "splot-t0064-resource-check-v1",
        "pool_size_requested": args.pool_size,
        "captured_slots": stats["captured_slots"],
        "stopped_reason": stats["stopped_reason"],
        "budget_bytes": budget,
        "capture_limit_bytes": capture_limit,
        "cap_bytes": stats["cap_bytes"],
        "peak_eager_allocated_bytes": peak_eager,
        "reserved_eager_bytes": reserved_eager,
        "reserved_before_bytes": stats["reserved_before_bytes"],
        "reserved_after_capture_bytes": stats["reserved_after_bytes"],
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "capture_errors": stats["capture_errors"],
        "capture_seconds": stats["capture_seconds"],
        "graph_calls": stats_after["graph_calls"],
        "fallback_calls": stats_after["fallback_calls"],
        "fallback_reasons": stats_after["fallback_reasons"],
        "loss": float(output.total.detach()),
        "finite_loss": bool(torch.isfinite(output.total)),
        "free_bytes_end": free,
        "total_bytes": total,
        "test_blocks_read": False,
    }
    result["passed"] = (
        result["captured_slots"] < result["pool_size_requested"]
        and result["stopped_reason"] in ("budget", "capture_limit")
        and result["peak_reserved_bytes"] <= result["budget_bytes"]
        and not any("oom" in error.lower()
                    for error in result["capture_errors"])
        and result["finite_loss"]
        and result["fallback_calls"] > 0)
    common.write(out / "resource_check.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
