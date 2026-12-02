"""T0073 bounded runner preflight timing for the all-arm budget."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import t0066_mtp_common as mtp
import t0073_common as common
import corpus_bridge_v4 as bridge
from experiment import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("timing output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.strict_load(args.config)
    plan = common.strict_load(args.plan)["plan"]
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(args.device)
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, family, optimizer, policy, objective = t52.build(config, args.device)
    rows = []
    started = time.perf_counter()
    for step in range(args.updates):
        blocks = [dataset.read_block(i) for i in plan[step]["block_ids"]]
        inputs, labels = t52.collate(blocks, args.device)
        t50.sync(args.device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        output.total.backward()
        if not torch.isfinite(output.total):
            raise FloatingPointError("nonfinite preflight objective")
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None):
            raise FloatingPointError("nonfinite preflight gradient")
        optimizer.step()
        t50.sync(args.device)
        rows.append(time.perf_counter() - t0)
    train_seconds = time.perf_counter() - started
    eval_started = time.perf_counter()
    validation = t56.evaluate_real(model, dataset, config, device=args.device)
    eval_seconds = time.perf_counter() - eval_started
    ckpt_started = time.perf_counter()
    info = t52.atomic_checkpoint(out / "preflight-checkpoint.pt", {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": mtp.common.snapshot_rng(args.device), "step": args.updates,
    })
    ckpt_seconds = time.perf_counter() - ckpt_started
    result = {
        "schema": "splot-t0073-timing-v1",
        "config_sha256": common.canonical_sha(config),
        "family": family,
        "updates": args.updates,
        "step_seconds": {"n": len(rows), "median": statistics.median(rows),
                         "mean": statistics.fmean(rows), "min": min(rows),
                         "max": max(rows),
                         "p90": sorted(rows)[int(.9 * (len(rows) - 1))]},
        "train_seconds": train_seconds,
        "validation_seconds": eval_seconds,
        "validation_content_bpb": validation["total"]["content_bpb"],
        "checkpoint_seconds": ckpt_seconds,
        "checkpoint_bytes": info["bytes"],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "test_blocks_read": False,
    }
    common.write_json(out / "timing.json", result)
    print(json.dumps({k: result[k] for k in (
        "updates", "step_seconds", "train_seconds", "validation_seconds",
        "checkpoint_seconds", "checkpoint_bytes", "peak_allocated_bytes",
        "peak_reserved_bytes")}, indent=2))


if __name__ == "__main__":
    main()
