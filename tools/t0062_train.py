"""T0062 matched reference/candidate 128-update learning and exactness run."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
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
import t0058_diagnostics as t58
import t0060_diagnostics as t60
import t0062_delta_graph as graph
import corpus_bridge_v4 as bridge
from experiment import (assert_post_update_finite, parameter_digest,
                        restore_rng, seed_all, snapshot_rng)
from pretraining_stream import IGNORE


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(value):
    return hashlib.sha256(t52.canonical(value)).hexdigest()


def evaluate_panel(model, blocks, config, meta, device):
    return t60.evaluate_blocks(model, blocks, config, meta, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--order-run", required=True, type=Path,
                        help="T0060 run.json supplying the first block order")
    parser.add_argument("--mode", choices=("reference", "candidate"), required=True)
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-size", type=int, default=64)
    parser.add_argument("--graph-length", type=int, default=512)
    args = parser.parse_args()
    if args.updates < 64 or args.updates > 256:
        raise ValueError("matched updates must be 64..256")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = load(args.config)
    panel = load(args.panel)
    order_run = load(args.order_run)
    block_ids = [row["block_ids"] for row in order_run["history"][:args.updates]]
    flat = [block for row in block_ids for block in row]
    if len(flat) != args.updates * 8 or len(set(flat)) != len(flat):
        raise RuntimeError("matched order is not unique 8-block batches")
    panel_blocks = [dataset.read_block(i) for i in panel["block_ids"]]
    meta = t58.segment_metadata(dataset)
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, _, optimizer, _, objective = t52.build(config, args.device)
    initial_model_digest = parameter_digest(model)
    initial_optimizer_digest = t52.state_digest(optimizer.state_dict())
    model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer_state = copy.deepcopy(optimizer.state_dict())

    def restore():
        model.load_state_dict(model_state)
        optimizer.load_state_dict(copy.deepcopy(optimizer_state))

    def batch(step):
        blocks = [dataset.read_block(i) for i in block_ids[step]]
        inputs, labels = t52.collate(blocks, args.device)
        return blocks, inputs, labels

    def update(step, inputs, labels):
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise FloatingPointError("nonfinite objective")
        output.total.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None):
            raise FloatingPointError("nonfinite gradient")
        optimizer.step()
        t50.sync(args.device)
        assert_post_update_finite(model, optimizer, f"step {step + 1}")
        return float(output.total.detach())

    # Warm all eager kernels, then restore the exact initial state.
    blocks, inputs, labels = batch(0)
    restore()
    optimizer.zero_grad(set_to_none=True)
    warm_output = objective(model, inputs, labels)
    warm_output.total.backward()
    optimizer.step()
    del warm_output, blocks, inputs, labels
    gc.collect()
    torch.cuda.synchronize(args.device)
    pool = None
    if args.mode == "candidate":
        pool = graph.enable(length=args.graph_length, heads=config["dense"]["q_heads"],
                            dim=config["dense"]["head_dim"], pool_size=args.pool_size,
                            device=args.device)
    restore()
    torch.cuda.synchronize(args.device)
    if parameter_digest(model) != initial_model_digest:
        raise RuntimeError("warmup restore changed model digest")
    if t52.state_digest(optimizer.state_dict()) != initial_optimizer_digest:
        raise RuntimeError("warmup restore changed optimizer digest")
    model.eval()
    initial_panel = evaluate_panel(model, panel_blocks, config, meta, args.device)
    model.train()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    history = []
    started = time.perf_counter()
    for step in range(args.updates):
        end_to_end_started = time.perf_counter()
        data_started = time.perf_counter()
        blocks, inputs, labels = batch(step)
        data_seconds = time.perf_counter() - data_started
        labels_count = int(labels[1].ne(IGNORE).sum())
        valid_count = int(inputs[3].sum())
        if pool is not None:
            pool.begin_step()
        t50.sync(args.device)
        step_started = time.perf_counter()
        forward_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise FloatingPointError("nonfinite objective")
        t50.sync(args.device)
        forward_seconds = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        output.total.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None):
            raise FloatingPointError("nonfinite gradient")
        t50.sync(args.device)
        backward_seconds = time.perf_counter() - backward_started
        optimizer_started = time.perf_counter()
        optimizer.step()
        t50.sync(args.device)
        optimizer_seconds = time.perf_counter() - optimizer_started
        check_started = time.perf_counter()
        assert_post_update_finite(model, optimizer, f"step {step + 1}")
        check_seconds = time.perf_counter() - check_started
        log_started = time.perf_counter()
        labels_cpu = labels[1].detach().cpu().tolist()
        order_digest = sha({"step": step + 1, "block_ids": block_ids[step],
                            "labels": labels_cpu})
        log_seconds = time.perf_counter() - log_started
        step_seconds = time.perf_counter() - step_started
        end_to_end_seconds = time.perf_counter() - end_to_end_started
        history.append({
            "step": step + 1, "block_ids": block_ids[step],
            "valid_tokens": valid_count, "ntp_labels": labels_count,
            "data_seconds": data_seconds, "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "optimizer_seconds": optimizer_seconds,
            "check_seconds": check_seconds, "log_seconds": log_seconds,
            "step_seconds": step_seconds,
            "end_to_end_seconds": end_to_end_seconds,
            "objective": float(output.total.detach()),
            "order_digest": order_digest,
        })
    training_seconds = time.perf_counter() - started
    model.eval()
    final_panel = evaluate_panel(model, panel_blocks, config, meta, args.device)
    routing = t58.instrument_routes(model, panel_blocks, config, meta, args.device)
    invariant = all(row["assignment_count"] == row["expected_assignments"]
                    for row in routing["rows"])
    final_model_digest = parameter_digest(model)
    final_optimizer_digest = t52.state_digest(optimizer.state_dict())
    rng_state = snapshot_rng(args.device)
    checkpoint = out / "checkpoint.pt"
    t52.atomic_checkpoint(checkpoint, {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": rng_state, "step": args.updates,
        "initial_model_digest": initial_model_digest,
        "final_model_digest": final_model_digest,
        "mode": args.mode,
    })
    steady = [row["end_to_end_seconds"] for row in history[4:]]
    summary = {
        "schema": "splot-t0062-matched-run-v1",
        "mode": args.mode,
        "config_sha256": sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "panel_sha256": sha(panel),
        "order_sha256": sha([row["block_ids"] for row in history]),
        "seed": config["training"]["seed"],
        "updates": args.updates,
        "unique_blocks": len(set(flat)),
        "initial_model_digest": initial_model_digest,
        "initial_optimizer_digest": initial_optimizer_digest,
        "final_model_digest": final_model_digest,
        "final_optimizer_digest": final_optimizer_digest,
        "initial_panel_bpb": initial_panel["total"]["content_bpb"],
        "final_panel_bpb": final_panel["total"]["content_bpb"],
        "panel_delta_bpb": (final_panel["total"]["content_bpb"]
                            - initial_panel["total"]["content_bpb"]),
        "panel_bytes": final_panel["total"]["content_bytes"],
        "panel_labels": final_panel["total"]["content_labels"],
        "training_seconds": training_seconds,
        "steady_step_seconds": {
            "n": len(steady), "median": statistics.median(steady),
            "mean": statistics.mean(steady), "min": min(steady),
            "max": max(steady),
            "p90": sorted(steady)[int(.9 * (len(steady) - 1))],
        },
        "step_seconds_sum": sum(row["step_seconds"] for row in history),
        "end_to_end_seconds_sum": sum(row["end_to_end_seconds"] for row in history),
        "forward_seconds_sum": sum(row["forward_seconds"] for row in history),
        "backward_seconds_sum": sum(row["backward_seconds"] for row in history),
        "optimizer_seconds_sum": sum(row["optimizer_seconds"] for row in history),
        "check_seconds_sum": sum(row["check_seconds"] for row in history),
        "log_seconds_sum": sum(row["log_seconds"] for row in history),
        "data_seconds_sum": sum(row["data_seconds"] for row in history),
        "tokens_per_second": sum(row["valid_tokens"] for row in history)
        / sum(row["end_to_end_seconds"] for row in history),
        "labels_per_second": sum(row["ntp_labels"] for row in history)
        / sum(row["end_to_end_seconds"] for row in history),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "routing": {
            "rows": len(routing["rows"]),
            "global_dead": routing["global_dead"],
            "assignment_invariant": invariant,
            "cell_absences": sum(row["dead_cell_experts"] for row in routing["rows"]),
        },
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "candidate": None if pool is None else pool.stats(),
        "test_blocks_read": False,
        "history": history,
    }
    write(out / "run.json", summary)
    if pool is not None:
        graph.disable(pool.original)
    print(json.dumps({k: summary[k] for k in (
        "mode", "initial_panel_bpb", "final_panel_bpb", "panel_delta_bpb",
        "steady_step_seconds", "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes", "final_model_digest", "candidate")}, indent=2))


if __name__ == "__main__":
    main()
