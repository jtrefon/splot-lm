"""T0064 matched SPLOT-only reference/candidate training arm.

Both arms use the same deterministic plan, seed, objective and optimizer.  The
reference arm captures the same bounded graph pool as the candidate but leaves
it disabled; this matched-allocator control makes the Muon step bitwise
reproducible across processes.  The candidate arm replays the pool explicitly.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import t0058_diagnostics as t58
import t0060_diagnostics as t60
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


def write_progress(path, value):
    """Atomic progress write, safe against the heartbeat thread."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}."
                         f"{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False) + "\n")
    os.replace(tmp, path)


class Heartbeat:
    """Independent liveness writer for long validation/checkpoint phases."""

    def __init__(self, path, interval=5.0):
        self.path = Path(path)
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.interval):
            write_progress(self.path, {
                "updated_monotonic": time.monotonic(),
                "phase": "heartbeat",
            })

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


def canonicalize_optimizer(optimizer):
    """Make loaded state tensors contiguous without changing their values.

    Muon's BF16 Newton-Schulz step is sensitive to state-tensor layout across
    processes.  Canonical contiguous clones make checkpoint continuation
    bitwise reproducible while preserving every checkpoint value.
    """
    for group in ("muon", "adamw"):
        sub = getattr(optimizer, group, None)
        if sub is None:
            continue
        for entry in sub.state.values():
            for key, value in list(entry.items()):
                if torch.is_tensor(value):
                    entry[key] = value.detach().clone().contiguous()
    if not hasattr(optimizer, "muon"):
        for entry in optimizer.state.values():
            for key, value in list(entry.items()):
                if torch.is_tensor(value):
                    entry[key] = value.detach().clone().contiguous()


def read_status(path):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def host_available():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--mode", choices=("reference", "candidate"),
                        required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--graph-length", type=int, default=512)
    parser.add_argument("--budget-gib", type=float, default=16.0)
    parser.add_argument("--capture-limit-gib", type=float, default=4.0)
    parser.add_argument("--start-checkpoint", type=Path)
    parser.add_argument("--full-validation", action="store_true")
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output must be empty")
    heartbeat = (Heartbeat(args.progress)
                 if args.progress is not None else None)
    if heartbeat is not None:
        heartbeat.start()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = load(args.config)
    panel = load(args.panel)
    plan = load(args.plan)
    updates = plan["updates"]
    if plan["batch_size"] != 8 or plan["updates"] < 512:
        raise RuntimeError("T0064 requires B8 and at least 512 updates")
    if plan["manifest_sha256"] != dataset.manifest_sha256:
        raise RuntimeError("plan/dataset manifest mismatch")
    batches = plan["block_ids"]
    if len(batches) != updates or any(len(row) != 8 for row in batches):
        raise RuntimeError("invalid plan shape")
    flat = [block_id for row in batches for block_id in row]
    if len(set(flat)) != len(flat):
        raise RuntimeError("plan repeats a block")
    panel_blocks = [dataset.read_block(i) for i in panel["block_ids"]]
    meta = t58.segment_metadata(dataset)
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, family, optimizer, _, objective = t52.build(config, args.device)
    if family != "splot":
        raise RuntimeError("T0064 sustained training is SPLOT-only")
    checkpoint_identity = None
    if args.start_checkpoint is not None:
        state = torch.load(args.start_checkpoint, map_location="cpu",
                           weights_only=True)
        checkpoint_identity = state.get("identity")
        if (not isinstance(checkpoint_identity, dict)
                or checkpoint_identity.get("manifest_sha256")
                != dataset.manifest_sha256):
            raise RuntimeError("checkpoint manifest identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        canonicalize_optimizer(optimizer)
        restore_rng(state["rng"])
    model.train()
    initial_model_digest = parameter_digest(model)
    initial_optimizer_digest = t52.state_digest(optimizer.state_dict())
    initial_model = {key: value.detach().clone()
                     for key, value in model.state_dict().items()}
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    initial_rng = snapshot_rng(args.device)

    def restore_initial():
        model.load_state_dict(initial_model)
        optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
        canonicalize_optimizer(optimizer)
        restore_rng(initial_rng)

    def batch(step):
        blocks = [dataset.read_block(i) for i in batches[step]]
        inputs, labels = t52.collate(blocks, args.device)
        return blocks, inputs, labels

    def update(inputs, labels):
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
        assert_post_update_finite(model, optimizer, "update")
        return float(output.total.detach())

    # Warm kernels and initialize optimizer temporaries, then restore exactly.
    _, warm_inputs, warm_labels = batch(0)
    restore_initial()
    update(warm_inputs, warm_labels)
    del warm_inputs, warm_labels
    gc.collect()
    torch.cuda.synchronize(args.device)
    restore_initial()
    if parameter_digest(model) != initial_model_digest:
        raise RuntimeError("warmup restore changed model digest")
    if t52.state_digest(optimizer.state_dict()) != initial_optimizer_digest:
        raise RuntimeError("warmup restore changed optimizer digest")

    pool = model.enable_delta_graph(
        length=args.graph_length, pool_size=args.pool_size,
        budget_bytes=int(args.budget_gib * 1024 ** 3),
        capture_limit_bytes=int(args.capture_limit_gib * 1024 ** 3))
    torch.cuda.synchronize(args.device)
    idle_pool = None
    if args.mode == "reference":
        idle_pool = pool
        model.disable_delta_graph()
    if parameter_digest(model) != initial_model_digest:
        raise RuntimeError("graph capture changed model digest")
    if t52.state_digest(optimizer.state_dict()) != initial_optimizer_digest:
        raise RuntimeError("graph capture changed optimizer digest")

    model.eval()
    initial_panel = t60.evaluate_blocks(model, panel_blocks, config, meta,
                                        args.device)
    model.train()
    torch.cuda.reset_peak_memory_stats(args.device)
    history = []
    started = time.perf_counter()
    for step in range(updates):
        end_to_end_started = time.perf_counter()
        data_started = time.perf_counter()
        blocks, inputs, labels = batch(step)
        data_seconds = time.perf_counter() - data_started
        labels_count = int(labels[1].ne(IGNORE).sum())
        valid_count = int(inputs[3].sum())
        if args.mode == "candidate":
            active = model.begin_delta_graph_step()
            if not active:
                raise RuntimeError("delta graph pool is poisoned")
        t50.sync(args.device)
        step_started = time.perf_counter()
        try:
            forward_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = objective(model, inputs, labels)
            if not torch.isfinite(output.total):
                raise FloatingPointError("nonfinite objective")
            t50.sync(args.device)
            forward_seconds = time.perf_counter() - forward_started
            backward_started = time.perf_counter()
            output.total.backward()
            if not all(torch.isfinite(p.grad).all()
                       for p in model.parameters() if p.grad is not None):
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
        except BaseException:
            if args.mode == "candidate":
                model.abort_delta_graph_step()
            raise
        if args.mode == "candidate":
            model.end_delta_graph_step()
        log_started = time.perf_counter()
        labels_cpu = labels[1].detach().cpu().tolist()
        order_digest = sha({"step": step + 1, "block_ids": batches[step],
                            "labels": labels_cpu})
        log_seconds = time.perf_counter() - log_started
        step_seconds = time.perf_counter() - step_started
        end_to_end_seconds = time.perf_counter() - end_to_end_started
        graph_step = None
        if args.mode == "candidate":
            graph_step = model.delta_graph_stats()["step_history"][-1]
        row = {
            "step": step + 1, "block_ids": batches[step],
            "valid_tokens": valid_count, "ntp_labels": labels_count,
            "data_seconds": data_seconds, "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "optimizer_seconds": optimizer_seconds,
            "check_seconds": check_seconds, "log_seconds": log_seconds,
            "step_seconds": step_seconds,
            "end_to_end_seconds": end_to_end_seconds,
            "objective": float(output.total.detach()),
            "order_digest": order_digest, "graph_step": graph_step,
        }
        history.append(row)
        if args.progress is not None:
            write_progress(args.progress, {
                "updated_monotonic": time.monotonic(),
                "step": step + 1, "updates": updates, "phase": "train",
                "mode": args.mode, "objective": row["objective"],
            })
    training_seconds = time.perf_counter() - started
    model.eval()
    final_panel = t60.evaluate_blocks(model, panel_blocks, config, meta,
                                      args.device)
    full_validation = (t56.evaluate_real(model, dataset, config,
                                         device=args.device)
                       if args.full_validation else None)
    routing = t58.instrument_routes(model, panel_blocks, config, meta,
                                    args.device)
    invariant = all(row["assignment_count"] == row["expected_assignments"]
                    for row in routing["rows"])
    final_model_digest = parameter_digest(model)
    final_optimizer_digest = t52.state_digest(optimizer.state_dict())
    rng_state = snapshot_rng(args.device)
    rng_digest = t52.rng_digest(rng_state)
    if args.mode == "candidate":
        graph_stats = model.delta_graph_stats()
        model.disable_delta_graph()
    else:
        graph_stats = idle_pool.stats()
    checkpoint = out / "checkpoint.pt"
    t52.atomic_checkpoint(checkpoint, {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": rng_state, "step": updates,
        "config_sha256": sha(config), "manifest_sha256": dataset.manifest_sha256,
        "panel_sha256": sha(panel), "plan_sha256": sha(plan),
        "initial_model_digest": initial_model_digest,
        "final_model_digest": final_model_digest,
        "final_optimizer_digest": final_optimizer_digest,
        "rng_digest": rng_digest, "mode": args.mode,
        "graph_config": None if graph_stats is None else {
            "length": graph_stats["length"], "heads": graph_stats["heads"],
            "dim": graph_stats["dim"],
            "requested_slots": graph_stats["requested_slots"],
            "captured_slots": graph_stats["captured_slots"],
            "budget_bytes": graph_stats["budget_bytes"],
        },
    })
    steady = [row["end_to_end_seconds"] for row in history[4:]]
    result = {
        "schema": "splot-t0064-arm-v1",
        "mode": args.mode,
        "family": family,
        "config_sha256": sha(config),
        "manifest_sha256": dataset.manifest_sha256,
        "panel_sha256": sha(panel),
        "plan_sha256": sha(plan),
        "order_sha256": plan["order_sha256"],
        "seed": config["training"]["seed"],
        "updates": updates,
        "batch_size": 8,
        "unique_blocks": len(set(flat)),
        "content_targets": plan["content_targets"],
        "ntp_labels": sum(row["ntp_labels"] for row in history),
        "valid_tokens": sum(row["valid_tokens"] for row in history),
        "token_bytes": plan["token_bytes"],
        "ideal_macs": plan["ideal_macs"],
        "initial_model_digest": initial_model_digest,
        "initial_optimizer_digest": initial_optimizer_digest,
        "final_model_digest": final_model_digest,
        "final_optimizer_digest": final_optimizer_digest,
        "rng_digest": rng_digest,
        "initial_panel_bpb": initial_panel["total"]["content_bpb"],
        "final_panel_bpb": final_panel["total"]["content_bpb"],
        "panel_delta_bpb": (final_panel["total"]["content_bpb"]
                            - initial_panel["total"]["content_bpb"]),
        "panel_bytes": final_panel["total"]["content_bytes"],
        "panel_labels": final_panel["total"]["content_labels"],
        "full_validation": full_validation,
        "training_seconds": training_seconds,
        "steady_step_seconds": {
            "n": len(steady), "median": statistics.median(steady),
            "mean": statistics.mean(steady), "min": min(steady),
            "max": max(steady),
            "p90": sorted(steady)[int(.9 * (len(steady) - 1))],
        },
        "step_seconds_sum": sum(row["step_seconds"] for row in history),
        "end_to_end_seconds_sum": sum(row["end_to_end_seconds"]
                                      for row in history),
        "forward_seconds_sum": sum(row["forward_seconds"] for row in history),
        "backward_seconds_sum": sum(row["backward_seconds"] for row in history),
        "optimizer_seconds_sum": sum(row["optimizer_seconds"]
                                     for row in history),
        "check_seconds_sum": sum(row["check_seconds"] for row in history),
        "log_seconds_sum": sum(row["log_seconds"] for row in history),
        "data_seconds_sum": sum(row["data_seconds"] for row in history),
        "tokens_per_second": sum(row["valid_tokens"] for row in history)
        / sum(row["end_to_end_seconds"] for row in history),
        "labels_per_second": sum(row["ntp_labels"] for row in history)
        / sum(row["end_to_end_seconds"] for row in history),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "host_peak_rss_bytes": read_status("/proc/self/status"),
        "host_available_bytes_end": host_available(),
        "cuda_mem_info_end": list(torch.cuda.mem_get_info(args.device)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "routing": {
            "rows": len(routing["rows"]),
            "global_dead": routing["global_dead"],
            "assignment_invariant": invariant,
            "cell_absences": sum(row["dead_cell_experts"]
                                 for row in routing["rows"]),
        },
        "graph": graph_stats,
        "idle_pool_control": args.mode == "reference",
        "checkpoint_identity": checkpoint_identity,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "test_blocks_read": False,
        "history": history,
    }
    write(out / "run.json", result)
    if heartbeat is not None:
        heartbeat.stop()
    if args.progress is not None:
        write_progress(args.progress, {
            "updated_monotonic": time.monotonic(), "step": updates,
            "updates": updates, "phase": "done", "mode": args.mode,
        })
    print(json.dumps({key: result[key] for key in (
        "mode", "updates", "content_targets", "final_panel_bpb",
        "steady_step_seconds", "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes", "final_model_digest",
        "final_optimizer_digest", "graph")}, indent=2))


if __name__ == "__main__":
    main()
