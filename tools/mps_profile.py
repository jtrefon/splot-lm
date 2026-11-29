"""Phase-resolved MPS diagnosis on the exact T0046 batches (no outcome selection)."""
import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch

from experiment import assert_post_update_finite, parameter_digest, seed_all
from optimizers import build_optimizer
from pilot_stream_real import _collate, verify_provenance
from pilot_stream_training import StreamTrainingAdapter
from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM, training_objective


def sync(device):
    if torch.device(device).type == "mps":
        torch.mps.synchronize()


def memory(device):
    return {"mps_allocated": torch.mps.current_allocated_memory(),
            "mps_driver": torch.mps.driver_allocated_memory(),
            "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def pressure():
    try:
        value = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_level"],
                                        text=True).strip()
        return int(value)
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer-artifact", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--provenance-sha256", required=True)
    parser.add_argument("--splot-checkpoint", required=True, type=Path)
    parser.add_argument("--dense-checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=32)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    training = config["training"]
    dense = DenseConfig(**config["dense"])
    adapter = StreamTrainingAdapter.open(
        args.dataset_root, args.manifest_sha256,
        tokenizer_artifact=args.tokenizer_artifact, expected_vocab=16384)
    binding = adapter.identity.tokenizer_binding
    provenance = verify_provenance(
        args.provenance, args.provenance_sha256, adapter.loaded,
        {"matches_dataset": binding.matches_dataset,
         "artifact_sha256": binding.artifact_sha256,
         "table_sha256": binding.table_sha256})
    splot_ckpt = torch.load(args.splot_checkpoint, map_location="cpu", weights_only=True)
    dense_ckpt = torch.load(args.dense_checkpoint, map_location="cpu", weights_only=True)
    splot_indices = [tuple(row["batch_indices"]) for row in splot_ckpt["history"]]
    if splot_indices != [tuple(row["batch_indices"]) for row in dense_ckpt["history"]]:
        raise SystemExit("paired batch indices differ")
    family = config.get("model_family", "splot")
    seed_all(training["seed"])
    if family == "dense-ntp":
        model = DenseLM(dense).to("mps")
        objective = lambda m, x, y: __import__("experiment").dense_ntp_objective(m, x, y)
    else:
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTLM(recurrence,
                        expert_intermediate=config["expert_intermediate"]).to("mps")
        objective = lambda m, x, y: training_objective(
            m, x, y, mode=training["mode"], loops=training["loops"],
            depth_weight=training["depth_weight"],
            offset_weight=training["offset_weight"],
            balance_weight=training["balance_weight"])
    optimizer, optimizer_policy = build_optimizer(model, training)

    lengths = []
    cached = {}
    for index, block in adapter.iter_blocks("train", shuffle=False):
        cached[index] = block
        lengths.append((sum(1 for value in block["valid"] if value), index))
    lengths.sort()
    diverse = []
    for position in range(8):
        diverse.append(lengths[(position * (len(lengths) - 1)) // 7][1])

    def block_for(step):
        batch = next(iter(adapter.iter_steps("train", 1, start_step=step, seed=42)))
        return batch[0][1]

    phases = []
    model.train()
    for step in range(args.updates):
        batch = splot_indices[step]
        sync("mps")
        t0 = time.perf_counter()
        block = block_for(step)
        inputs, labels = _collate([block], "mps")
        sync("mps")
        t1 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        sync("mps")
        t2 = time.perf_counter()
        output = objective(model, inputs, labels)
        sync("mps")
        t3 = time.perf_counter()
        output.total.backward()
        sync("mps")
        t4 = time.perf_counter()
        optimizer.step()
        sync("mps")
        t5 = time.perf_counter()
        assert_post_update_finite(model, optimizer, f"profile step {step + 1}")
        sync("mps")
        t6 = time.perf_counter()
        phases.append({"step_index": step + 1, "batch": list(batch),
                       "tokens": sum(1 for value in block["valid"] if value),
                       "data": t1 - t0, "zero_grad": t2 - t1,
                       "forward": t3 - t2, "backward": t4 - t3,
                       "optimizer": t5 - t4, "post_check": t6 - t5,
                       "total": t6 - t0, **memory("mps")})
    # Shape sensitivity: forward/backward only, no optimizer step.
    model.train()
    diverse_rows = []
    for index in diverse:
        block = cached[index]
        inputs, labels = _collate([block], "mps")
        sync("mps")
        start = time.perf_counter()
        output = objective(model, inputs, labels)
        output.total.backward()
        sync("mps")
        diverse_rows.append({"block": index, "tokens": sum(1 for v in block["valid"] if v),
                             "forward_backward": time.perf_counter() - start})
        optimizer.zero_grad(set_to_none=True)
    # Checkpoint and one validation block.
    checkpoint = args.out.parent / "profile-checkpoint.pt"
    sync("mps")
    start = time.perf_counter()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
    sync("mps")
    checkpoint_seconds = time.perf_counter() - start
    checkpoint_bytes = checkpoint.stat().st_size
    checkpoint.unlink()
    model.eval()
    validation_block = next(iter(adapter.iter_steps("validation", 1, start_step=0, seed=42)))[0][1]
    inputs, labels = _collate([validation_block], "mps")
    sync("mps")
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(*inputs, loops=training["loops"]).logits[training["loops"]] \
            if family != "dense-ntp" else model(*inputs)[0]
    sync("mps")
    validation_forward = time.perf_counter() - start
    losses = torch.nn.functional.cross_entropy(
        logits[0].float(), torch.tensor(validation_block["labels"][1], device="mps"),
        ignore_index=-100, reduction="none")
    sync("mps")
    start = time.perf_counter()
    for position in range(64):
        float(losses[position])
    sync("mps")
    scalar_loop = time.perf_counter() - start
    start = time.perf_counter()
    float(losses.sum())
    sync("mps")
    scalar_sum = time.perf_counter() - start

    # CPU-side dispatch profile of one update (device kernel times are unavailable).
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            inputs, labels = _collate([block_for(0)], "mps")
            optimizer.zero_grad(set_to_none=True)
            output = objective(model, inputs, labels)
            output.total.backward()
            optimizer.step()
            sync("mps")
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)
        events = len(prof.events())
    except Exception as exc:  # pragma: no cover - diagnostics only
        table, events = f"profiler unavailable: {type(exc).__name__}: {exc}", 0

    step_times = [row["total"] for row in phases]
    result = {
        "schema": "splot-T0048-mps-profile-v1",
        "arm": family, "updates": args.updates,
        "parameters": sum(p.numel() for p in model.parameters()),
        "parameter_digest": parameter_digest(model),
        "optimizer": optimizer_policy["name"],
        "provenance_sha256": provenance["sha256"],
        "phases": phases,
        "phase_means": {key: sum(row[key] for row in phases) / len(phases)
                        for key in ("data", "zero_grad", "forward", "backward",
                                    "optimizer", "post_check", "total")},
        "quarters": [sum(step_times[i:i + 8]) / 8 for i in range(0, 32, 8)],
        "diverse_blocks": diverse_rows,
        "memory": memory("mps"),
        "memory_level_percent": pressure(),
        "checkpoint": {"seconds": checkpoint_seconds, "bytes": checkpoint_bytes},
        "validation": {"forward_seconds": validation_forward,
                       "scalar_loop_64": scalar_loop, "scalar_reduce": scalar_sum,
                       "scalar_ratio": scalar_loop / 64 / scalar_sum if scalar_sum else None},
        "dispatch_profile": {"events": events, "table": table,
                             "device_kernel_counts": "unavailable on this torch/MPS build"},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps({"arm": family, "phase_means": result["phase_means"],
                      "quarters": result["quarters"],
                      "checkpoint": result["checkpoint"],
                      "validation": result["validation"],
                      "memory": result["memory"]}, indent=2))


if __name__ == "__main__":
    main()
