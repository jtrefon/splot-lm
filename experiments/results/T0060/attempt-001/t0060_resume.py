"""T0060 exact continuation qualification on the actual fresh 9M run path."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import corpus_bridge_v4 as bridge
from experiment import parameter_digest, restore_rng, seed_all, snapshot_rng


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def prefix_sha(path, lines):
    data = Path(path).read_bytes()
    parts = data.splitlines(keepends=True)
    if len(parts) < lines:
        raise RuntimeError(f"log has fewer than {lines} lines")
    hasher = hashlib.sha256()
    for part in parts[:lines]:
        hasher.update(part)
    return hasher.hexdigest()


def replay(config, dataset, state, history_rows, order_rows, device):
    model, _, optimizer, _, objective = t52.build(config, device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    model.train()
    model_digest_before = t52.state_digest(model.state_dict())
    optimizer_digest_before = t52.state_digest(optimizer.state_dict())
    expected_model = t52.state_digest(state["model"])
    expected_optimizer = t52.state_digest(state["optimizer"])
    if model_digest_before != expected_model:
        raise RuntimeError("fresh-load model digest mismatch")
    if optimizer_digest_before != expected_optimizer:
        raise RuntimeError("fresh-load optimizer digest mismatch")
    order_checks = []
    for row, order in zip(history_rows, order_rows):
        blocks = [dataset.read_block(block_id) for block_id in row["block_ids"]]
        inputs, labels = t52.collate(blocks, device)
        if order["block_ids"] != row["block_ids"]:
            raise RuntimeError("order block mismatch")
        if order["labels"] != labels[1].detach().cpu().tolist():
            raise RuntimeError("order label mismatch")
        order_checks.append({"step": row["step"],
                             "block_ids": row["block_ids"],
                             "labels_equal": True})
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise FloatingPointError("nonfinite replay objective")
        output.total.backward()
        optimizer.step()
    return {
        "model_digest_before": model_digest_before,
        "optimizer_digest_before": optimizer_digest_before,
        "model_digest": t52.state_digest(model.state_dict()),
        "optimizer_digest": t52.state_digest(optimizer.state_dict()),
        "rng_digest": t52.rng_digest(snapshot_rng(device)),
        "order_checks": order_checks,
        "steps_replayed": len(history_rows),
        "final_step": state["step"] + len(history_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--checkpoint", default="checkpoint-9000000.pt")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_root = args.run_root
    run = load_json(run_root / "run.json")
    config = run["config"]
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    t56.set_reference_mode(False)
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    state = torch.load(run_root / args.checkpoint, map_location="cpu",
                       weights_only=True)
    final = torch.load(run_root / "checkpoint-final.pt", map_location="cpu",
                       weights_only=True)
    history = [json.loads(line) for line in
               (run_root / "history.jsonl").read_text().splitlines()]
    order = [json.loads(line) for line in
             (run_root / "order.jsonl").read_text().splitlines()]
    prefix_history = prefix_sha(run_root / "history.jsonl", state["history_count"])
    prefix_order = prefix_sha(run_root / "order.jsonl", state["order_count"])
    remaining = [row for row in history if row["step"] > state["step"]]
    remaining_order = [row for row in order if row["step"] > state["step"]]
    if len(remaining) != len(remaining_order):
        raise RuntimeError("history/order tail mismatch")
    state_first = torch.load(run_root / args.checkpoint, map_location="cpu",
                             weights_only=True)
    state_second = torch.load(run_root / args.checkpoint, map_location="cpu",
                              weights_only=True)
    first = replay(config, dataset, state_first, remaining, remaining_order,
                   args.device)
    second = replay(config, dataset, state_second, remaining, remaining_order,
                    args.device)
    final_model_digest = t52.state_digest(final["model"])
    final_optimizer_digest = t52.state_digest(final["optimizer"])
    model, _, _, _, _ = t52.build(config, args.device)
    model.load_state_dict(final["model"])
    final_parameter_digest = parameter_digest(model)
    del model
    result = {
        "schema": "splot-t0060-resume-diagnostic-v1",
        "phase": "actual_run_continuation",
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": hashlib.sha256(
            (run_root / args.checkpoint).read_bytes()).hexdigest(),
        "final_checkpoint_sha256": run["final_checkpoint_sha256"],
        "manifest_sha256": dataset.manifest_sha256,
        "config_sha256": run["config_sha256"],
        "checkpoint_step": state["step"],
        "checkpoint_content_tokens": state["content_tokens"],
        "final_step": final["step"],
        "final_content_tokens": final["content_tokens"],
        "prefix_history_sha256": prefix_history,
        "checkpoint_history_sha256": state["history_sha256"],
        "prefix_order_sha256": prefix_order,
        "checkpoint_order_sha256": state["order_sha256"],
        "prefix_history_equal": prefix_history == state["history_sha256"],
        "prefix_order_equal": prefix_order == state["order_sha256"],
        "history_rows_replayed": len(remaining),
        "replay_first": first,
        "replay_second": second,
        "reference_model_digest": final_model_digest,
        "reference_model_digest_run_json": run["model_digest"],
        "final_parameter_digest": final_parameter_digest,
        "parameter_digest_equal_run_json": final_parameter_digest == run["model_digest"],
        "reference_optimizer_digest": final_optimizer_digest,
        "model_equal_final": first["model_digest"] == final_model_digest,
        "optimizer_equal_final": first["optimizer_digest"] == final_optimizer_digest,
        "two_fresh_replays_equal": (
            first["model_digest"] == second["model_digest"]
            and first["optimizer_digest"] == second["optimizer_digest"]),
        "rng_equal_final": first["rng_digest"] == final["identity"]["rng_sha256"],
        "no_parameter_updates_outside_replay": True,
        "test_blocks_read": False,
    }
    result["passed"] = all(result[key] for key in (
        "prefix_history_equal", "prefix_order_equal", "model_equal_final",
        "optimizer_equal_final", "two_fresh_replays_equal", "rng_equal_final",
        "parameter_digest_equal_run_json"))
    write_json(Path(args.out) / "resume-diagnostic.json", result)
    print(json.dumps(result, indent=2)[:5000])
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
