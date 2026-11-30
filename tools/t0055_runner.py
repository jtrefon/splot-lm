"""T0055 isolated same-byte tokenizer learning runner on Apple MPS.

Five train-only tokenizer candidates are compared on identical raw-byte
windows, document order, model backbone initialization, optimizer, seed and
update budget.  Only the vocabulary-dependent embedding/head differs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
import torch.nn.functional as F

from accounting import Shape, account
from experiment import parameter_digest, seed_all, train
from optimizers import build_optimizer
from pilot_stream_corpus import SPECIAL_TOKENS
from splot import DenseConfig, RecurrentConfig, SPLOTLM, training_objective
from t0055_data import (EOS, SEQUENCE, build_blocks, sha, sha_text,
                        tokenizer_fingerprint)

CANDIDATES = ("bpe8k", "bpe16k", "bpe32k", "unigram16k", "unigram32k")
VOCABS = {"bpe8k": 8192, "bpe16k": 16384, "bpe32k": 32768,
          "unigram16k": 16384, "unigram32k": 32768}
UPDATES = 256
BATCH = 1
SEED = 42
CONFIG = Path("experiments/configs/T0050/config-S-seed42.json")


def load_config(vocab: int) -> dict:
    config = json.loads(CONFIG.read_text())
    config["dense"]["vocab_size"] = vocab
    config["training"]["batch_size"] = BATCH
    config["training"]["checkpoint_interval"] = 64
    return config


def build_model(config: dict, device: str) -> SPLOTLM:
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    return SPLOTLM(recurrence, expert_intermediate=config["expert_intermediate"]).to(device)


def shared_digest(model: SPLOTLM) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name == "embedding.weight":
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def reference_shared(device: str) -> tuple[dict, str]:
    seed_all(SEED)
    model = build_model(load_config(16384), device)
    shared = {name: value.detach().cpu().clone()
              for name, value in model.state_dict().items()
              if name != "embedding.weight"}
    digest = shared_digest(model)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return shared, digest


def candidate_model(config: dict, shared: dict, index: int, device: str) -> SPLOTLM:
    seed_all(SEED + index)
    model = build_model(config, device)
    state = model.state_dict()
    for name, value in shared.items():
        state[name].copy_(value)
    with torch.random.fork_rng():
        torch.manual_seed(SEED + index)
        torch.nn.init.normal_(model.embedding.weight, mean=0.0,
                              std=config["dense"]["init_std"])
    return model


def collate_blocks(blocks: list[dict], indices: list[int], device: str):
    rows = [blocks[index] for index in indices]
    inputs = tuple(torch.tensor([row[key] for row in rows], dtype=torch.long,
                                device=device)
                   for key in ("input_ids", "document_ids", "position_ids"))
    valid = torch.tensor([row["valid"] for row in rows], dtype=torch.bool,
                         device=device)
    labels = {key: torch.tensor([row["labels"][key] for row in rows],
                                dtype=torch.long, device=device)
              for key in (1, 2)}
    return (*inputs, valid), labels


def sync(device: str) -> None:
    if torch.device(device).type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def evaluate_bpb(model: SPLOTLM, blocks: list[dict], device: str,
                 loops: int = 2) -> dict:
    model.eval()
    by_cell = {}
    total_nll = total_content = total_eos_nll = total_eos = 0
    total_bytes = 0
    for block in blocks:
        inputs, labels = collate_blocks([block], [0], device)
        logits = model(*inputs, loops=loops).logits[loops]
        flat_logits = logits.float().reshape(-1, logits.shape[-1])
        flat_labels = labels[1].reshape(-1)
        losses = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100,
                                 reduction="none")
        mask = flat_labels.ne(-100)
        eos_mask = flat_labels.eq(EOS)
        content_mask = mask & ~eos_mask
        cell = block["window"].cell
        row = by_cell.setdefault(cell, {"content_nll": 0.0, "content_labels": 0,
                                        "eos_nll": 0.0, "eos_labels": 0,
                                        "raw_bytes": 0})
        row["content_nll"] += float(losses[content_mask].sum())
        row["content_labels"] += int(content_mask.sum())
        row["eos_nll"] += float(losses[eos_mask].sum())
        row["eos_labels"] += int(eos_mask.sum())
        row["raw_bytes"] += block["window"].raw_bytes
        total_nll += float(losses[content_mask].sum())
        total_content += int(content_mask.sum())
        total_eos_nll += float(losses[eos_mask].sum())
        total_eos += int(eos_mask.sum())
        total_bytes += block["window"].raw_bytes
    for row in by_cell.values():
        row["bpb"] = (row["content_nll"] / math.log(2) / row["raw_bytes"]
                      if row["raw_bytes"] else None)
        row["eos_bits"] = (row["eos_nll"] / math.log(2) / row["eos_labels"]
                           if row["eos_labels"] else None)
    return {
        "content_nll": total_nll, "content_labels": total_content,
        "eos_nll": total_eos_nll, "eos_labels": total_eos,
        "raw_bytes": total_bytes,
        "bpb": total_nll / math.log(2) / total_bytes if total_bytes else None,
        "eos_bits": total_eos_nll / math.log(2) / total_eos if total_eos else None,
        "by_cell": dict(sorted(by_cell.items())),
    }


def objective_for(config: dict):
    training = config["training"]
    return lambda model, inputs, labels: training_objective(
        model, inputs, labels, mode=training["mode"], loops=training["loops"],
        depth_weight=training["depth_weight"],
        offset_weight=training["offset_weight"],
        balance_weight=training["balance_weight"])


def preflight(model, optimizer, blocks, objective, identity, out: Path,
              device: str) -> dict:
    """Two-step run, checkpoint, resume and compare the resumed step."""
    original = out / "original"
    resumed = out / "resumed"
    if original.exists() or resumed.exists():
        raise FileExistsError("preflight directories must be new")
    history = train(model, optimizer, blocks, objective, identity, original,
                    steps=2, batch_size=1, seed=SEED, device=device,
                    checkpoint_interval=1, post_update_check=True)
    step2 = history[1]
    resumed_history = train(model, optimizer, blocks, objective, identity, resumed,
                            steps=1, batch_size=1, seed=SEED, device=device,
                            checkpoint_interval=1, post_update_check=True)
    import shutil
    shutil.copyfile(original / "checkpoint.pt", resumed / "checkpoint.pt")
    resumed_history = train(model, optimizer, blocks, objective, identity, resumed,
                            steps=2, batch_size=1, seed=SEED, device=device,
                            checkpoint_interval=1, post_update_check=True, resume=True)
    delta = abs(float(resumed_history[1]["objective"]) - float(step2["objective"]))
    return {"step2_objective_original": float(step2["objective"]),
            "step2_objective_resumed": float(resumed_history[1]["objective"]),
            "abs_delta": delta,
            "exact": delta == 0.0,
            "original_history": [float(row["objective"]) for row in history],
            "resumed_history": [float(row["objective"]) for row in resumed_history]}


def run_candidate(name: str, windows: dict, tokenizer, shared: dict,
                  shared_ref: str, out_root: Path, device: str,
                  preregistration: dict) -> dict:
    config = load_config(VOCABS[name])
    model = candidate_model(config, shared, CANDIDATES.index(name), device)
    initial_shared = shared_digest(model)
    optimizer, optimizer_info = build_optimizer(model, config["training"])
    train_blocks = build_blocks(windows["train"], tokenizer)
    val_blocks = build_blocks(windows["validation"], tokenizer)
    objective = objective_for(config)
    identity = {
        "schema": "splot-T0055-arm-v1", "candidate": name,
        "vocab": VOCABS[name], "seed": SEED, "updates": UPDATES,
        "batch": BATCH, "sequence": SEQUENCE,
        "preregistration_sha256": sha_text(json.dumps(preregistration, sort_keys=True)),
        "window_sha256": preregistration["window_sha256"],
        "tokenizer_sha256": preregistration["candidates"][name]["artifact_sha256"],
    }
    out = out_root / name
    if out.exists():
        raise FileExistsError(f"arm output exists: {out}")
    out.mkdir(parents=True)
    before = evaluate_bpb(model, val_blocks, device)
    if device == "mps" and hasattr(torch.mps, "reset_peak_memory_stats"):
        torch.mps.reset_peak_memory_stats()
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    started = time.perf_counter()
    history = train(model, optimizer, train_blocks, objective, identity, out / "run",
                    steps=UPDATES, batch_size=BATCH, seed=SEED, device=device,
                    checkpoint_interval=64, post_update_check=True)
    sync(device)
    elapsed = time.perf_counter() - started
    after = evaluate_bpb(model, val_blocks, device)
    preflight_result = preflight(model, optimizer, train_blocks[:2], objective,
                                 {**identity, "preflight": True}, out / "preflight",
                                 device)
    checkpoint = out / "run/checkpoint.pt"
    shape = Shape(d=config["dense"]["width"], vocab=VOCABS[name],
                  q_heads=config["dense"]["q_heads"],
                  kv_heads=config["dense"]["kv_heads"],
                  head=config["dense"]["head_dim"], gdn_heads=6,
                  dense=config["dense"]["intermediate"],
                  expert=config["expert_intermediate"], experts=8, topk=2)
    result = {
        "schema": "splot-T0055-arm-v1", "candidate": name,
        "vocab": VOCABS[name], "device": device, "seed": SEED,
        "updates": UPDATES, "batch": BATCH, "sequence": SEQUENCE,
        "train_windows": len(windows["train"]),
        "validation_windows": len(windows["validation"]),
        "train_raw_bytes": sum(w.raw_bytes for w in windows["train"]),
        "validation_raw_bytes": sum(w.raw_bytes for w in windows["validation"]),
        "train_labels": sum(sum(1 for x in b["labels"][1] if x != -100) for b in train_blocks),
        "validation_labels": sum(sum(1 for x in b["labels"][1] if x != -100) for b in val_blocks),
        "parameters": sum(p.numel() for p in model.parameters()),
        "embedding_params": VOCABS[name] * config["dense"]["width"],
        "head_params": VOCABS[name] * config["dense"]["width"],
        "shared_digest_initial": initial_shared,
        "shared_digest_final": shared_digest(model),
        "shared_reference_digest": shared_ref,
        "shared_identical_initial": initial_shared == shared_ref,
        "model_digest": parameter_digest(model),
        "optimizer": optimizer_info,
        "macs": account(shape, loops=config["training"]["loops"],
                        context=SEQUENCE, readouts=1, mtp=False, offsets=0),
        "before": before, "after": after,
        "delta_bpb": (before["bpb"] - after["bpb"]) if before["bpb"] is not None else None,
        "history": {
            "first_objective": float(history[0]["objective"]),
            "last_objective": float(history[-1]["objective"]),
            "mean_step_seconds": sum(row["step_seconds"] for row in history) / len(history),
            "total_step_seconds": sum(row["step_seconds"] for row in history),
            "mean_ntp_labels": sum(row["ntp_labels"] for row in history) / len(history),
            "peak_mps_allocated_bytes": max((row.get("mps_allocated_bytes") or 0) for row in history),
            "peak_mps_driver_bytes": max((row.get("mps_driver_allocated_bytes") or 0) for row in history),
        },
        "preflight": preflight_result,
        "checkpoint_sha256": sha(checkpoint.read_bytes()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "elapsed_seconds": elapsed,
        "throughput_raw_bytes_per_second": (sum(w.raw_bytes for w in windows["train"]) / elapsed
                                            if elapsed else None),
        "test_used": False,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    del model, optimizer
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return result


def main():
    global UPDATES
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--tokenizers", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    UPDATES = args.updates
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available")
    from t0055_data import verify_t0053, build_windows
    verified = verify_t0053(args.private)
    if verified["report"]["status"] != "passed":
        (args.out).mkdir(parents=True, exist_ok=True)
        (args.out / "eligibility.json").write_text(
            json.dumps(verified["report"], indent=2, sort_keys=True) + "\n")
        raise SystemExit("eligibility blocked")
    tokenizers = {name: Tokenizer.from_file(str(args.tokenizers / f"{name}.json"))
                  for name in args.candidates.split(",")}
    windows, window_report = build_windows(verified["records"], tokenizers)
    prereg = {
        "schema": "splot-T0055-preregistration-v1",
        "candidates": {name: {"artifact_sha256": sha((args.tokenizers / f"{name}.json").read_bytes()),
                              "vocab": VOCABS[name],
                              **tokenizer_fingerprint(tokenizer)}
                       for name, tokenizer in tokenizers.items()},
        "windows": window_report,
        "window_sha256": sha_text(json.dumps({
            split: [(w.doc_id, w.cell, w.offset, w.raw_bytes, w.sha256)
                    for w in rows]
            for split, rows in windows.items()}, sort_keys=True)),
        "updates": UPDATES, "batch": BATCH, "sequence": SEQUENCE,
        "seed": SEED, "config": str(CONFIG),
        "objective": "A0 loops=2, depth=0, offset=0, balance=0.01",
        "optimizer": "config-S Muon/AdamW", "precision": "fp32",
        "validation": "T0053 validation only; sealed test metadata only",
        "bpb": "content NLL / ln2 / exact UTF-8 content bytes; EOS separate",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "preregistration.json").write_text(
        json.dumps(prereg, indent=2, sort_keys=True) + "\n")
    (args.out / "eligibility.json").write_text(
        json.dumps(verified["report"], indent=2, sort_keys=True) + "\n")
    shared, shared_ref = reference_shared(args.device)
    results = {}
    for name in args.candidates.split(","):
        print(json.dumps({"starting": name, "updates": UPDATES}), flush=True)
        results[name] = run_candidate(name, windows, tokenizers[name], shared,
                                      shared_ref, args.out, args.device, prereg)
        print(json.dumps({"candidate": name,
                          "before_bpb": results[name]["before"]["bpb"],
                          "after_bpb": results[name]["after"]["bpb"],
                          "delta_bpb": results[name]["delta_bpb"],
                          "mean_step_seconds": results[name]["history"]["mean_step_seconds"],
                          "preflight_exact": results[name]["preflight"]["exact"]},
                         indent=1), flush=True)
    (args.out / "learning.json").write_text(
        json.dumps({"schema": "splot-T0055-learning-v1", "candidates": results,
                    "preregistration": prereg},
                   indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
