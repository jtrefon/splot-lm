"""Shared tiny native-A2 R2 M0 fixtures for T0090 attempt-012.

The model and synthetic token fixtures are authored metadata only.  No corpus,
tokenizer backend, private artifact or accelerator path is used.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch

from optimizers import build_optimizer
from splot import DenseConfig, RecurrentConfig
from splot.conditional_memory import MemoryConfig, SparseRowAdamW
from splot.conditional_memory_opt import OptimizedCausalMemoryAddresser
from splot.m0_training import M0Trainer
from splot.splot_memory import SPLOTMemoryLM
from t0090_common import (batch_digest, model_digest, optimizer_digest,
                          rng_digest, sparse_state_bytes)
from t0091_common import make_bilingual_packed_batch


def tiny_config(sequence_length: int = 32, batch_size: int = 1,
                accumulation: int = 2) -> dict:
    return {
        "dense": {
            "vocab_size": 64, "width": 16, "layers": 8, "q_heads": 2,
            "kv_heads": 1, "head_dim": 8, "intermediate": 32,
            "rope_theta": 1000000, "eps": 1e-5, "init_std": 0.02,
        },
        "recurrence": {
            "prelude": 2, "core": 4, "coda": 2, "max_loops": 2,
            "default_loops": 2, "injection": "none",
            "injection_strength": 0.1, "residual_scale": "unscaled",
            "depth_embedding": False, "gdn_algorithm": "scan",
        },
        "expert_intermediate": 16,
        "training": {
            "mode": "A2", "loops": 2, "depth_weight": 0.25,
            "offset_weight": 0.25, "balance_weight": 0.01,
            "sequence_length": sequence_length, "batch_size": batch_size,
            "accumulation": accumulation, "lr": 0.003,
            "weight_decay": 0.0, "seed": 0, "memory_lr": 0.02,
            "optimizer": {"name": "muon", "muon": {"lr": 0.003},
                          "adamw": {"lr": 0.003}},
        },
        "memory": {
            "enabled": True, "d": 16, "orders": [2, 3], "heads": 4,
            "rows": 64, "row_dim": 8, "init_std": 0.02, "seed": 0,
            "vocab_size": 64, "special_ids": [0, 1, 2, 3, 4, 5, 6, 7],
            "bos_id": 1, "eos_id": 2, "allow_bos_sentinel": True,
            "strict_handles": True,
        },
    }


def memory_config(config: dict) -> MemoryConfig:
    value = dict(config["memory"])
    value.pop("enabled", None)
    value["orders"] = tuple(value["orders"])
    value["special_ids"] = tuple(value["special_ids"])
    return MemoryConfig(**value)


def _config_objects(config: dict):
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    return dense, recurrence


def build_tiny_model(config: dict, *, seed: int = 0,
                     capacity: int | None = None) -> SPLOTMemoryLM:
    """Build the actual tiny M0 model; ``capacity=None`` keeps the reference."""
    torch.manual_seed(seed)
    random.seed(seed)
    _, recurrence = _config_objects(config)
    addresser = None
    if capacity is not None:
        addresser = OptimizedCausalMemoryAddresser(
            memory_config(config), capacity)
    model = SPLOTMemoryLM(
        recurrence, expert_intermediate=config["expert_intermediate"],
        memory_config=memory_config(config), addresser=addresser)
    return model


def build_optimizers(model: SPLOTMemoryLM, config: dict):
    base, policy = build_optimizer(model, config["training"])
    sparse = SparseRowAdamW(
        model.memory.table,
        lr=config["training"].get("memory_lr", 0.003),
        betas=tuple(config["training"].get("memory_betas", (0.9, 0.999))),
        eps=config["training"].get("memory_eps", 1e-8),
        weight_decay=config["training"].get("memory_weight_decay", 0.0))
    return base, sparse, policy


def build_trainer(model: SPLOTMemoryLM, base, sparse, config: dict) -> M0Trainer:
    training = config["training"]
    return M0Trainer(
        model, base, sparse, mode=training["mode"],
        loops=training["loops"], depth_weight=training["depth_weight"],
        offset_weight=training["offset_weight"],
        balance_weight=training["balance_weight"],
        accumulation=training["accumulation"], base_clip=1.0)


def make_microbatches(config: dict, *, step: int, seed: int,
                      accumulation: int | None = None,
                      length: int | None = None,
                      batch: int | None = None):
    accumulation = (config["training"]["accumulation"]
                    if accumulation is None else accumulation)
    length = (config["training"]["sequence_length"]
              if length is None else length)
    batch = config["training"]["batch_size"] if batch is None else batch
    values = []
    for index in range(accumulation):
        inputs, labels = make_bilingual_packed_batch(
            length, batch, vocab=config["dense"]["vocab_size"],
            seed=seed * 100003 + step * 1009 + index)
        values.append((inputs, labels))
    return values


def schedule_identity(config: dict, seed: int) -> dict:
    return {
        "name": "t0090-012-tiny-authored",
        "fixture": "bilingual-v1",
        "seed": int(seed),
        "length": int(config["training"]["sequence_length"]),
        "batch": int(config["training"]["batch_size"]),
        "order": "step-major",
    }


def summarize(model: SPLOTMemoryLM, base, sparse, losses, step: int,
              policy: dict, config: dict) -> dict:
    memory = model.memory
    return {
        "step": step,
        "losses": losses,
        "model_digest": model_digest(model),
        "optimizer_digest": optimizer_digest(base),
        "sparse_optimizer_digest": optimizer_digest(sparse),
        "rng_digest": rng_digest(),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "memory_config_id": model.memory_addresser.config_id,
        "memory_stats": model.memory_stats(),
        "address_cache": model.address_cache_stats(),
        "optimizer_policy": policy,
        "sparse_optimizer_inventory": sparse_state_bytes(sparse),
        "config": config,
    }


def run_steps(model: SPLOTMemoryLM, base, sparse, trainer: M0Trainer,
              config: dict, *, start: int, end: int, seed: int):
    accumulation = config["training"]["accumulation"]
    losses = []
    for step in range(start, end):
        batches = make_microbatches(config, step=step, seed=seed,
                                    accumulation=accumulation)
        digest = batch_digest(
            tuple(batch[0] for batch in batches),
            {key: torch.cat([batch[1][key] for batch in batches], dim=1)
             for key in batches[0][1]})
        result = trainer.step(batches)
        losses.append({
            "step": step,
            "loss": float(result.loss),
            "final_ntp": float(result.final_ntp),
            "offset2": float(result.offset2),
            "balance": float(result.balance),
            "selected_rows": int(result.selected_rows),
            "zero_rows": int(result.zero_rows),
            "table_update_norm": float(result.table_update_norm),
            "data_digest": digest,
            "memory_stats": model.memory_stats(),
            "address_cache": model.address_cache_stats(),
        })
    return losses


def write_json(path: str | Path, value) -> None:
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def load_json(path: str | Path):
    import json
    return json.loads(Path(path).read_text())
