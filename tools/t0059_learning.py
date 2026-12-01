"""T0059 conditional common-byte tokenizer learning on the eligible subset.

Three tokenizers (BPE16K, BPE32K, Unigram32K) see the same UTF-8 windows, same
order, same shared SPLOT Nano initialization and the same optimizer. Only the
vocabulary-dependent embedding/head differ. No test text is read.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import torch

import t0055_runner as base
from tokenizers import Tokenizer
from accounting import Shape, account
from experiment import train as train_original
from splot.moe import SparseFFN
from t0055_data import Window, build_blocks, sha_text, utf8_slice

ARMS = ("bpe16k", "bpe32k", "unigram32k")
PRIVATE = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0059/private")
TARGET_TRAIN_BYTES = 1_264_060
WINDOW_BYTES = 512
BATCH = 8
SEED = 42


def load_rows(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def make_windows(rows, tokenizers, *, target_bytes, split, max_per_doc=2):
    """Deterministic UTF-8 windows that fit every candidate T512."""
    windows = []
    total = 0
    rows = sorted(rows, key=lambda r: hashlib.sha256(r["doc_id"].encode()).hexdigest())
    for row in rows:
        if total >= target_bytes:
            break
        data = row["text"].encode("utf-8")
        offset = 0
        taken = 0
        while offset < len(data) and taken < max_per_doc and total < target_bytes:
            span = utf8_slice(data, offset, WINDOW_BYTES)
            if span is None:
                break
            start, end = span
            text = data[start:end].decode("utf-8")
            ok = True
            for tokenizer in tokenizers.values():
                if len(tokenizer.encode(text, add_special_tokens=False).ids) + 2 > 512:
                    ok = False
                    break
            if ok and len(text.encode()) >= 128:
                window = Window(row["doc_id"], f"{row['language']}|{row['domain']}",
                                split, start, end - start,
                                hashlib.sha256(data[start:end]).hexdigest(), text)
                windows.append(window)
                total += end - start
                taken += 1
            offset = end
    windows.sort(key=lambda w: (w.cell, w.doc_id, w.offset))
    return windows, total


def window_digest(windows):
    payload = [[w.doc_id, w.cell, w.split, w.offset, w.raw_bytes, w.sha256] for w in windows]
    return sha_text(json.dumps(payload, sort_keys=True))


def preflight_b8(name, windows, tokenizer, shared, root, device):
    config = base.load_config(base.VOCABS[name])
    model = base.candidate_model(config, shared, base.CANDIDATES.index(name), device)
    optimizer, _ = base.build_optimizer(model, config["training"])
    blocks = build_blocks(windows["train"], tokenizer)
    identity = {"schema": "splot-T0059-preflight-v1", "candidate": name,
                "seed": SEED, "batch": BATCH, "updates": 2,
                "window_sha256": window_digest(windows["train"])}
    out = root / f"preflight-{name}"
    if out.exists():
        shutil.rmtree(out)
    original = out / "original"
    resumed = out / "resumed"
    h1 = train_original(model, optimizer, blocks, base.objective_for(config), identity,
                        original, steps=2, batch_size=BATCH, seed=SEED, device=device,
                        checkpoint_interval=1, post_update_check=True)
    resumed.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original / "checkpoint.pt", resumed / "checkpoint.pt")
    h2 = train_original(model, optimizer, blocks, base.objective_for(config), identity,
                        resumed, steps=2, batch_size=BATCH, seed=SEED, device=device,
                        checkpoint_interval=1, post_update_check=True, resume=True)
    delta = abs(float(h1[1]["objective"]) - float(h2[1]["objective"]))
    del model, optimizer
    if device == "mps":
        torch.mps.empty_cache()
    return {"candidate": name, "exact": delta == 0.0, "abs_delta": delta,
            "original_objectives": [float(x["objective"]) for x in h1],
            "resumed_objectives": [float(x["objective"]) for x in h2],
            "batch": BATCH, "steps": 2}


class Instrumentation:
    def __init__(self):
        self.current = []
        self.steps = []
        self.grad_norms = []
        self.finite = True
        self.handles = []

    def attach(self, model, optimizer):
        def forward(module, inputs, output):
            if not isinstance(output, tuple) or len(output) != 2:
                return
            route = output[1]
            p = route.probabilities.float()
            entropy = -(p.clamp_min(1e-12).log() * p).sum(-1).mean()
            top1 = p.max(-1).values.mean()
            assignments = torch.bincount(route.selected.flatten(),
                                         minlength=p.shape[-1]).cpu().tolist()
            self.current.append({"entropy": float(entropy), "top1": float(top1),
                                 "assignments": assignments, "tokens": int(p.shape[0])})

        def step_pre(opt, args, kwargs):
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = math.sqrt(sum(float(g.float().norm()) ** 2 for g in grads)) if grads else 0.0
            finite = all(bool(torch.isfinite(g).all()) for g in grads)
            self.finite = self.finite and finite and math.isfinite(norm)
            self.grad_norms.append(norm)
            if self.current:
                ent = sum(x["entropy"] for x in self.current) / len(self.current)
                top = sum(x["top1"] for x in self.current) / len(self.current)
                assign = [sum(x["assignments"][i] for x in self.current)
                          for i in range(len(self.current[0]["assignments"]))]
                tokens = sum(x["tokens"] for x in self.current)
            else:
                ent = top = 0.0; assign = []; tokens = 0
            self.steps.append({"grad_norm": norm, "finite": finite,
                               "route_entropy": ent, "route_top1": top,
                               "assignments": assign, "route_tokens": tokens})
            self.current = []

        for module in model.modules():
            if isinstance(module, SparseFFN):
                self.handles.append(module.register_forward_hook(forward))
        original_step = optimizer.step

        def step(*args, **kwargs):
            step_pre(optimizer, args, kwargs)
            return original_step(*args, **kwargs)

        optimizer.step = step
        self.original_step = original_step
        self.optimizer = optimizer

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        if getattr(self, "optimizer", None) is not None:
            self.optimizer.step = self.original_step
            self.optimizer = None

    def summary(self):
        return {"steps": len(self.steps), "all_finite": self.finite,
                "grad_norm_mean": sum(self.grad_norms) / len(self.grad_norms) if self.grad_norms else None,
                "grad_norm_max": max(self.grad_norms) if self.grad_norms else None,
                "route_entropy_mean": sum(x["route_entropy"] for x in self.steps) / len(self.steps) if self.steps else None,
                "route_top1_mean": sum(x["route_top1"] for x in self.steps) / len(self.steps) if self.steps else None,
                "per_step": self.steps}


def actual_macs(blocks, vocab):
    config = json.loads((Path("experiments/configs/T0050/config-S-seed42.json")).read_text())
    shape = Shape(d=config["dense"]["width"], vocab=vocab,
                  q_heads=config["dense"]["q_heads"],
                  kv_heads=config["dense"]["kv_heads"],
                  head=config["dense"]["head_dim"], gdn_heads=6,
                  dense=config["dense"]["intermediate"],
                  expert=config["expert_intermediate"], experts=8, topk=2)
    observed = padded = 0
    for block in blocks:
        valid = max(1, int(sum(block["valid"])))
        observed += account(shape, loops=2, context=valid, readouts=1,
                            mtp=False, offsets=0)["base"]
        padded += account(shape, loops=2, context=512, readouts=1,
                          mtp=False, offsets=0)["base"]
    return {"observed_context_macs": observed, "padded_t512_macs": padded,
            "blocks": len(blocks), "method": "observed valid-token context per block; padded T512 also reported"}


def run(root: Path, device: str):
    root.mkdir(parents=True, exist_ok=True)
    tokenizers = {name: Tokenizer.from_file(str(root.parent / "tokenizer-study" / f"{name}.json"))
                  for name in ARMS}
    train_rows = list(load_rows(PRIVATE / "selected-train.jsonl"))
    val_rows = list(load_rows(PRIVATE / "selected-validation.jsonl"))
    train_windows, train_bytes = make_windows(train_rows, tokenizers,
                                              target_bytes=TARGET_TRAIN_BYTES,
                                              split="train")
    # Validation panel: 100k PL and 100k EN, all shared domains represented.
    val_pl = [r for r in val_rows if r["language"] == "pl"]
    val_en = [r for r in val_rows if r["language"] == "en"]
    vpl, _ = make_windows(val_pl, tokenizers, target_bytes=100_000, split="validation")
    ven, _ = make_windows(val_en, tokenizers, target_bytes=100_000, split="validation")
    validation = sorted(vpl + ven, key=lambda w: (w.cell, w.doc_id, w.offset))
    windows = {"train": train_windows, "validation": validation}
    if train_bytes < TARGET_TRAIN_BYTES:
        raise RuntimeError(f"insufficient common train bytes: {train_bytes}")
    updates = math.ceil(len(train_windows) / BATCH)
    prereg = {
        "schema": "splot-T0059-same-byte-preregistration-v1",
        "window_sha256": window_digest(train_windows),
        "validation_sha256": window_digest(validation),
        "train_windows": len(train_windows), "train_bytes": train_bytes,
        "validation_windows": len(validation),
        "validation_pl_bytes": sum(w.raw_bytes for w in vpl),
        "validation_en_bytes": sum(w.raw_bytes for w in ven),
        "validation_domains": sorted({w.cell.split("|")[1] for w in validation}),
        "batch": BATCH, "sequence": 512, "updates": updates, "seed": SEED,
        "arms": list(ARMS),
        "candidates": {name: {"artifact_sha256": hashlib.sha256((root.parent / "tokenizer-study" / f"{name}.json").read_bytes()).hexdigest(),
                              "vocab": tokenizers[name].get_vocab_size(),
                              "specials": {t: tokenizers[name].token_to_id(t) for t in base.SPECIAL_TOKENS}}
                      for name in ARMS},
        "model": "SPLOT Nano FP32 chunk64 R2 all opt-ins off",
        "exposure_requirement_bytes": TARGET_TRAIN_BYTES,
        "exposure_met": train_bytes >= TARGET_TRAIN_BYTES,
        "test": "sealed metadata only",
    }
    (root / "preregistration.json").write_text(json.dumps(prereg, indent=2, sort_keys=True) + "\n")
    base.CANDIDATES = ARMS
    base.UPDATES = updates
    base.BATCH = BATCH
    base.SEED = SEED
    shared, shared_ref = base.reference_shared(device)
    results = {}
    for name in ARMS:
        tokenizer = tokenizers[name]
        pre = preflight_b8(name, windows, tokenizer, shared, root, device)
        instrumentation = Instrumentation()
        original_train = base.train
        def wrapped_train(*args, **kwargs):
            model = args[0] if args else kwargs["model"]
            optimizer = args[1] if len(args) > 1 else kwargs["optimizer"]
            out = args[5] if len(args) > 5 else kwargs["out"]
            instrumentation.attach(model, optimizer)
            try:
                hist = original_train(*args, **kwargs)
            finally:
                instrumentation.detach()
            if str(out).endswith("/run"):
                (root / name / "instrumentation.json").write_text(
                    json.dumps(instrumentation.summary(), indent=2, sort_keys=True) + "\n")
            return hist
        base.train = wrapped_train
        started = time.perf_counter()
        result = base.run_candidate(name, windows, tokenizer, shared, shared_ref,
                                    root, device, prereg)
        wall = time.perf_counter() - started
        base.train = original_train
        blocks = build_blocks(train_windows, tokenizer)
        result["preflight_before"] = pre
        result["wall_seconds_including_validation_and_checkpoint"] = wall
        result["macs_actual"] = actual_macs(blocks, base.VOCABS[name])
        result["instrumentation_sha256"] = hashlib.sha256((root / name / "instrumentation.json").read_bytes()).hexdigest()
        result["instrumentation"] = json.loads((root / name / "instrumentation.json").read_text())["all_finite"]
        results[name] = result
        (root / name / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    (root / "learning.json").write_text(json.dumps({"schema": "splot-T0059-learning-v1",
                                                    "preregistration": prereg,
                                                    "candidates": results},
                                                   indent=2, sort_keys=True) + "\n")
    print(json.dumps({"train_bytes": train_bytes, "train_windows": len(train_windows),
                      "validation_windows": len(validation),
                      "arms": list(results)}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=PRIVATE / "learning")
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    run(a.out, a.device)
