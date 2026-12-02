"""T0078 full-model exact attention inference and training-cost benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import t0073_common as t73
import t0073_eval as t73e
import corpus_bridge_v4 as bridge
from experiment import seed_all
from splot.attention_backend import attach_attention_backend
from splot.dense import segments
from splot.fast_decode import DeviceRunner, decode_d0

EXPECTED_CKPT = "8c02939e12fbf79fb06d96701c761b91dec4e9205a9b2586f19ca186cbdf98df"


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False) + "\n")
    tmp.replace(path)


def sha_tokens(tokens):
    return hashlib.sha256(json.dumps(list(tokens), separators=(",", ":")).encode()).hexdigest()


def prompt_tokens(dataset, row):
    block = dataset.read_block(row["block_id"])
    inputs, _ = t52.collate([block], "cpu")
    plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
    runs = sorted(((len(ix), ix) for ix, _ in plans[0]), reverse=True)
    tokens = [block["input_ids"][i] for i in runs[0][1]][:512]
    digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    if digest != row["token_sha256"]:
        raise RuntimeError("prompt hash mismatch")
    return tokens


def timed(fn, device):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize(device)
    return time.perf_counter() - start, value


def close(a, b, atol=1e-5, rtol=1e-5):
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(close(x, y, atol, rtol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a) == set(b) and all(close(a[k], b[k], atol, rtol) for k in a)
    if a is None or b is None:
        return a is b
    return a == b


def cache_close(a, b):
    return (a is not None and b is not None and a.rows == b.rows
            and a.loops == b.loops and a.readouts == b.readouts
            and a.algorithm == b.algorithm and close(a.states, b.states))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("benchmark output must be empty")
    if hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest() != EXPECTED_CKPT:
        raise RuntimeError("checkpoint hash mismatch")
    config = t73.strict_load(args.config)
    prompts = t73.strict_load(args.prompts)
    panel = t73.strict_load(args.panel)
    plan = t73.strict_load(args.plan)["plan"]
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    t50.configure_cuda()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(args.device)

    def stage(phase, **extra):
        if args.stage is not None:
            value = {"updated_monotonic": time.monotonic(), "phase": phase}
            value.update(extra)
            t73.write_json(args.stage, value)

    def build():
        seed_all(config["training"]["seed"])
        model, family, _ = t50.build_model(config, args.device)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()
        return model, family

    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()
    stage("models")
    ref, family = build()
    cand, _ = build()
    attach_attention_backend(cand, backend="tiled")
    rows = prompts["old_prompts"] + prompts["new_prompts"]
    data = {row["block_id"]: prompt_tokens(dataset, row) for row in rows}
    # Separate untimed warmup.
    warm = data[rows[0]["block_id"]][:128]
    for system in (ref, cand):
        runner = DeviceRunner(system, loops=2, readouts=(2,))
        runner.advance(None, warm)
    torch.cuda.synchronize(args.device)
    runs = []
    stage("inference")
    for repeat in range(args.repeats):
        order = (("reference", ref), ("candidate", cand)) if repeat % 2 == 0 \
            else (("candidate", cand), ("reference", ref))
        for row in rows:
            tokens = data[row["block_id"]]
            for context, continuation in ((128, 32), (384, 64)):
                prompt = tokens[:context]
                natural = tokens[context:context + continuation]
                for name, system in order:
                    runner = DeviceRunner(system, loops=2, readouts=(2,))
                    prefill_s, prefix = timed(
                        lambda: runner.advance(None, prompt), args.device)
                    forced = []
                    state = prefix
                    forced_s, _ = timed(lambda: _forced(runner, state, natural,
                                                         forced, args.device),
                                        args.device)
                    greedy_s, decoded = timed(
                        lambda: decode_d0(runner, prompt, args.generate,
                                          prefix=prefix), args.device)
                    stage("inference", repeat=repeat, prompt_id=row["block_id"],
                          context=context, system=name)
                    runs.append({
                        "repeat": repeat, "system": name,
                        "prompt_id": row["block_id"],
                        "family_id": row["group_id"],
                        "context": context, "continuation": continuation,
                        "prefill_seconds": prefill_s,
                        "forced_seconds": forced_s,
                        "greedy_seconds": greedy_s,
                        "total_seconds": prefill_s + forced_s + greedy_s,
                        "prefill_logits_sha256": sha_tokens(
                            prefix.next_logits.detach().cpu().tolist()),
                        "greedy_tokens": list(decoded.tokens),
                        "greedy_sha256": sha_tokens(decoded.tokens),
                        "forced_tokens": list(forced),
                        "forced_sha256": sha_tokens(forced),
                        "cache_rows": [list(r) for r in
                                       [(x.document, x.length) for x in prefix.cache.rows]],
                    })
    # Long natural 512 and synthetic 2048/4096 prefills.
    stage("long_context")
    long_rows = []
    for row in rows[:8]:
        tokens = data[row["block_id"]][:512]
        for name, system in (("reference", ref), ("candidate", cand)):
            runner = DeviceRunner(system, loops=2, readouts=(2,))
            seconds, prefix = timed(lambda: runner.advance(None, tokens), args.device)
            stage("long_context", kind="natural512", system=name)
            long_rows.append({"kind": "natural512", "system": name,
                              "prompt_id": row["block_id"],
                              "seconds": seconds,
                              "logits_sha256": sha_tokens(
                                  prefix.next_logits.detach().cpu().tolist()),
                              "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device)})
    for context in (2048, 4096):
        tokens = (data[rows[0]["block_id"]] * 8)[:context]
        for name, system in (("reference", ref), ("candidate", cand)):
            runner = DeviceRunner(system, loops=2, readouts=(2,))
            torch.cuda.reset_peak_memory_stats(args.device)
            seconds, prefix = timed(lambda: runner.advance(None, tokens), args.device)
            stage("long_context", kind=f"synthetic{context}", system=name)
            long_rows.append({"kind": f"synthetic{context}", "system": name,
                              "context": context, "seconds": seconds,
                              "logits_sha256": sha_tokens(
                                  prefix.next_logits.detach().cpu().tolist()),
                              "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                              "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)})
    # Exactness over the full timed set.
    grouped = defaultdict(dict)
    for row in runs:
        grouped[(row["prompt_id"], row["context"], row["repeat"])][row["system"]] = row
    exact_failures = 0
    max_prefill_sha_mismatch = 0
    for key, value in grouped.items():
        a, b = value.get("reference"), value.get("candidate")
        if a is None or b is None:
            exact_failures += 1
            continue
        if (a["greedy_tokens"] != b["greedy_tokens"]
                or a["forced_tokens"] != b["forced_tokens"]
                or a["prefill_logits_sha256"] != b["prefill_logits_sha256"]):
            exact_failures += 1
    # Panel metrics, reference and candidate.
    stage("panel")
    panel_ref = t73e.panel_metrics(ref, dataset, panel, config, args.device)
    panel_cand = t73e.panel_metrics(cand, dataset, panel, config, args.device)
    # Training-step cost, one model at a time (B1/T512 and B8/T512).
    stage("training_step")
    block_ids = plan[0]["block_ids"]
    train_rows = []
    for count in (1, 8):
        ids = block_ids[:count]
        blocks = [dataset.read_block(i) for i in ids]
        inputs, labels = t52.collate(blocks, args.device)
        for name, system in (("reference", ref), ("candidate", cand)):
            system.train()
            optimizer, _ = t52.build_optimizer(system, config["training"])
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(args.device)
            started = time.perf_counter()
            output = t50.objective_for(config)(system, inputs, labels)
            output.total.backward()
            torch.cuda.synchronize(args.device)
            seconds = time.perf_counter() - started
            stage("training_step", system=name, batch=count)
            train_rows.append({"system": name, "batch": count,
                               "seconds": seconds,
                               "loss": float(output.total.detach()),
                               "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                               "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)})
            optimizer.zero_grad(set_to_none=True)
            system.eval()
    # Aggregate medians.
    def med(values):
        return statistics.median(values) if values else None
    summary = {}
    for context in (128, 384):
        for system in ("reference", "candidate"):
            rows_s = [r for r in runs if r["context"] == context and r["system"] == system]
            summary[f"{system}-{context}"] = {
                "prefill_ms": 1e3 * med([r["prefill_seconds"] for r in rows_s]),
                "greedy_ms": 1e3 * med([r["greedy_seconds"] for r in rows_s]),
                "total_ms": 1e3 * med([r["total_seconds"] for r in rows_s]),
                "greedy_tokens_sha": len({r["greedy_sha256"] for r in rows_s}),
            }
    result = {"schema": "splot-t0078-benchmark-v1",
              "checkpoint_sha256": EXPECTED_CKPT,
              "config_sha256": t73.canonical_sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "panel_raw_sha256": t73.raw_sha(args.panel),
              "prompt_file_sha256": t73.raw_sha(args.prompts),
              "family": family,
              "runs": runs, "long_context": long_rows,
              "summary": summary,
              "exact_failures": exact_failures,
              "exact_passed": exact_failures == 0,
              "panel": {"reference": panel_ref, "candidate": panel_cand,
                        "ntp_bpb_equal": panel_ref["ntp"]["content_bpb"] == panel_cand["ntp"]["content_bpb"],
                        "offset2_equal": close(panel_ref["offset2"], panel_cand["offset2"])},
              "training_step": train_rows,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
              "test_blocks_read": False}
    if heartbeat is not None:
        heartbeat.stop()
    stage("done")
    write(out / "benchmark.json", result)
    print(json.dumps({k: result[k] for k in
                      ("summary", "exact_failures", "exact_passed", "panel",
                       "training_step", "peak_cuda_allocated_bytes",
                       "peak_cuda_reserved_bytes")}, indent=2, default=str))
    if exact_failures:
        raise SystemExit(1)


def _forced(runner, state, tokens, output, device):
    for token in tokens:
        state = runner.advance(state, [int(token)])
        output.append(int(state.next_logits.argmax()))
    return output


if __name__ == "__main__":
    main()
