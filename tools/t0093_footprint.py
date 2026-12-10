#!/usr/bin/env python3
"""T0093 whole-process footprint attribution worker.

One supervised process measures the actual SPLOT Nano R2 phases for a single
length: process import, model construction, state digest, CPU/MPS migration,
allocator/kernel warmup, runner build, token materialisation, prefill chunks and
decode.  It records RSS, the ``footprint``/``top`` phys_footprint metric used by
the host memguard, MPS current/driver bytes, KV code/scale/metadata bytes and
the actual cache/tile counters.  It is an evidence tool, not a capacity claim.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot import DenseConfig, RecurrentConfig  # noqa: E402
from splot.long_context import LongContextRunner  # noqa: E402
from splot.sparse import SPLOTLM  # noqa: E402
from t0093_low_footprint import (install_bounded_gdn_conv,  # noqa: E402
                                 split_embedding_)
from t0093_progress import ProgressWriter  # noqa: E402

CONFIG = "configs/experiments/splot-nano-v16384-fp32-chunk64.json"
GIB = 1024 ** 3


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _footprint_mb():
    try:
        out = subprocess.check_output(
            ["/usr/bin/footprint", str(os.getpid())], text=True,
            timeout=8, stderr=subprocess.DEVNULL)
        match = re.search(
            r"Footprint:\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMG]B?|B)\b", out)
        if not match:
            return None
        return float(match.group(1)) * {
            "B": 1 / 1024 ** 2, "KB": 1 / 1024, "MB": 1, "GB": 1024,
            "K": 1 / 1024, "M": 1, "G": 1024}[match.group(2)]
    except Exception:
        return None


def _rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value) if sys.platform == "darwin" else int(value) * 1024


def _live_rss():
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, timeout=1,
                             check=True).stdout
        return int(out.strip()) * 1024
    except Exception:
        return None


def _mps_memory():
    if not torch.backends.mps.is_available():
        return None, None
    return (int(torch.mps.current_allocated_memory()),
            int(torch.mps.driver_allocated_memory()))


def _state_digest(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_model(device, split_embedding=False):
    config = json.loads((ROOT / CONFIG).read_text())
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    torch.manual_seed(42)
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"])
    model.eval()
    digest = _state_digest(model)
    split_info = None
    if split_embedding:
        split_info = split_embedding_(model)
    return model, config, digest, split_info


def _tokens(length, vocab, seed=7):
    padded = ((length + 63) // 64) * 64
    generator = torch.Generator().manual_seed(seed)
    base = torch.randint(8, vocab, (1, 64), generator=generator)
    random = torch.randint(8, vocab, (1, padded), generator=generator)
    blocks = random.view(1, -1, 64)
    blocks[:, ::3, :] = base
    return blocks.view(1, -1)[:, :length]


def _token_digest(ids):
    return hashlib.sha256(
        ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or uuid.uuid4().hex
    writer = ProgressWriter(args.progress, run_id)
    samples = []

    def snap(tag, **extra):
        current, driver = _mps_memory()
        sample = {
            "tag": tag,
            "t": round(time.monotonic() - started, 3),
            "footprint_mb": _footprint_mb(),
            "rss_bytes": _rss_bytes(),
            "rss_live_bytes": _live_rss(),
            "mps_current_bytes": current,
            "mps_driver_bytes": driver,
        }
        sample.update(extra)
        samples.append(sample)
        writer.write(tag, len(samples), max(1, len(samples)),
                     footprint_mb=sample["footprint_mb"],
                     rss_bytes=sample["rss_bytes"],
                     mps_current=current, mps_driver=driver,
                     cache_bytes=extra.get("cache_bytes"),
                     counters=extra.get("counters"))
        return sample

    started = time.monotonic()
    snap("process-start")
    if args.device == "mps":
        fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
        if fallback != "0":
            raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            raise RuntimeError("MPS unavailable")
        recommended = int(torch.mps.recommended_max_memory())
        if args.mps_fraction is not None:
            fraction = args.mps_fraction
        elif args.mps_cap_gb:
            fraction = args.mps_cap_gb * GIB / recommended
        else:
            raise RuntimeError("an explicit MPS fraction or cap is required")
        if not 0 < fraction < 1:
            raise ValueError("invalid MPS fraction")
        torch.mps.set_per_process_memory_fraction(fraction)
        mps_cap_bytes = int(fraction * recommended)
    else:
        recommended = fraction = mps_cap_bytes = None
    if args.moe_dispatch == "dense":
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
    else:
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
    os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)
    if args.bounded_gdn_conv:
        install_bounded_gdn_conv()
    model, config, digest, split_info = _build_model(
        args.device, split_embedding=args.split_embedding)
    snap("model-cpu", model_parameter_bytes=sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()))
    snap("state-digest")
    model.to(args.device)
    snap("model-device")
    if args.device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
        snap("allocator-empty")
    if args.warmup:
        warm_ids = _tokens(min(args.warmup, args.length), config["dense"]["vocab_size"],
                           seed=args.seed).to(args.device)
        warm_runner = LongContextRunner(
            model, dtype=args.dtype, page_size=args.page_size,
            query_tile=args.query_tile, key_tile=args.key_tile,
            device=args.device, capacity=warm_ids.shape[1] + 8,
            group_size=args.group_size, scale_dtype=args.scale_dtype,
            k_dtype=args.k_dtype, v_dtype=args.v_dtype,
            implicit_positions=args.implicit_positions,
            inplace_softmax=args.inplace_softmax)
        with torch.inference_mode():
            warm_runner.prefill(
                warm_ids, torch.zeros_like(warm_ids),
                torch.arange(warm_ids.shape[1], device=args.device)[None, :],
                torch.ones_like(warm_ids, dtype=torch.bool),
                chunk_size=args.chunk_size, project_all=True)
            if args.device == "mps":
                torch.mps.synchronize()
        snap("warmup-done", cache_bytes=warm_runner.cache_bytes(),
             counters=dict(warm_runner.counters))
        del warm_runner, warm_ids
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
        snap("warmup-released")
    runner = LongContextRunner(
        model, dtype=args.dtype, page_size=args.page_size,
        query_tile=args.query_tile, key_tile=args.key_tile,
        device=args.device, capacity=args.length + args.decode_steps,
        group_size=args.group_size, scale_dtype=args.scale_dtype,
        k_dtype=args.k_dtype, v_dtype=args.v_dtype,
        implicit_positions=args.implicit_positions,
        inplace_softmax=args.inplace_softmax)
    snap("runner-built")
    ids = _tokens(args.length, config["dense"]["vocab_size"],
                  seed=args.seed).to(args.device)
    documents = torch.zeros_like(ids)
    positions = torch.arange(args.length, device=args.device)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    token_digest = _token_digest(ids)
    snap("tokens-ready")

    def progress(done, total, active):
        snap(f"prefill-{done}",
             cache_bytes=active.cache_bytes(),
             counters=dict(active.counters),
             cache_breakdown=active.cache_breakdown())

    result = {
        "schema": "splot-T0093-footprint-v1",
        "run_id": run_id,
        "device": args.device,
        "config": CONFIG,
        "config_sha256": hashlib.sha256(
            (ROOT / CONFIG).read_bytes()).hexdigest(),
        "weight_digest": digest,
        "split_embedding": (None if split_info is None else
                            split_info.__dict__),
        "length": args.length,
        "token_digest": token_digest,
        "dtype": args.dtype,
        "k_dtype": args.k_dtype or args.dtype,
        "v_dtype": args.v_dtype or args.dtype,
        "group_size": args.group_size,
        "scale_dtype": args.scale_dtype,
        "page_size": args.page_size,
        "chunk_size": args.chunk_size,
        "query_tile": args.query_tile,
        "key_tile": args.key_tile,
        "moe_dispatch": args.moe_dispatch,
        "implicit_positions": bool(args.implicit_positions),
        "inplace_softmax": bool(args.inplace_softmax),
        "warmup": args.warmup,
        "mps_recommended_bytes": recommended,
        "mps_fraction": fraction,
        "mps_cap_bytes": mps_cap_bytes,
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples": samples,
        "status": "failed",
    }
    try:
        prefill_started = time.monotonic()
        with torch.inference_mode():
            logits = runner.prefill(ids, documents, positions, valid,
                                    chunk_size=args.chunk_size,
                                    project_all=False, progress=progress)
            if args.device == "mps":
                torch.mps.synchronize()
        prefill_s = time.monotonic() - prefill_started
        finite = bool(torch.isfinite(logits).all())
        decode_started = time.monotonic()
        token = int(logits[0, 0].argmax())
        decode_tokens = [token]
        with torch.inference_mode():
            for step in range(args.decode_steps):
                step_logits = runner.decode(token, position=args.length + step,
                                            document=0)
                if not bool(torch.isfinite(step_logits).all()):
                    raise FloatingPointError("nonfinite decode logits")
                token = int(step_logits[0, 0].argmax())
                decode_tokens.append(token)
                snap(f"decode-{step + 1}",
                     cache_bytes=runner.cache_bytes(),
                     counters=dict(runner.counters))
            if args.device == "mps":
                torch.mps.synchronize()
        decode_s = time.monotonic() - decode_started
        final = snap("measured-done", cache_bytes=runner.cache_bytes(),
                     counters=dict(runner.counters),
                     cache_breakdown=runner.cache_breakdown())
        result.update({
            "status": "passed",
            "prefill_seconds": prefill_s,
            "decode_seconds": decode_s,
            "decode_tokens": decode_tokens,
            "finite_logits": finite,
            "cache_bytes": runner.cache_bytes(),
            "cache_breakdown": runner.cache_breakdown(),
            "counters": dict(runner.counters),
            "final_sample": final,
            "max_footprint_mb": max(
                (item["footprint_mb"] for item in samples
                 if item["footprint_mb"] is not None), default=None),
            "max_rss_bytes": max(item["rss_bytes"] for item in samples),
            "max_mps_driver_bytes": max(
                (item["mps_driver_bytes"] for item in samples
                 if item["mps_driver_bytes"] is not None), default=None),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
        })
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        snap("failed", error=result["error"])
    finally:
        _write(out / f"footprint-{args.label}.json", result)
    writer.write("completed" if result["status"] == "passed" else "failed",
                 1, 1, run_id=run_id,
                 footprint_mb=_footprint_mb(), rss_bytes=_rss_bytes(),
                  mps_current=_mps_memory()[0],
                  mps_driver=_mps_memory()[1],
                  cache_bytes=result.get("cache_bytes"))
    return 0 if result["status"] == "passed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--dtype", default="fp8",
                        choices=("fp32", "bf16", "fp8", "int8", "int4"))
    parser.add_argument("--k-dtype", default=None,
                        choices=("fp32", "bf16", "fp8", "int8", "int4"))
    parser.add_argument("--v-dtype", default=None,
                        choices=("fp32", "bf16", "fp8", "int8", "int4"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--page-size", type=int, default=2048)
    parser.add_argument("--query-tile", type=int, default=2048)
    parser.add_argument("--key-tile", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--scale-dtype", default="float32")
    parser.add_argument("--moe-dispatch", default="reference",
                        choices=("reference", "dense"))
    parser.add_argument("--implicit-positions", action="store_true")
    parser.add_argument("--inplace-softmax", action="store_true")
    parser.add_argument("--split-embedding", action="store_true")
    parser.add_argument("--bounded-gdn-conv", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mps-fraction", type=float, default=None)
    parser.add_argument("--mps-cap-gb", type=float, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--progress", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
