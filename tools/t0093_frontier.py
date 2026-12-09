#!/usr/bin/env python3
"""T0093 actual contiguous ultra-long frontier worker.

Runs one cache dtype through a rung schedule with the actual SPLOT Nano R2
model on MPS, writes per-rung evidence and an atomic heartbeat/progress file.
The worker is launched by ``t0093_supervisor`` in its own process group.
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
DEFAULT_RUNGS = (4096, 16384, 65536, 131072, 262144, 524288, 1048576)
GIB = 1024 ** 3


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value) if sys.platform == "darwin" else int(value) * 1024


def _live_rss():
    try:
        import subprocess
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, timeout=1,
                             check=True).stdout
        return int(out.strip()) * 1024
    except Exception:
        return None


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
    model.to(device)
    return model, config, digest, split_info


def _tokens(length, vocab, seed=7):
    if length <= 0:
        raise ValueError("length must be positive")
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


def _cache_summary(runner):
    summary = {}
    for key, cache in runner.caches.items():
        summary[str(key)] = {
            "inventory": cache.inventory(),
            "metadata": cache.metadata_summary(),
        }
    return summary


def _footprint_mb():
    """Fast phys_footprint sample; same metric as the host memguard/top MEM."""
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


def _mps_memory():
    if not torch.backends.mps.is_available():
        return None, None
    return (int(torch.mps.current_allocated_memory()),
            int(torch.mps.driver_allocated_memory()))


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or uuid.uuid4().hex
    writer = ProgressWriter(args.progress, run_id)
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
            raise RuntimeError("an explicit MPS memory fraction or cap is required")
        if not 0 < fraction < 1:
            raise ValueError("invalid MPS fraction")
        torch.mps.set_per_process_memory_fraction(fraction)
        mps_cap_bytes = int(fraction * recommended)
    else:
        recommended = None
        fraction = None
        mps_cap_bytes = None
    if args.moe_dispatch == "dense":
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
    else:
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
    os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)
    if args.bounded_gdn_conv:
        install_bounded_gdn_conv()
    model, config, weight_digest, split_info = _build_model(
        args.device, split_embedding=args.split_embedding)
    model_device = str(next(model.parameters()).device)
    if args.device == "mps" and not model_device.startswith("mps"):
        raise RuntimeError("model did not move to MPS")
    vocab = config["dense"]["vocab_size"]
    rungs = [int(value) for value in args.rungs.split(",") if value]
    result = {
        "schema": "splot-T0093-frontier-v2",
        "run_id": run_id,
        "dtype": args.dtype,
        "device": args.device,
        "model_device": model_device,
        "config": CONFIG,
        "config_sha256": hashlib.sha256(
            (ROOT / CONFIG).read_bytes()).hexdigest(),
        "weight_digest": weight_digest,
        "split_embedding": (None if split_info is None else
                            split_info.__dict__),
        "rungs_requested": rungs,
        "chunk_size": args.chunk_size,
        "page_size": args.page_size,
        "query_tile": args.query_tile,
        "key_tile": args.key_tile,
        "group_size": args.group_size,
        "scale_dtype": args.scale_dtype,
        "moe_dispatch": args.moe_dispatch,
        "k_dtype": args.k_dtype or args.dtype,
        "v_dtype": args.v_dtype or args.dtype,
        "layer_kv_dtypes": (json.loads(args.layer_kv_dtypes)
                            if args.layer_kv_dtypes else {}),
        "implicit_positions": bool(args.implicit_positions),
        "inplace_softmax": bool(args.inplace_softmax),
        "arena_pages": args.arena_pages,
        "decode_steps": args.decode_steps,
        "empty_cache_every": args.empty_cache_every,
        "mps_recommended_bytes": recommended,
        "mps_fraction": fraction,
        "mps_cap_bytes": mps_cap_bytes,
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rungs": [],
        "status": "failed",
        "max_verified_length": 0,
    }
    started = time.monotonic()
    for rung in rungs:
        rung_started = time.monotonic()
        capacity = rung + args.decode_steps
        ids = _tokens(rung, vocab, seed=args.seed).to(args.device)
        documents = torch.zeros_like(ids)
        positions = torch.arange(rung, device=args.device)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        digest = _token_digest(ids)
        runner = LongContextRunner(
            model, dtype=args.dtype, page_size=args.page_size,
            query_tile=args.query_tile, key_tile=args.key_tile,
            device=args.device, capacity=capacity,
            group_size=args.group_size, scale_dtype=args.scale_dtype,
            k_dtype=args.k_dtype, v_dtype=args.v_dtype,
            layer_kv_dtypes=(json.loads(args.layer_kv_dtypes)
                             if args.layer_kv_dtypes else None),
            implicit_positions=args.implicit_positions,
            inplace_softmax=args.inplace_softmax,
            arena_pages=args.arena_pages)
        prefill_started = time.monotonic()
        try:
            with torch.inference_mode():
                def progress(done, total, active):
                    current, driver = _mps_memory()
                    writer.write(
                        "prefill", done, total, rung=rung,
                        dtype=args.dtype, token_digest=digest,
                        cache_bytes=active.cache_bytes(),
                        counters=dict(active.counters),
                        mps_current=current, mps_driver=driver,
                        footprint_mb=_footprint_mb(),
                        rss_bytes=_rss_bytes(), rss_live_bytes=_live_rss())
                    if args.device == "mps" and args.empty_cache_every > 0 \
                            and active.counters["chunks"] \
                            % args.empty_cache_every == 0:
                        torch.mps.empty_cache()
                        gc.collect()

                writer.write("prefill", 0, rung, rung=rung,
                             dtype=args.dtype, token_digest=digest,
                             cache_bytes=0, mps_current=0, mps_driver=0,
                             footprint_mb=_footprint_mb(),
                             rss_bytes=_rss_bytes(), rss_live_bytes=_live_rss())
                logits = runner.prefill(
                    ids, documents, positions, valid,
                    chunk_size=args.chunk_size, project_all=False,
                    progress=progress)
                if args.device == "mps":
                    torch.mps.synchronize()
            prefill_s = time.monotonic() - prefill_started
            finite = bool(torch.isfinite(logits).all())
            max_logit = float(logits.abs().max())
            caches_after_prefill = _cache_summary(runner)
            lengths = {key: item["inventory"]["length"]
                       for key, item in caches_after_prefill.items()}
            contiguous = {key: item["metadata"]["position_contiguous"]
                          for key, item in caches_after_prefill.items()}
            if not finite:
                raise FloatingPointError("nonfinite final logits")
            if any(value != rung for value in lengths.values()):
                raise RuntimeError("cache length mismatch after prefill")
            if not all(contiguous.values()):
                raise RuntimeError("non-contiguous cache positions")
            if any(item["inventory"]["capacity"] != capacity
                   for item in caches_after_prefill.values()):
                raise RuntimeError("cache capacity mismatch")
            decode_tokens = []
            decode_logits = []
            decode_started = time.monotonic()
            with torch.inference_mode():
                token = int(logits[0, 0].argmax())
                decode_tokens.append(token)
                for step in range(args.decode_steps):
                    step_logits = runner.decode(
                        token, position=rung + step, document=0)
                    if not bool(torch.isfinite(step_logits).all()):
                        raise FloatingPointError("nonfinite decode logits")
                    token = int(step_logits[0, 0].argmax())
                    decode_tokens.append(token)
                    decode_logits.append(float(step_logits.abs().max()))
                    current, driver = _mps_memory()
                    writer.write(
                        "decode", step + 1, args.decode_steps, rung=rung,
                        dtype=args.dtype, token_digest=digest,
                        cache_bytes=runner.cache_bytes(),
                        counters=dict(runner.counters),
                        mps_current=current, mps_driver=driver,
                        footprint_mb=_footprint_mb(),
                        rss_bytes=_rss_bytes(), rss_live_bytes=_live_rss())
                if args.device == "mps":
                    torch.mps.synchronize()
            decode_s = time.monotonic() - decode_started
            final_length = rung + args.decode_steps
            caches_after_decode = _cache_summary(runner)
            lengths_after = {key: item["inventory"]["length"]
                             for key, item in caches_after_decode.items()}
            if any(value != final_length for value in lengths_after.values()):
                raise RuntimeError("cache length mismatch after decode")
            gdn_ready = all(state is not None
                            for state in runner.gdn_states.values())
            if not gdn_ready:
                raise RuntimeError("missing GDN state")
            current, driver = _mps_memory()
            rung_record = {
                "rung": rung,
                "status": "passed",
                "token_digest": digest,
                "capacity": capacity,
                "prefill_seconds": prefill_s,
                "decode_seconds": decode_s,
                "tokens_per_s": rung / max(prefill_s, 1e-9),
                "finite_logits": finite,
                "max_logit_abs": max_logit,
                "cache_lengths_prefill": lengths,
                "cache_lengths_decode": lengths_after,
                "position_contiguous": contiguous,
                "gdn_ready": gdn_ready,
                "decode_tokens": decode_tokens,
                "decode_max_logit_abs": decode_logits,
                "cache_bytes": runner.cache_bytes(),
                "cache_summary": caches_after_decode,
                "counters": dict(runner.counters),
                "mps_current_bytes": current,
                "mps_driver_bytes": driver,
                "process_footprint_mb": _footprint_mb(),
                "process_rss_bytes": _rss_bytes(),
                "process_rss_live_bytes": _live_rss(),
                "wall_seconds": time.monotonic() - rung_started,
            }
            result["rungs"].append(rung_record)
            result["max_verified_length"] = rung
            _write(out / f"frontier-{args.dtype}-{rung}.json", rung_record)
            _write(out / f"frontier-{args.dtype}.json", result)
            writer.write("rung-completed", 1, 1, rung=rung,
                         dtype=args.dtype, cache_bytes=runner.cache_bytes(),
                         counters=dict(runner.counters),
                         mps_current=current, mps_driver=driver,
                         rss_bytes=_rss_bytes(), rss_live_bytes=_live_rss())
        except BaseException as exc:
            rung_record = {
                "rung": rung,
                "status": "failed",
                "token_digest": digest,
                "capacity": capacity,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
                "wall_seconds": time.monotonic() - rung_started,
                "cache_lengths": {str(key): cache.length
                                  for key, cache in runner.caches.items()},
                "process_rss_bytes": _rss_bytes(),
            }
            result["rungs"].append(rung_record)
            result["status"] = "failed"
            _write(out / f"frontier-{args.dtype}-{rung}.json", rung_record)
            _write(out / f"frontier-{args.dtype}.json", result)
            current, driver = _mps_memory()
            writer.write("failed", 0, rung, rung=rung, dtype=args.dtype,
                         error=rung_record["error"],
                         mps_current=current, mps_driver=driver,
                         rss_bytes=_rss_bytes(), rss_live_bytes=_live_rss())
            return 1
        finally:
            del runner
            del ids
            if args.device == "mps":
                torch.mps.empty_cache()
    result["status"] = "passed"
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    result["wall_seconds"] = time.monotonic() - started
    _write(out / f"frontier-{args.dtype}.json", result)
    writer.write("completed", 1, 1, dtype=args.dtype,
                 max_verified_length=result["max_verified_length"],
                 mps_current=_mps_memory()[0], mps_driver=_mps_memory()[1],
                 rss_bytes=_rss_bytes(), rss_live_bytes=_live_rss())
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dtype", default="fp8",
                        choices=("fp32", "bf16", "fp8", "int8", "int4"))
    parser.add_argument("--rungs", default=",".join(map(str, DEFAULT_RUNGS)))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--page-size", type=int, default=2048)
    parser.add_argument("--query-tile", type=int, default=2048)
    parser.add_argument("--key-tile", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--scale-dtype", default="float32")
    parser.add_argument("--moe-dispatch", default="reference",
                        choices=("reference", "dense"))
    parser.add_argument("--k-dtype", default=None,
                        choices=("fp32", "bf16", "fp8", "int8", "int4"))
    parser.add_argument("--v-dtype", default=None,
                        choices=("fp32", "bf16", "fp8", "int8", "int4"))
    parser.add_argument("--layer-kv-dtypes", default=None,
                        help="JSON object layer key -> [k_dtype, v_dtype]")
    parser.add_argument("--implicit-positions", action="store_true")
    parser.add_argument("--inplace-softmax", action="store_true")
    parser.add_argument("--arena-pages", type=int, default=0)
    parser.add_argument("--split-embedding", action="store_true")
    parser.add_argument("--bounded-gdn-conv", action="store_true")
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--empty-cache-every", type=int, default=8)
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
