#!/usr/bin/env python3
"""T0093 actual contiguous ultra-long frontier worker.

Runs one cache dtype through a rung schedule with the actual SPLOT Nano R2
model on MPS, writes per-rung evidence and a heartbeat/progress file.  The
worker is launched by ``t0093_supervisor`` in its own process group.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot import DenseConfig, RecurrentConfig  # noqa: E402
from splot.long_context import LongContextRunner  # noqa: E402
from splot.sparse import SPLOTLM  # noqa: E402

CONFIG = "configs/experiments/splot-nano-v16384-fp32-chunk64.json"
DEFAULT_RUNGS = (4096, 16384, 65536, 131072, 262144, 524288, 1048576)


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


def _build_model(device):
    config = json.loads((ROOT / CONFIG).read_text())
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    torch.manual_seed(42)
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"])
    model.eval().to(device)
    return model, config


def _tokens(length, vocab, seed=7):
    generator = torch.Generator().manual_seed(seed)
    base = torch.randint(8, vocab, (1, 64), generator=generator)
    pieces = []
    total = 0
    index = 0
    while total < length:
        if index % 3 == 0:
            piece = base
        else:
            piece = torch.randint(8, vocab, (1, 256), generator=generator)
        pieces.append(piece)
        total += piece.shape[1]
        index += 1
    return torch.cat(pieces, dim=1)[:, :length]


def _token_digest(ids):
    return hashlib.sha256(ids.cpu().contiguous().numpy().tobytes()).hexdigest()


def _cache_summary(runner):
    summary = {}
    for key, cache in runner.caches.items():
        summary[str(key)] = {
            "inventory": cache.inventory(),
            "metadata": cache.metadata_summary(),
        }
    return summary


def _progress(path, *, dtype, rung, stage, done, total, runner, started,
              extra=None):
    payload = {
        "dtype": dtype,
        "rung": rung,
        "stage": stage,
        "done": int(done),
        "total": int(total),
        "elapsed_s": time.monotonic() - started,
        "rss_bytes": _rss_bytes(),
        "rss_live_bytes": _live_rss(),
        "mps_current": int(torch.mps.current_allocated_memory())
        if torch.backends.mps.is_available() else None,
        "mps_driver": int(torch.mps.driver_allocated_memory())
        if torch.backends.mps.is_available() else None,
        "updated_monotonic": time.monotonic(),
    }
    if runner is not None:
        payload["cache_bytes"] = runner.cache_bytes()
        payload["counters"] = dict(runner.counters)
    if extra:
        payload.update(extra)
    _write(Path(path), payload)


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.device == "mps":
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            raise RuntimeError("MPS unavailable")
        recommended = int(torch.mps.recommended_max_memory())
        if args.mps_fraction is not None:
            if not 0 < args.mps_fraction < 1:
                raise ValueError("invalid MPS fraction")
            torch.mps.set_per_process_memory_fraction(args.mps_fraction)
        mps_recommended = recommended
    else:
        mps_recommended = None
    model, config = _build_model(args.device)
    vocab = config["dense"]["vocab_size"]
    rungs = [int(value) for value in args.rungs.split(",") if value]
    result = {
        "schema": "splot-T0093-frontier-v1",
        "dtype": args.dtype,
        "device": args.device,
        "config": CONFIG,
        "config_sha256": hashlib.sha256(
            (ROOT / CONFIG).read_bytes()).hexdigest(),
        "rungs_requested": rungs,
        "chunk_size": args.chunk_size,
        "query_tile": args.query_tile,
        "key_tile": args.key_tile,
        "decode_steps": args.decode_steps,
        "mps_recommended_bytes": mps_recommended,
        "mps_fraction": args.mps_fraction,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rungs": [],
        "status": "failed",
        "max_verified_length": 0,
    }
    started = time.monotonic()
    for rung in rungs:
        rung_started = time.monotonic()
        ids = _tokens(rung, vocab, seed=args.seed).to(args.device)
        documents = torch.zeros_like(ids)
        positions = torch.arange(rung, device=args.device)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        digest = _token_digest(ids)
        runner = LongContextRunner(
            model, dtype=args.dtype, page_size=args.page_size,
            query_tile=args.query_tile, key_tile=args.key_tile,
            device=args.device)
        prefill_started = time.monotonic()
        try:
            with torch.no_grad():
                def progress(done, total, active):
                    _progress(args.progress, dtype=args.dtype, rung=rung,
                              stage="prefill", done=done, total=total,
                              runner=active, started=started,
                              extra={"token_digest": digest})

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
            # Actual greedy decode steps.
            decode_tokens = []
            decode_logits = []
            decode_started = time.monotonic()
            with torch.no_grad():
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
                    _progress(args.progress, dtype=args.dtype, rung=rung,
                              stage="decode", done=step + 1,
                              total=args.decode_steps, runner=runner,
                              started=started,
                              extra={"token_digest": digest})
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
            rung_record = {
                "rung": rung,
                "status": "passed",
                "token_digest": digest,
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
                "mps_current_bytes": int(torch.mps.current_allocated_memory())
                if args.device == "mps" else None,
                "mps_driver_bytes": int(torch.mps.driver_allocated_memory())
                if args.device == "mps" else None,
                "process_rss_bytes": _rss_bytes(),
                "wall_seconds": time.monotonic() - rung_started,
            }
            result["rungs"].append(rung_record)
            result["max_verified_length"] = rung
            _write(out / f"frontier-{args.dtype}-{rung}.json", rung_record)
            _write(out / f"frontier-{args.dtype}.json", result)
        except BaseException as exc:
            rung_record = {
                "rung": rung,
                "status": "failed",
                "token_digest": digest,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
                "wall_seconds": time.monotonic() - rung_started,
                "cache_lengths": {key: cache.length
                                  for key, cache in runner.caches.items()},
                "process_rss_bytes": _rss_bytes(),
            }
            result["rungs"].append(rung_record)
            result["status"] = "failed"
            _write(out / f"frontier-{args.dtype}-{rung}.json", rung_record)
            _write(out / f"frontier-{args.dtype}.json", result)
            _progress(args.progress, dtype=args.dtype, rung=rung,
                      stage="failed", done=0, total=rung, runner=runner,
                      started=started,
                      extra={"error": rung_record["error"]})
            return 1
        finally:
            del runner
            if args.device == "mps":
                torch.mps.empty_cache()
    result["status"] = "passed"
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    result["wall_seconds"] = time.monotonic() - started
    _write(out / f"frontier-{args.dtype}.json", result)
    _progress(args.progress, dtype=args.dtype, rung=result["max_verified_length"],
              stage="completed", done=1, total=1, runner=None, started=started)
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
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mps-fraction", type=float, default=None)
    parser.add_argument("--progress", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
