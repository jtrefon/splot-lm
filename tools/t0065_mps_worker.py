"""T0065 actual MPS worker. Executed only by the supervisor in an authorized run.

The parent sets allocator environment variables before this process imports torch.
``--mode probe`` reads the installed recommended working set without allocating a
model. ``--mode smoke`` attests the allocator, runs four tiny synthetic training
steps on MPS, validates, and writes one atomic checkpoint. No raw corpus is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

CAP_MIB = 1024


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _heartbeat(path: Path, stage: str, **fields) -> None:
    payload = {"stage": stage, "updated_monotonic": time.monotonic()}
    payload.update(fields)
    _atomic_write(path, payload)


def _rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports KiB.
    return value if sys.platform == "darwin" else value * 1024


def _fail(progress: Path, stage: str, message: str, code: int = 2) -> None:
    _heartbeat(progress, stage, status="failed", error=message,
               rss_bytes=_rss_bytes())
    print(json.dumps({"status": "failed", "stage": stage, "error": message}),
          file=sys.stderr)
    raise SystemExit(code)


def _require_env(contract: dict, *, probe: bool) -> tuple[int, int, float, float]:
    env = os.environ
    if env.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
    cap = int(env.get("SPLOT_MPS_CAP_BYTES", "0"))
    if cap != int(contract["cap_bytes"]) or not (0 < cap <= CAP_MIB * 1024 ** 2):
        raise RuntimeError("allocator cap environment mismatch")
    high = float(env.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "nan"))
    low = float(env.get("PYTORCH_MPS_LOW_WATERMARK_RATIO", "nan"))
    if not (math.isfinite(high) and math.isfinite(low) and 0 < low < high < 1):
        raise RuntimeError("invalid watermark environment")
    if probe:
        return cap, 0, high, low
    recommended = int(env.get("SPLOT_MPS_RECOMMENDED_BYTES", "0"))
    if recommended <= 0:
        raise RuntimeError("recommended working set environment missing")
    expected = cap / recommended
    if abs(high - expected) > 1e-9:
        raise RuntimeError("watermark does not match cap/recommended working set")
    return cap, recommended, high, low


def _load_torch():
    import torch
    return torch


def _attest(torch, contract: dict, progress: Path, *, probe: bool) -> dict:
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise RuntimeError("torch MPS backend unavailable")
    mps = torch.mps
    for name in ("recommended_max_memory", "driver_allocated_memory",
                 "current_allocated_memory", "set_per_process_memory_fraction"):
        if not hasattr(mps, name):
            raise RuntimeError(f"torch.mps.{name} missing")
    recommended = int(mps.recommended_max_memory())
    if recommended <= 0:
        raise RuntimeError("recommended_max_memory unavailable")
    cap = int(contract["cap_bytes"])
    if recommended <= cap:
        raise RuntimeError("recommended working set is not above cap")
    high = float(os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"])
    expected = cap / recommended
    if not probe and abs(high - expected) > 1e-9:
        raise RuntimeError("attested recommended working set mismatch")
    if not probe:
        mps.set_per_process_memory_fraction(expected)
    driver = int(mps.driver_allocated_memory())
    current = int(mps.current_allocated_memory())
    if driver < 0 or current < 0 or driver > cap or current > cap:
        raise RuntimeError("MPS allocation exceeds declared cap")
    attestation = {
        "schema": "splot-t0065-mps-attestation-v1",
        "torch_version": str(torch.__version__),
        "mps_built": True,
        "mps_available": True,
        "recommended_max_working_set_bytes": recommended,
        "cap_bytes": cap,
        "high_watermark_ratio": high,
        "low_watermark_ratio": float(os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]),
        "per_process_fraction": None if probe else expected,
        "driver_allocated_memory": driver,
        "current_allocated_memory": current,
        "fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "rss_bytes": _rss_bytes(),
        "updated_monotonic": time.monotonic(),
    }
    _heartbeat(progress, "attest" if not probe else "probe",
               mps_driver=driver, mps_current=current, rss_bytes=attestation["rss_bytes"],
               recommended=recommended)
    return attestation


def _smoke(torch, contract: dict, progress: Path, out_dir: Path) -> dict:
    from splot import DenseConfig, MTPLM, RecurrentConfig, training_objective

    cap = int(contract["cap_bytes"])
    config = RecurrentConfig(
        dense=DenseConfig(vocab_size=256, width=32, layers=8, q_heads=4,
                          kv_heads=2, head_dim=8, intermediate=64),
        prelude=2, core=4, coda=2, max_loops=1, default_loops=1)
    model = MTPLM(config)
    params = int(model.parameter_count())
    if params > 1_000_000:
        raise RuntimeError("synthetic model exceeds 1M parameters")
    model = model.to("mps")
    model.train()
    torch.manual_seed(int(contract["seed"]))
    steps = int(contract["steps"])
    seq = int(contract["seq_len"])
    if not (steps == 4 and seq == 128):
        raise RuntimeError("T0065 smoke requires exactly 4 steps at T128")
    x = torch.randint(0, 256, (1, seq), device="mps")
    doc = torch.zeros_like(x)
    pos = torch.arange(seq, device="mps")[None, :]
    valid = torch.ones_like(x, dtype=torch.bool)
    labels = {1: torch.roll(x, -1, dims=1), 2: torch.roll(x, -2, dims=1)}
    labels[1][:, -1] = -100
    labels[2][:, -2:] = -100
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    losses = []
    for step in range(steps):
        _heartbeat(progress, f"step_{step + 1}", mps_driver=int(torch.mps.driver_allocated_memory()),
                   mps_current=int(torch.mps.current_allocated_memory()), rss_bytes=_rss_bytes())
        opt.zero_grad(set_to_none=True)
        output = training_objective(model, (x, doc, pos, valid), labels,
                                    mode="A2", loops=1)
        if not bool(torch.isfinite(output.total)):
            raise RuntimeError("nonfinite training loss")
        output.total.backward()
        for name, param in model.named_parameters():
            if param.grad is None or not bool(torch.isfinite(param.grad).all()):
                raise RuntimeError(f"missing/nonfinite gradient: {name}")
        opt.step()
        losses.append(float(output.total.detach().cpu()))
        driver = int(torch.mps.driver_allocated_memory())
        current = int(torch.mps.current_allocated_memory())
        if driver > cap or current > cap:
            raise RuntimeError("MPS cap exceeded during training")
    model.eval()
    with torch.no_grad():
        val = training_objective(model, (x, doc, pos, valid), labels,
                                 mode="A2", loops=1)
        if not bool(torch.isfinite(val.total)):
            raise RuntimeError("nonfinite validation loss")
    checkpoint = out_dir / "checkpoint.pt"
    tmp = out_dir / "checkpoint.pt.tmp"
    torch.save({"model": model.state_dict(), "steps": steps,
                "losses": losses, "schema": "splot-t0065-tiny-checkpoint-v1"}, tmp)
    tmp.replace(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return {"schema": "splot-t0065-mps-smoke-v1", "status": "completed",
            "parameter_count": params, "steps": steps, "seq_len": seq,
            "losses": losses, "final_loss": losses[-1],
            "validation_loss": float(val.total.detach().cpu()),
            "checkpoint_sha256": digest, "checkpoint_bytes": checkpoint.stat().st_size,
            "device": "mps", "precision": "fp32", "optimizations": "off",
            "driver_allocated_memory": int(torch.mps.driver_allocated_memory()),
            "current_allocated_memory": int(torch.mps.current_allocated_memory()),
            "rss_bytes": _rss_bytes()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("probe", "smoke"), required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--attestation", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    contract = json.loads(args.contract.read_text())
    try:
        _heartbeat(args.progress, "start", rss_bytes=_rss_bytes())
        _require_env(contract, probe=args.mode == "probe")
        torch = _load_torch()
        attestation = _attest(torch, contract, args.progress, probe=args.mode == "probe")
        _atomic_write(args.attestation, attestation)
        if args.mode == "probe":
            _atomic_write(args.result, {"status": "completed", "mode": "probe",
                                        "recommended_max_working_set_bytes":
                                            attestation["recommended_max_working_set_bytes"],
                                        "torch_version": attestation["torch_version"]})
            _heartbeat(args.progress, "probe_done", rss_bytes=_rss_bytes())
            return 0
        result = _smoke(torch, contract, args.progress, args.result.parent)
        result["attestation"] = attestation
        _atomic_write(args.result, result)
        _heartbeat(args.progress, "completed", mps_driver=result["driver_allocated_memory"],
                   mps_current=result["current_allocated_memory"],
                   rss_bytes=result["rss_bytes"])
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        _fail(args.progress, "failed", f"{type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
