#!/usr/bin/env python3
"""T0088 corrected KDA+ diagnostics: decay, strong decay and safe endpoints."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from splot import DenseConfig
from splot.stable_delta import kda_plus_chunk64, kda_plus_scan, safe_sqrt
from splot.stable_delta_lm import StableDeltaMixer


def _cases(seed: int = 3) -> list[dict]:
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for t, dk, dv in ((64, 4, 3), (130, 5, 2)):
        q = torch.randn(t, 2, dk, generator=generator, dtype=torch.float64)
        k = torch.randn(t, 2, dk, generator=generator, dtype=torch.float64)
        k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
        v = torch.randn(t, 2, dv, generator=generator, dtype=torch.float64)
        b = torch.rand(t, 2, dk, generator=generator, dtype=torch.float64)
        w = torch.rand(t, 2, dv, generator=generator, dtype=torch.float64)
        b[0, 0, 0] = 0.0
        b[0, 0, 1] = 1.0
        w[0, 0, 0] = 0.0
        w[0, 0, 1] = 1.0
        state = torch.randn(2, dk, dv, generator=generator,
                            dtype=torch.float64)
        for label, scale in (("zero_decay", 0.0), ("near_zero", -1e-9),
                             ("strong", -50.0), ("very_strong", -100.0)):
            g = torch.full((t, 2, dk), scale, dtype=torch.float64)
            for residual in (True, False):
                out_scan, state_scan = kda_plus_scan(
                    q, k, v, g, b, w, state, residual=residual)
                out_chunk, state_chunk = kda_plus_chunk64(
                    q, k, v, g, b, w, state, residual=residual)
                rows.append({
                    "case": f"T{t}_dk{dk}_dv{dv}_{label}_residual{residual}",
                    "out_max_abs": float((out_scan - out_chunk).abs().max()),
                    "state_max_abs":
                        float((state_scan - state_chunk).abs().max()),
                    "out_finite": bool(torch.isfinite(out_chunk).all()),
                    "state_finite": bool(torch.isfinite(state_chunk).all()),
                })
    return rows


def _decay_projection() -> list[dict]:
    c = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                    kv_heads=1, head_dim=8, intermediate=32)
    mixer = StableDeltaMixer(c, algorithm="scan")
    mixer = mixer.double()
    generator = torch.Generator().manual_seed(9)
    x = torch.randn(5, c.width, generator=generator, dtype=torch.float64)
    rows = []
    for value in (-2.0, 0.0, 2.0):
        with torch.no_grad():
            mixer.log_A.fill_(value)
            actual = mixer.decay_log(x).double()
            manual = -torch.exp(mixer.log_A)[None, :, None] * F.softplus(
                mixer.f(x).reshape(5, mixer.heads, mixer.dim)
                + mixer.dt_bias[None, :, :])
        rows.append({
            "log_A": value,
            "max_abs_error": float((actual - manual).abs().max()),
            "finite": bool(torch.isfinite(actual).all()),
        })
    return rows


def _safe_endpoint() -> dict:
    x = torch.tensor([0.0, 1.0, 1e-12, 0.5], dtype=torch.float64,
                     requires_grad=True)
    y = safe_sqrt(x)
    y.sum().backward()
    return {
        "values": y.detach().tolist(),
        "gradients": x.grad.tolist(),
        "finite": bool(torch.isfinite(x.grad).all()),
        "zero_derivative": float(x.grad[0]) == 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    cases = _cases()
    decay = _decay_projection()
    safe = _safe_endpoint()
    result = {
        "schema": "splot-T0088-diagnostics-v1",
        "strong_decay": cases,
        "decay_projection": decay,
        "safe_sqrt": safe,
        "checks": {
            "chunk_scan_parity": all(
                row["out_max_abs"] < 1e-9 and row["state_max_abs"] < 1e-9
                and row["out_finite"] and row["state_finite"]
                for row in cases),
            "decay_projection": all(row["max_abs_error"] < 1e-12
                                    and row["finite"] for row in decay),
            "safe_sqrt_finite": safe["finite"] and safe["zero_derivative"],
        },
        "limitations": [
            "Synthetic tensors; no corpus or trained-model claim.",
            "Strong-decay cases are intentionally adversarial.",
            "No global stability claim with writes.",
        ],
    }
    result["status"] = ("passed" if all(result["checks"].values())
                        else "failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "checks": result["checks"]}, indent=2,
                     sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
