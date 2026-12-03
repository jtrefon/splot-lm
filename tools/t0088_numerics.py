#!/usr/bin/env python3
"""T0088 attempt-002 independent numerical oracles and fidelity diagnostics.

The production path is checked against three deliberately separate references:

* a token recurrence written directly with explicit matrix products;
* an independent finite-difference derivative of that recurrence;
* a prior-form chunk reconstruction that keeps the old prefix subtraction and
  ``1-exp(g)^2`` residual, so its cancellation failure is preserved as evidence.

Tolerances are fixed in ``THRESHOLDS`` before any case is run.  A failed case is
reported, not silently relaxed or removed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from splot import DenseConfig
from splot.stable_delta import (StableDeltaError, decay_residual,
                                kda_plus_chunk64, kda_plus_scan, safe_sqrt)
from splot.stable_delta_lm import StableDeltaMixer

THRESHOLDS = {
    "residual_value_abs": 1e-7,
    "residual_value_rel": 1e-6,
    "fp64_value_abs": 1e-11,
    "fp64_value_rel": 1e-11,
    "fp64_grad_abs": 1e-8,
    "fp64_grad_rel": 1e-8,
    "fp32_value_abs": 5e-4,
    "fp32_value_rel": 5e-5,
    "fp32_state_abs": 5e-5,
    "fp32_state_rel": 5e-5,
    "fp32_grad_abs": 5e-5,
    "fp32_grad_rel": 5e-5,
    "fp32_vs_fp64_value_abs": 2e-5,
    "fp32_vs_fp64_value_rel": 2e-5,
    "fp32_vs_fp64_grad_abs": 5e-5,
    "fp32_vs_fp64_grad_rel": 5e-5,
    "finite_difference_abs": 1e-8,
    "finite_difference_rel": 1e-5,
}

NAMES = ("q", "k", "v", "g", "b", "w", "state")


def _make(t: int, h: int, dk: int, dv: int, *, seed: int, scale: float,
          dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, dk, generator=generator, dtype=torch.float64)
    k = torch.randn(t, h, dk, generator=generator, dtype=torch.float64)
    k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    v = torch.randn(t, h, dv, generator=generator, dtype=torch.float64)
    b = torch.rand(t, h, dk, generator=generator, dtype=torch.float64)
    w = torch.rand(t, h, dv, generator=generator, dtype=torch.float64)
    g = torch.full((t, h, dk), scale, dtype=torch.float64)
    state = torch.randn(h, dk, dv, generator=generator,
                        dtype=torch.float64)
    b[0, 0, 0] = 0.0
    b[0, 0, -1] = 1.0
    w[0, 0, 0] = 0.0
    w[0, 0, -1] = 1.0
    return tuple(x.to(dtype) for x in (q, k, v, g, b, w, state))


def _stats(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    delta = (actual.detach().double() - reference.detach().double()).abs()
    ref = reference.detach().double()
    return {
        "max_abs": float(delta.max()) if delta.numel() else 0.0,
        "max_rel": float((delta / ref.abs().clamp_min(1e-30)).max())
        if delta.numel() else 0.0,
        "rel_l2": float(delta.norm() / ref.norm().clamp_min(1e-30))
        if delta.numel() else 0.0,
    }


def _within(actual: torch.Tensor, reference: torch.Tensor, atol: float,
            rtol: float) -> bool:
    return bool(torch.allclose(actual.double(), reference.double(),
                               atol=atol, rtol=rtol))


def token_oracle(q, k, v, g, b, w, state, *, residual=True):
    """Independent token recurrence with explicit outer products."""
    outputs = []
    current = state
    for index in range(q.shape[0]):
        qt, kt, vt = q[index], k[index], v[index]
        gt, bt, wt = g[index], b[index], w[index]
        decayed = torch.exp(gt)[:, :, None] * current
        u = torch.sqrt(bt.clamp_min(0)) * kt
        if residual:
            r = torch.sqrt((-torch.expm1(2.0 * gt)).clamp_min(0)) * (kt - u)
        else:
            r = torch.zeros_like(u)
        read = torch.einsum("hk,hkv->hv", u, decayed)
        current = (decayed
                   - torch.einsum("hk,hv->hkv", u, read)
                   + torch.einsum("hk,hv->hkv", u + r, wt * vt))
        outputs.append(torch.einsum("hk,hkv->hv", qt, current))
    return torch.stack(outputs), current


def matrix_oracle(q, k, v, g, b, w, state, *, residual=True):
    """Independent matrix-transition recurrence using explicit Dk x Dk ops."""
    outputs = []
    current = state
    eye = torch.eye(q.shape[2], dtype=q.dtype, device=q.device)
    for index in range(q.shape[0]):
        gt, kt, vt = g[index], k[index], v[index]
        bt, wt, qt = b[index], w[index], q[index]
        u = torch.sqrt(bt.clamp_min(0)) * kt
        if residual:
            r = torch.sqrt((-torch.expm1(2.0 * gt)).clamp_min(0)) * (kt - u)
        else:
            r = torch.zeros_like(u)
        # Per-head explicit matrices: transition = (I - u u^T) diag(exp(g)).
        transition = torch.empty((q.shape[1], q.shape[2], q.shape[2]),
                                 dtype=q.dtype, device=q.device)
        for head in range(q.shape[1]):
            erase = eye - torch.outer(u[head], u[head])
            transition[head] = erase * torch.exp(gt[head])[None, :]
        decayed = torch.einsum("hij,hjv->hiv", transition, current)
        source = torch.einsum("hk,hv->hkv", u + r, wt * vt)
        current = decayed + source
        outputs.append(torch.einsum("hk,hkv->hv", qt, current))
    return torch.stack(outputs), current


def prior_chunk(q, k, v, g, b, w, state, *, residual=True,
                chunk_size=64, dtype=torch.float32):
    """Preserved old-form chunk reconstruction for failure evidence only.

    It intentionally uses ``exp(G_i-G_j)`` prefix subtraction and the naive
    ``1-exp(g)^2`` residual.  It is never imported by production code.
    """
    outputs = []
    current = state
    for start in range(0, q.shape[0], chunk_size):
        end = min(start + chunk_size, q.shape[0])
        qc, kc, vc = q[start:end], k[start:end], v[start:end]
        gc, bc, wc = g[start:end], b[start:end], w[start:end]
        c, h, _ = qc.shape
        dv = vc.shape[2]
        final = current
        chunk_outputs = []
        for head in range(h):
            qh, kh, vh = qc[:, head], kc[:, head], vc[:, head]
            gh, bh, wh = gc[:, head], bc[:, head], wc[:, head]
            decay = torch.exp(gh)
            log_decay = torch.cumsum(gh, dim=0)
            uh = torch.sqrt(bh.clamp_min(0)) * kh
            rh = (torch.sqrt((1.0 - decay.square()).clamp_min(0)) * (kh - uh)
                  if residual else torch.zeros_like(uh))
            zh = wh * vh
            pair = torch.exp((log_decay[:, None, :]
                              - log_decay[None, :, :]).clamp_max(0))
            lower_uu = torch.tril(
                torch.einsum("ijd,id,jd->ij", pair, uh, uh), -1)
            lower_ur = torch.tril(
                torch.einsum("ijd,id,jd->ij", pair, uh, rh), -1)
            eye = torch.eye(c, dtype=dtype, device=q.device)
            delta = torch.linalg.solve_triangular(
                eye + lower_uu,
                (eye - lower_ur) @ zh
                - (torch.exp(log_decay) * uh) @ current[head],
                upper=False, unitriangular=True)
            tail = torch.exp(log_decay[-1][None, :] - log_decay)
            final_head = (torch.exp(log_decay[-1])[:, None] * current[head]
                          + (tail * uh).transpose(0, 1) @ delta
                          + (tail * rh).transpose(0, 1) @ zh)
            p_u = torch.tril(
                torch.einsum("ijd,id,jd->ij", pair, qh, uh))
            p_r = torch.tril(
                torch.einsum("ijd,id,jd->ij", pair, qh, rh))
            out = ((torch.exp(log_decay) * qh) @ current[head]
                   + p_u @ delta + p_r @ zh)
            chunk_outputs.append(out)
            final = (final_head.unsqueeze(0) if head == 0
                     else torch.cat((final, final_head.unsqueeze(0)), 0))
        outputs.append(torch.stack(chunk_outputs, dim=1))
        current = final
    return torch.cat(outputs, dim=0), current


def _grads(loss, tensors):
    return torch.autograd.grad(loss, tensors)


def residual_diagnostics() -> dict:
    values = [0.0, -1e-12, -1e-9, -1e-6, -1e-4, -1e-2, -1.0, -50.0, -100.0]
    rows = []
    for value in values:
        g64 = torch.tensor([value], dtype=torch.float64)
        g32 = g64.float()
        new64 = decay_residual(g64)
        new32 = decay_residual(g32)
        analytic = torch.sqrt(-torch.expm1(2.0 * g64))
        naive64 = torch.sqrt((1.0 - torch.exp(g64).square()).clamp_min(0))
        naive32 = torch.sqrt(
            (1.0 - torch.exp(g32).square()).clamp_min(0))
        rows.append({
            "g": value,
            "new_fp64": float(new64),
            "new_fp32": float(new32),
            "analytic_fp64": float(analytic),
            "naive_fp64": float(naive64),
            "naive_fp32": float(naive32),
            "fp32_abs_error": float((new32.double() - analytic).abs()),
            "naive_fp32_abs_error": float(
                (naive32.double() - analytic).abs()),
            "fp32_finite": bool(torch.isfinite(new32).all()),
        })
    endpoint = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    endpoint_value = decay_residual(endpoint)
    endpoint_value.backward()
    positive_rejected = False
    try:
        decay_residual(torch.tensor([1e-6], dtype=torch.float64))
    except StableDeltaError:
        positive_rejected = True
    checks = {
        "near_zero_fp32_finite": all(row["fp32_finite"] for row in rows),
        "near_zero_fp32_accuracy": all(
            row["fp32_abs_error"] <= THRESHOLDS["residual_value_abs"]
            + THRESHOLDS["residual_value_rel"] * abs(row["analytic_fp64"])
            for row in rows),
        "naive_near_zero_degenerates": any(
            row["naive_fp32_abs_error"] > 10 * THRESHOLDS["residual_value_abs"]
            for row in rows),
        "endpoint_zero_derivative": float(endpoint.grad[0]) == 0.0,
        "endpoint_value_zero": float(endpoint_value.detach()[0]) == 0.0,
        "positive_g_rejected": positive_rejected,
    }
    return {"rows": rows, "checks": checks}


def prefix_cancellation() -> dict:
    cases = []
    for dtype in (torch.float64, torch.float32):
        t, h, dk, dv = 80, 2, 8, 4
        q, k, v, g, b, w, state = _make(
            t, h, dk, dv, seed=5, scale=-0.01, dtype=dtype)
        g[:10] = -1e6
        reference_out, reference_state = token_oracle(
            q, k, v, g, b, w, state)
        new_out, new_state = kda_plus_chunk64(
            q, k, v, g, b, w, state)
        prior_out, prior_state = prior_chunk(
            q, k, v, g, b, w, state, dtype=dtype)
        # Pair-level error on the first (adversarial) chunk, per head.
        first = g[:64]
        pair_errors = []
        for head in range(h):
            gh = first[:, head]
            prefix = torch.cumsum(gh, dim=0)
            old_pair = torch.exp(
                (prefix[:, None, :] - prefix[None, :, :]).clamp_max(0))
            indices = torch.arange(first.shape[0], device=g.device)
            causal = indices[:, None] > indices[None, :]
            segment = torch.cumsum(
                gh[:, None, :] * causal[..., None], dim=0)
            new_pair = torch.exp(segment)
            pair_errors.append(_stats(new_pair, old_pair))
        cases.append({
            "dtype": str(dtype).replace("torch.", ""),
            "new_vs_token": {
                "output": _stats(new_out, reference_out),
                "state": _stats(new_state, reference_state),
            },
            "prior_vs_token": {
                "output": _stats(prior_out, reference_out),
                "state": _stats(prior_state, reference_state),
            },
            "pair_error_prefix_vs_segment": pair_errors,
            "new_finite": bool(torch.isfinite(new_out).all()
                               and torch.isfinite(new_state).all()),
            "prior_finite": bool(torch.isfinite(prior_out).all()
                                 and torch.isfinite(prior_state).all()),
        })
    fp32 = next(row for row in cases if row["dtype"] == "float32")
    fp64 = next(row for row in cases if row["dtype"] == "float64")
    checks = {
        "fp64_new_matches_token": _within(
            torch.tensor(fp64["new_vs_token"]["output"]["max_abs"]),
            torch.zeros(()), THRESHOLDS["fp64_value_abs"], 0.0),
        "fp32_new_matches_token": (
            fp32["new_vs_token"]["output"]["max_abs"]
            <= THRESHOLDS["fp32_value_abs"]
            and fp32["new_vs_token"]["state"]["max_abs"]
            <= THRESHOLDS["fp32_state_abs"]),
        "prior_prefix_form_fails": (
            fp32["prior_vs_token"]["output"]["max_abs"]
            > 10 * THRESHOLDS["fp32_value_abs"]),
        "new_finite": fp32["new_finite"] and fp64["new_finite"],
    }
    return {"cases": cases, "checks": checks}


def value_fidelity() -> dict:
    cases = []
    # FP64 scan/chunk over weak, endpoint and strong decay.
    for scale in (0.0, -1e-9, -1e-4, -1.0, -50.0, -100.0):
        for residual in (True, False):
            q, k, v, g, b, w, state = _make(
                130, 2, 8, 4, seed=31, scale=scale, dtype=torch.float64)
            scan_out, scan_state = kda_plus_scan(
                q, k, v, g, b, w, state, residual=residual)
            chunk_out, chunk_state = kda_plus_chunk64(
                q, k, v, g, b, w, state, residual=residual)
            cases.append({
                "kind": "fp64_scan_chunk",
                "scale": scale, "residual": residual,
                "output": _stats(chunk_out, scan_out),
                "state": _stats(chunk_state, scan_state),
                "finite": bool(torch.isfinite(chunk_out).all()
                               and torch.isfinite(chunk_state).all()),
            })
    # FP32 scan/chunk at actual head/key/value widths.
    for scale in (-1e-4, -1.0, -50.0):
        for residual in (True, False):
            q, k, v, g, b, w, state = _make(
                130, 6, 64, 64, seed=32, scale=scale,
                dtype=torch.float32)
            scan_out, scan_state = kda_plus_scan(
                q, k, v, g, b, w, state, residual=residual)
            chunk_out, chunk_state = kda_plus_chunk64(
                q, k, v, g, b, w, state, residual=residual)
            cases.append({
                "kind": "fp32_actual_scan_chunk",
                "scale": scale, "residual": residual,
                "output": _stats(chunk_out, scan_out),
                "state": _stats(chunk_state, scan_state),
                "finite": bool(torch.isfinite(chunk_out).all()
                               and torch.isfinite(chunk_state).all()),
            })
    # FP32 versus FP64 on the same inputs and shapes.
    for scale in (-1e-4, -1.0, -50.0):
        for residual in (True, False):
            q, k, v, g, b, w, state = _make(
                64, 6, 64, 64, seed=33, scale=scale,
                dtype=torch.float64)
            args64 = [x.clone() for x in (q, k, v, g, b, w, state)]
            args32 = [x.float().clone() for x in args64]
            out64, state64 = kda_plus_chunk64(*args64, residual=residual)
            out32, state32 = kda_plus_chunk64(*args32, residual=residual)
            cases.append({
                "kind": "fp32_vs_fp64_chunk",
                "scale": scale, "residual": residual,
                "output": _stats(out32, out64),
                "state": _stats(state32, state64),
                "finite": bool(torch.isfinite(out32).all()
                               and torch.isfinite(state32).all()),
            })
    def ok(row):
        if not row["finite"]:
            return False
        if row["kind"] == "fp64_scan_chunk":
            return (row["output"]["max_abs"] <= THRESHOLDS["fp64_value_abs"]
                    and row["state"]["max_abs"] <= THRESHOLDS["fp64_value_abs"])
        if row["kind"] == "fp32_actual_scan_chunk":
            return (row["output"]["max_abs"] <= THRESHOLDS["fp32_value_abs"]
                    and row["state"]["max_abs"] <= THRESHOLDS["fp32_state_abs"])
        return (row["output"]["max_abs"]
                <= THRESHOLDS["fp32_vs_fp64_value_abs"]
                and row["state"]["max_abs"]
                <= THRESHOLDS["fp32_vs_fp64_value_abs"])
    return {
        "cases": cases,
        "checks": {
            "fp64_scan_chunk": all(ok(row) for row in cases
                                   if row["kind"] == "fp64_scan_chunk"),
            "fp32_actual_scan_chunk": all(
                ok(row) for row in cases
                if row["kind"] == "fp32_actual_scan_chunk"),
            "fp32_vs_fp64": all(ok(row) for row in cases
                                if row["kind"] == "fp32_vs_fp64_chunk"),
        },
    }


def gradient_fidelity() -> dict:

    cases = []
    for scale in (-1e-4, -1.0, -50.0):
        for residual in (True, False):
            q, k, v, g, b, w, state = _make(
                64, 2, 4, 3, seed=41, scale=scale, dtype=torch.float64)
            left = [x.clone().requires_grad_(True)
                    for x in (q, k, v, g, b, w, state)]
            right = [x.clone().requires_grad_(True)
                     for x in (q, k, v, g, b, w, state)]
            o1, s1 = kda_plus_chunk64(*left, residual=residual)
            o2, s2 = kda_plus_scan(*right, residual=residual)
            g1 = _grads(o1.square().mean() + s1.square().mean(), left)
            g2 = _grads(o2.square().mean() + s2.square().mean(), right)
            cases.append({
                "kind": "fp64_scan_chunk", "scale": scale,
                "residual": residual,
                "gradients": {name: _stats(a, b) for name, a, b in
                              zip(NAMES, g1, g2)},
            })
    for scale in (-1e-4, -1.0, -50.0):
        for residual in (True, False):
            q, k, v, g, b, w, state = _make(
                64, 6, 64, 64, seed=42, scale=scale,
                dtype=torch.float32)
            left = [x.clone().requires_grad_(True)
                    for x in (q, k, v, g, b, w, state)]
            right = [x.clone().requires_grad_(True)
                     for x in (q, k, v, g, b, w, state)]
            o1, s1 = kda_plus_chunk64(*left, residual=residual)
            o2, s2 = kda_plus_scan(*right, residual=residual)
            g1 = _grads(o1.square().mean() + s1.square().mean(), left)
            g2 = _grads(o2.square().mean() + s2.square().mean(), right)
            cases.append({
                "kind": "fp32_actual_scan_chunk", "scale": scale,
                "residual": residual,
                "gradients": {name: _stats(a, b) for name, a, b in
                              zip(NAMES, g1, g2)},
            })
    # FP32 versus FP64 chunk gradients on identical inputs.
    for scale in (-1e-4, -1.0, -50.0):
        q, k, v, g, b, w, state = _make(
            64, 6, 64, 64, seed=43, scale=scale, dtype=torch.float64)
        args64 = [x.clone() for x in (q, k, v, g, b, w, state)]
        args32 = [x.float().clone() for x in args64]
        left = [x.clone().requires_grad_(True) for x in args64]
        right = [x.clone().requires_grad_(True) for x in args32]
        o1, s1 = kda_plus_chunk64(*left)
        o2, s2 = kda_plus_chunk64(*right)
        g1 = _grads(o1.square().mean() + s1.square().mean(), left)
        g2 = _grads(o2.square().mean() + s2.square().mean(), right)
        cases.append({
            "kind": "fp32_vs_fp64_chunk", "scale": scale,
            "residual": True,
            "gradients": {name: _stats(a.double(), b) for name, a, b in
                          zip(NAMES, g2, g1)},
        })

    def ok(row):
        if row["kind"] == "fp64_scan_chunk":
            return all(value["max_abs"] <= THRESHOLDS["fp64_grad_abs"]
                       for value in row["gradients"].values())
        if row["kind"] == "fp32_actual_scan_chunk":
            return all(value["max_abs"] <= THRESHOLDS["fp32_grad_abs"]
                       for value in row["gradients"].values())
        return all(value["max_abs"] <= THRESHOLDS["fp32_vs_fp64_grad_abs"]
                   for value in row["gradients"].values())

    # Finite-difference oracle on the independent matrix recurrence.
    finite_difference = []
    q, k, v, g, b, w, state = _make(
        8, 2, 4, 3, seed=44, scale=-0.3, dtype=torch.float64)
    # Keep the finite-difference stencil away from the sqrt endpoint; the
    # endpoint itself is covered by the explicit safe-sqrt/decay checks.
    b[0, 0, 0] = 0.1
    w[0, 0, 0] = 0.1
    base = [x.clone() for x in (q, k, v, g, b, w, state)]
    autograd_tensors = [x.clone().requires_grad_(True) for x in base]

    def loss_of(values):
        out, final = matrix_oracle(*values)
        return out.square().mean() + final.square().mean()

    loss = loss_of(autograd_tensors)
    grads = _grads(loss, autograd_tensors)
    step = 1e-6
    for name, tensor, grad in zip(NAMES, base, grads):
        flat = tensor.reshape(-1)
        grad_flat = grad.reshape(-1)
        indices = {0, int(torch.argmax(grad_flat.abs()))}
        for index in sorted(indices):
            plus = [x.clone() for x in base]
            minus = [x.clone() for x in base]
            plus_flat = plus[NAMES.index(name)].reshape(-1)
            minus_flat = minus[NAMES.index(name)].reshape(-1)
            plus_flat[index] += step
            minus_flat[index] -= step
            finite = (float(loss_of(plus)) - float(loss_of(minus))) / (2 * step)
            analytic = float(grad_flat[index])
            error = abs(finite - analytic)
            relative = error / max(abs(analytic), 1e-12)
            finite_difference.append({
                "tensor": name, "index": index,
                "analytic": analytic, "finite_difference": finite,
                "abs_error": error, "rel_error": relative,
                "passed": error <= THRESHOLDS["finite_difference_abs"]
                + THRESHOLDS["finite_difference_rel"] * abs(analytic),
            })

    # Learned decay projection: independent value formula and finite
    # differences through f/log_A/dt_bias in FP64.
    dense = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                        kv_heads=1, head_dim=8, intermediate=32)
    mixer = StableDeltaMixer(dense, algorithm="scan").double()
    generator = torch.Generator().manual_seed(45)
    x = torch.randn(5, dense.width, generator=generator,
                    dtype=torch.float64)
    projected = mixer.decay_log(x)
    manual = -torch.exp(mixer.log_A)[None, :, None] * F.softplus(
        mixer.f(x).reshape(5, mixer.heads, mixer.dim)
        + mixer.dt_bias[None, :, :])
    projection_value = _stats(projected, manual)
    params = {"f.weight": mixer.f.weight, "log_A": mixer.log_A,
              "dt_bias": mixer.dt_bias}
    projection_grads = {}
    projection_fd = []
    loss = projected.square().mean()
    for name, parameter in params.items():
        if parameter.grad is not None:
            parameter.grad = None
    loss.backward()
    for name, parameter in params.items():
        grad = parameter.grad
        projection_grads[name] = {
            "finite": bool(torch.isfinite(grad).all()),
            "max_abs": float(grad.abs().max()),
        }
        flat = parameter.detach().reshape(-1)
        grad_flat = grad.reshape(-1)
        index = int(torch.argmax(grad_flat.abs()))
        plus = parameter.detach().clone()
        minus = parameter.detach().clone()
        plus.reshape(-1)[index] += step
        minus.reshape(-1)[index] -= step
        original = parameter.data.clone()
        with torch.no_grad():
            parameter.copy_(plus)
            plus_loss = float(mixer.decay_log(x).square().mean())
            parameter.copy_(minus)
            minus_loss = float(mixer.decay_log(x).square().mean())
            parameter.copy_(original)
        finite = (plus_loss - minus_loss) / (2 * step)
        analytic = float(grad_flat[index])
        error = abs(finite - analytic)
        projection_fd.append({
            "parameter": name, "index": index, "analytic": analytic,
            "finite_difference": finite, "abs_error": error,
            "rel_error": error / max(abs(analytic), 1e-12),
            "passed": error <= THRESHOLDS["finite_difference_abs"]
            + THRESHOLDS["finite_difference_rel"] * abs(analytic),
        })

    return {
        "cases": cases,
        "checks": {
            "fp64_scan_chunk": all(ok(row) for row in cases
                                   if row["kind"] == "fp64_scan_chunk"),
            "fp32_actual_scan_chunk": all(
                ok(row) for row in cases
                if row["kind"] == "fp32_actual_scan_chunk"),
            "fp32_vs_fp64": all(ok(row) for row in cases
                                if row["kind"] == "fp32_vs_fp64_chunk"),
            "finite_difference": all(row["passed"]
                                     for row in finite_difference),
            "learned_projection_value": projection_value["max_abs"]
            <= THRESHOLDS["fp64_value_abs"],
            "learned_projection_gradients": all(
                row["finite"] for row in projection_grads.values())
            and all(row["passed"] for row in projection_fd),
        },
        "finite_difference": finite_difference,
        "learned_projection": {
            "value": projection_value,
            "gradients": projection_grads,
            "finite_difference": projection_fd,
        },
    }


def run() -> dict:
    residual = residual_diagnostics()
    prefix = prefix_cancellation()
    values = value_fidelity()
    gradients = gradient_fidelity()
    checks = {
        "residual": all(residual["checks"].values()),
        "prefix_cancellation": all(prefix["checks"].values()),
        "value_fidelity": all(values["checks"].values()),
        "gradient_fidelity": all(gradients["checks"].values()),
    }
    return {
        "schema": "splot-T0088-numerics-v2",
        "thresholds": THRESHOLDS,
        "residual": residual,
        "prefix_cancellation": prefix,
        "value_fidelity": values,
        "gradient_fidelity": gradients,
        "checks": checks,
        "limitations": [
            "Synthetic authored tensors only; no corpus or learned quality.",
            "The prior-form reconstruction is a preserved failure oracle, not "
            "production code.",
            "Strong decay intentionally underflows causal influence to zero.",
            "CPU FP32/FP64 diagnostics; no CUDA extrapolation.",
        ],
        "status": "passed" if all(checks.values()) else "failed",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "checks": result["checks"]}, indent=2,
                     sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
