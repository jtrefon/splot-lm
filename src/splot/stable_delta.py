"""Stable delta-rule mixer reference (GDN-2 and KDA+).

Paper mapping (read 2026-12-02):
  * Gated DeltaNet-2, arXiv:2605.22791v2 (6 Nov 2026), Eqs. 8-12 and App. A.
  * KDA+, arXiv:2611.34051v3 (30 Nov 2026), Eqs. 11-18 and App. A/C.

The module is intentionally isolated from the baseline GDN implementation.  It
provides:

* a tokenwise GDN-2 reference;
* a tokenwise KDA+ reference with symmetric erase and decay-regulated residual
  writing;
* a chunkwise KDA+ reference following the paper's DPLR/WY equations;
* spectral-norm and no-write amplification diagnostics for the GDN-2
  asymmetric erase versus the KDA+ symmetric erase.

All recurrences use the repository's existing state orientation:
``state[h, key, value]`` and ``output = state.T @ query``.
"""
from __future__ import annotations

import math
import torch

Tensor = torch.Tensor


class StableDeltaError(ValueError):
    pass


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise StableDeltaError(detail)


class _SafeSqrt(torch.autograd.Function):
    """sqrt on x>=0 with a defined zero derivative at the endpoint.

    The recurrence is unchanged for x>=0 (sqrt(0)=0).  At x=0 the derivative
    is prospectively defined as zero instead of returning the infinite
    mathematical derivative, avoiding hidden nonfinite gate gradients.
    """

    @staticmethod
    def forward(ctx, value: Tensor) -> Tensor:
        ctx.save_for_backward(value)
        return torch.sqrt(value.clamp_min(0))

    @staticmethod
    def backward(ctx, gradient: Tensor):
        value, = ctx.saved_tensors
        safe = value.clamp_min(torch.finfo(value.dtype).tiny)
        derivative = torch.where(value > 0, 0.5 / torch.sqrt(safe),
                                 torch.zeros_like(value))
        return gradient * derivative


def safe_sqrt(value: Tensor) -> Tensor:
    _require(isinstance(value, torch.Tensor), "sqrt input must be a tensor")
    _require(torch.isfinite(value).all().item(), "sqrt input must be finite")
    return _SafeSqrt.apply(value)


def _decay_residual_unchecked(g: Tensor) -> Tensor:
    return _SafeSqrt.apply(-torch.expm1(2.0 * g))


def decay_residual(g: Tensor) -> Tensor:
    """``sqrt(1-exp(2g))`` for ``g<=0`` without near-zero cancellation.

    ``-expm1(2g)`` is algebraically identical to ``1-exp(g)^2`` but evaluates
    the small difference directly, so FP32 retains the residual for tiny
    ``|g|``.  The valid mathematical domain is ``g<=0``; a positive log-decay
    is rejected rather than clamped.  The endpoint ``g=0`` maps to zero and
    inherits :func:`safe_sqrt`'s prospectively defined zero derivative.
    """
    _require(isinstance(g, torch.Tensor), "decay must be a tensor")
    _require(torch.isfinite(g).all().item(), "decay must be finite")
    _require((g <= 0).all().item(), "log-decay must be non-positive")
    return _decay_residual_unchecked(g)


def _check_inputs(q: Tensor, k: Tensor, v: Tensor, g: Tensor,
                  b: Tensor, w: Tensor, state: Tensor,
                  *, dv: int | None = None) -> None:
    for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g), ("b", b),
                         ("w", w)):
        _require(isinstance(tensor, torch.Tensor), f"{name} must be a tensor")
        _require(tensor.ndim in (2, 3), f"{name} must be [H,D] or [T,H,D]")
        _require(torch.isfinite(tensor).all().item(),
                 f"{name} must be finite")
    dtypes = {tensor.dtype for tensor in (q, k, v, g, b, w, state)}
    _require(len(dtypes) == 1, "all recurrence tensors must share one dtype")
    _require(q.shape == k.shape == g.shape == b.shape,
             "q/k/g/b shapes must match")
    _require(v.shape[:-1] == q.shape[:-1] and w.shape == v.shape,
             "v/w value shapes must match")
    _require(q.shape[-2] > 0 and q.shape[-1] > 0,
             "nonempty head/channel required")
    _require(v.shape[-1] > 0, "nonempty value width required")
    expected_dv = v.shape[-1] if dv is None else dv
    _require(w.shape[-1] == expected_dv, "write gate value width mismatch")
    _require(torch.isfinite(state).all().item(), "state must be finite")
    _require(state.shape == (q.shape[-2], q.shape[-1], expected_dv),
             "state shape must be [H,Dk,Dv]")
    _require((g <= 0).all().item(), "log-decay must be non-positive")
    _require(((b >= 0) & (b <= 1)).all().item(),
             "erase gate must lie in [0,1]")
    _require(((w >= 0) & (w <= 1)).all().item(),
             "write gate must lie in [0,1]")

def gdn2_step(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
              w: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
    """One GDN-2 update (paper Eq. 10) with state [H,Dk,Dv]."""
    _check_inputs(q, k, v, g, b, w, state)
    decayed = g.exp()[:, :, None] * state
    e = b * k
    read = torch.einsum("hk,hkv->hv", e, decayed)
    z = w * v
    next_state = decayed - torch.einsum("hk,hv->hkv", k, read) \
        + torch.einsum("hk,hv->hkv", k, z)
    output = torch.einsum("hk,hkv->hv", q, next_state)
    return output, next_state


def kda_plus_step(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
                  w: Tensor, state: Tensor, *,
                  residual: bool = True) -> tuple[Tensor, Tensor]:
    """One KDA+ update (paper Eq. 14) with state [H,Dk,Dv]."""
    _check_inputs(q, k, v, g, b, w, state)
    return _kda_plus_step(q, k, v, g, b, w, state, residual=residual)


def _kda_plus_step(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
                   w: Tensor, state: Tensor, *,
                   residual: bool = True) -> tuple[Tensor, Tensor]:
    decayed = g.exp()[:, :, None] * state
    u = _SafeSqrt.apply(b) * k
    if residual:
        r = _decay_residual_unchecked(g) * (k - u)
    else:
        r = torch.zeros_like(u)
    read = torch.einsum("hk,hkv->hv", u, decayed)
    z = w * v
    write_key = u + r
    next_state = decayed - torch.einsum("hk,hv->hkv", u, read) \
        + torch.einsum("hk,hv->hkv", write_key, z)
    output = torch.einsum("hk,hkv->hv", q, next_state)
    return output, next_state


def gdn2_scan(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
              w: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
    outputs = []
    current = state
    for index in range(q.shape[0]):
        out, current = gdn2_step(q[index], k[index], v[index], g[index],
                                 b[index], w[index], current)
        outputs.append(out)
    return torch.stack(outputs), current


def kda_plus_scan(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
                  w: Tensor, state: Tensor, *,
                  residual: bool = True) -> tuple[Tensor, Tensor]:
    _check_inputs(q, k, v, g, b, w, state)
    outputs = []
    current = state
    for index in range(q.shape[0]):
        out, current = _kda_plus_step(
            q[index], k[index], v[index], g[index], b[index], w[index],
            current, residual=residual)
        outputs.append(out)
    return torch.stack(outputs), current


def _solve_unit_lower(matrix: Tensor, rhs: Tensor) -> Tensor:
    """Solve ``(I + lower) X = rhs`` with a unit-diagonal lower matrix."""
    return torch.linalg.solve_triangular(matrix, rhs, upper=False,
                                        unitriangular=True)


def _kda_plus_chunk_one(q: Tensor, k: Tensor, v: Tensor, g: Tensor,
                        b: Tensor, w: Tensor, state: Tensor, *,
                        residual: bool = True,
                        validate: bool = True) -> tuple[Tensor, Tensor]:
    """One KDA+ chunk using log-domain causal segment sums.

    This is algebraically the paper's WY chunk form, but never forms
    ``gamma_i``-division factors or subtracts two large cumulative prefixes.
    Pairwise decay is the direct causal segment sum
    ``exp(sum_{t=j+1..i} g_t)`` for ``i >= j``, so a long strong-decay prefix
    cannot erase a small local difference.  Strong decay underflows to zero
    (its true causal contribution) instead of overflowing a reciprocal.
    """
    if validate:
        _check_inputs(q, k, v, g, b, w, state)
    c, h, dk = q.shape
    dv = v.shape[2]
    _require(c <= 512, "chunk length is unreasonably large")
    outputs = []
    final = state
    indices = torch.arange(c, device=q.device)
    causal = indices[:, None] > indices[None, :]
    zero_tail = g.new_zeros((1, dk))
    for head in range(h):
        qh = q[:, head]
        kh = k[:, head]
        vh = v[:, head]
        gh = g[:, head]
        bh = b[:, head]
        wh = w[:, head]
        log_decay = torch.cumsum(gh, dim=0)
        uh = _SafeSqrt.apply(bh) * kh
        rh = (_decay_residual_unchecked(gh) * (kh - uh)
              if residual else torch.zeros_like(uh))
        zh = wh * vh
        # segment[i, j] = sum_{t=j+1..i} g_t for i>=j and 0 otherwise.
        # Cumulating only the causally eligible terms avoids both the
        # reciprocal overflow and the large-prefix subtraction cancellation.
        segment = torch.cumsum(gh[:, None, :] * causal[..., None], dim=0)
        pair = torch.exp(segment)
        lower_uu = torch.tril(
            torch.einsum("ijd,id,jd->ij", pair, uh, uh), -1)
        lower_ur = torch.tril(
            torch.einsum("ijd,id,jd->ij", pair, uh, rh), -1)
        eye = torch.eye(c, dtype=q.dtype, device=q.device)
        delta = _solve_unit_lower(
            eye + lower_uu,
            (eye - lower_ur) @ zh
            - (log_decay.exp() * uh) @ state[head])
        # Exclusive suffix sum: tail_log[j] = sum_{t=j+1..C-1} g_t.
        suffix = torch.cumsum(gh.flip(0), dim=0).flip(0)
        tail_log = torch.cat((suffix[1:], zero_tail), dim=0)
        tail_decay = torch.exp(tail_log)
        u_tail = tail_decay * uh
        r_tail = tail_decay * rh
        final_head = log_decay[-1].exp()[:, None] * state[head] \
            + u_tail.transpose(0, 1) @ delta \
            + r_tail.transpose(0, 1) @ zh
        p_u = torch.tril(
            torch.einsum("ijd,id,jd->ij", pair, qh, uh))
        p_r = torch.tril(
            torch.einsum("ijd,id,jd->ij", pair, qh, rh))
        out = (log_decay.exp() * qh) @ state[head] \
            + p_u @ delta + p_r @ zh
        outputs.append(out)
        if head == 0:
            final = final_head.unsqueeze(0)
        else:
            final = torch.cat((final, final_head.unsqueeze(0)), dim=0)
    return torch.stack(outputs, dim=1), final

def kda_plus_chunk(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
                   w: Tensor, state: Tensor, *, chunk_size: int = 64,
                   residual: bool = True) -> tuple[Tensor, Tensor]:
    """Compose the KDA+ paper chunk algorithm over consecutive chunks."""
    _require(type(chunk_size) is int and 1 <= chunk_size <= 512,
             "invalid chunk size")
    # Validate the whole sequence once: the measured fast path must not
    # synchronize per chunk/token, while entry validation is still complete.
    _check_inputs(q, k, v, g, b, w, state)
    outputs = []
    current = state
    for start in range(0, q.shape[0], chunk_size):
        end = min(start + chunk_size, q.shape[0])
        out, current = _kda_plus_chunk_one(
            q[start:end], k[start:end], v[start:end], g[start:end],
            b[start:end], w[start:end], current, residual=residual,
            validate=False)
        outputs.append(out)
    return torch.cat(outputs, dim=0), current


def kda_plus_chunk64(q: Tensor, k: Tensor, v: Tensor, g: Tensor, b: Tensor,
                     w: Tensor, state: Tensor, *,
                     residual: bool = True) -> tuple[Tensor, Tensor]:
    return kda_plus_chunk(q, k, v, g, b, w, state, chunk_size=64,
                          residual=residual)


# ---------------------------------------------------------------------------
# Stability diagnostics


def gdn2_erase(k: Tensor, b: Tensor) -> Tensor:
    """``I - k (b*z*k)^T`` for unit-norm k, shape [D]."""
    _require(k.ndim == 1 and b.shape == k.shape, "erase inputs must be [D]")
    _require(torch.isfinite(k).all().item()
             and torch.isfinite(b).all().item(), "erase inputs must be finite")
    _require(abs(float(k.norm().item()) - 1.0) < 1e-5,
             "key must have unit norm")
    _require(((b >= 0) & (b <= 1)).all().item(),
             "erase gate must lie in [0,1]")
    return torch.eye(k.numel(), dtype=k.dtype, device=k.device) \
        - torch.outer(k, b * k)


def kda_plus_erase(k: Tensor, b: Tensor) -> Tensor:
    """``I - u u^T`` with ``u=sqrt(b)*k`` for unit-norm k."""
    _require(k.ndim == 1 and b.shape == k.shape, "erase inputs must be [D]")
    _require(abs(float(k.norm().item()) - 1.0) < 1e-5,
             "key must have unit norm")
    _require(((b >= 0) & (b <= 1)).all().item(),
             "erase gate must lie in [0,1]")
    u = safe_sqrt(b) * k
    return torch.eye(k.numel(), dtype=k.dtype, device=k.device) \
        - torch.outer(u, u)


def asymmetric_erase_norm(k: Tensor, b: Tensor) -> float:
    """Paper Theorem 3.1 closed form for ``||I-k(b*k)^T||_2``."""
    _require(k.ndim == 1 and b.shape == k.shape, "erase inputs must be [D]")
    _require(abs(float(k.norm().item()) - 1.0) < 1e-5,
             "key must have unit norm")
    a = b * k
    mu = float(torch.dot(k, a).item())
    shear = float(torch.linalg.vector_norm(a - mu * k).item())
    value = (math.sqrt(mu * mu + shear * shear)
             + math.sqrt((2.0 - mu) ** 2 + shear * shear)) / 2.0
    return value


def operator_norm(matrix: Tensor) -> float:
    _require(matrix.ndim == 2, "operator must be a matrix")
    return float(torch.linalg.svdvals(matrix)[0].item())


def paper_adversarial_sequence(*, steps: int = 20,
                               dtype: torch.dtype = torch.float64
                               ) -> dict:
    """Deterministic KDA+ Appendix A.2 no-write amplification example."""
    _require(type(steps) is int and steps >= 2, "steps must be >= 2")
    d_value = 0.99
    key_a = torch.tensor([2.0, 1.0], dtype=dtype) / math.sqrt(5.0)
    key_b = torch.tensor([1.0, 2.0], dtype=dtype) / math.sqrt(5.0)
    b_a = torch.tensor([1.0, 4.0], dtype=dtype) / 5.0
    b_b = torch.tensor([4.0, 1.0], dtype=dtype) / 5.0
    initial = torch.tensor([7.0, -(1.0 + 5.0 * math.sqrt(2.0))],
                           dtype=dtype)
    initial = initial / math.sqrt(100.0 + 10.0 * math.sqrt(2.0))
    lambda_value = (d_value ** 2) * (19.0 + 6.0 * math.sqrt(2.0)) / 25.0
    gdn = torch.zeros((1, 2, 1), dtype=dtype)
    kda = torch.zeros((1, 2, 1), dtype=dtype)
    gdn[:, :, 0] = initial
    kda[:, :, 0] = initial
    gdn_norms = [float(torch.linalg.matrix_norm(gdn[0]).item())]
    kda_norms = [float(torch.linalg.matrix_norm(kda[0]).item())]
    for index in range(steps - 1):
        use_a = index % 2 == 0
        key = key_a if use_a else key_b
        erase = b_a if use_a else b_b
        q_t = torch.zeros((1, 1, 2), dtype=dtype)
        k_t = key.reshape(1, 1, 2)
        v_t = torch.zeros((1, 1, 1), dtype=dtype)
        g_t = torch.full((1, 1, 2), math.log(d_value), dtype=dtype)
        b_t = erase.reshape(1, 1, 2)
        w_t = torch.full((1, 1, 1), 0.5, dtype=dtype)
        _, gdn = gdn2_scan(q_t, k_t, v_t, g_t, b_t, w_t, gdn)
        _, kda = kda_plus_scan(q_t, k_t, v_t, g_t, b_t, w_t, kda)
        gdn_norms.append(float(torch.linalg.matrix_norm(gdn[0]).item()))
        kda_norms.append(float(torch.linalg.matrix_norm(kda[0]).item()))
    return {
        "steps": steps,
        "dtype": str(dtype).replace("torch.", ""),
        "d": d_value,
        "lambda": lambda_value,
        "gdn2_norms": gdn_norms,
        "kda_plus_norms": kda_norms,
        "gdn2_final_over_initial": gdn_norms[-1] / gdn_norms[0],
        "kda_plus_final_over_initial": kda_norms[-1] / kda_norms[0],
        "theoretical_final_over_initial": lambda_value ** ((steps - 1) / 2),
    }
