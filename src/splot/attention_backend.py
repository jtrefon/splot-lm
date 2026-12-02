"""T0078 opt-in exact FP32 IO-aware GQA backend.

The baseline ``splot.dense.GQA`` is untouched. ``attach_attention_backend``
replaces GQA modules on one model with a state-dict-compatible subclass that
forces PyTorch's memory-efficient fused FP32 SDPA kernel. No global monkeypatch
and no silent precision conversion.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .dense import GQA, _accum, rope


class ExactAttentionError(RuntimeError):
    pass


class BackendGQA(GQA):
    """Same parameters/state_dict as GQA; attention math uses forced SDPA."""

    def __init__(self, c, *, gated=False, backend=SDPBackend.EFFICIENT_ATTENTION):
        super().__init__(c, gated=gated)
        self._t0078_sdpa_backend = backend

    def forward(self, x, positions, plans, previous):
        if x.dtype != torch.float32:
            raise ExactAttentionError("exact backend requires FP32")
        if x.device.type != "cuda":
            raise ExactAttentionError("exact backend requires CUDA")
        c = self.c
        out = torch.zeros_like(x)
        next_rows = []
        for b, runs in enumerate(plans):
            final = previous[b]
            for indices, continuing in runs:
                ix = torch.tensor(indices, device=x.device)
                u = x[b, ix]
                n = len(indices)
                q = rope(self.q(u).view(n, c.q_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                k = rope(self.k(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                v = self.v(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1)
                if continuing:
                    if final is None:
                        raise ExactAttentionError("missing cache for continuing document")
                    k = torch.cat((final[0], k), dim=1)
                    v = torch.cat((final[1], v), dim=1)
                past = k.shape[1] - n
                group = c.q_heads // c.kv_heads
                qh = q.reshape(c.q_heads, n, c.head_dim)
                kh = k[:, None, :, :].expand(c.kv_heads, group, k.shape[1],
                                           c.head_dim).reshape(
                                               c.q_heads, k.shape[1], c.head_dim)
                vh = v[:, None, :, :].expand(c.kv_heads, group, v.shape[1],
                                           c.head_dim).reshape(
                                               c.q_heads, v.shape[1], c.head_dim)
                allowed = (torch.arange(k.shape[1], device=x.device)[None, :]
                           <= past + torch.arange(n, device=x.device)[:, None])
                with torch.autocast(device_type=x.device.type, enabled=False):
                    with sdpa_kernel([self._t0078_sdpa_backend]):
                        y = F.scaled_dot_product_attention(
                            qh.unsqueeze(0), kh.unsqueeze(0), vh.unsqueeze(0),
                            attn_mask=allowed, dropout_p=0.0,
                            is_causal=False).squeeze(0)
                y = y.reshape(c.q_heads, n, c.head_dim).transpose(0, 1).reshape(n, -1)
                if self.output_gate is not None:
                    y = y * self.output_gate(u).sigmoid()
                out[b, ix] = self.o(y).to(out.dtype)
                final = (k, v)
            next_rows.append(final)
        return out, tuple(next_rows)




class TiledGQA(GQA):
    """Bounded query-tiled reference math; same FP32 score/softmax order."""

    def __init__(self, c, *, gated=False, query_block=128):
        super().__init__(c, gated=gated)
        self.query_block = int(query_block)
        if self.query_block < 1:
            raise ExactAttentionError("invalid query block")

    def forward(self, x, positions, plans, previous):
        if x.dtype != torch.float32 or x.device.type != "cuda":
            raise ExactAttentionError("tiled backend requires FP32 CUDA")
        c = self.c
        out = torch.zeros_like(x)
        next_rows = []
        for b, runs in enumerate(plans):
            final = previous[b]
            for indices, continuing in runs:
                ix = torch.tensor(indices, device=x.device)
                u = x[b, ix]
                n = len(indices)
                q = rope(self.q(u).view(n, c.q_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                k = rope(self.k(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                v = self.v(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1)
                if continuing:
                    if final is None:
                        raise ExactAttentionError("missing cache for continuing document")
                    k = torch.cat((final[0], k), dim=1)
                    v = torch.cat((final[1], v), dim=1)
                past = k.shape[1] - n
                q = q.reshape(c.kv_heads, c.q_heads // c.kv_heads, n, c.head_dim)
                outputs = []
                for start in range(0, n, self.query_block):
                    end = min(n, start + self.query_block)
                    qb = q[:, :, start:end]
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        score = torch.einsum('hgtd,hsd->hgts', _accum(qb), _accum(k)) / math.sqrt(c.head_dim)
                        allowed = (torch.arange(k.shape[1], device=x.device)[None, :]
                                   <= past + torch.arange(start, end, device=x.device)[:, None])
                        prob = score.masked_fill(~allowed, float('-inf')).softmax(-1)
                        yb = torch.einsum('hgts,hsd->hgtd', prob, _accum(v)).to(x.dtype)
                    outputs.append(yb)
                y = torch.cat(outputs, dim=2).reshape(c.q_heads, n, c.head_dim).transpose(0, 1).reshape(n, -1)
                if self.output_gate is not None:
                    y = y * self.output_gate(u).sigmoid()
                out[b, ix] = self.o(y).to(out.dtype)
                final = (k, v)
            next_rows.append(final)
        return out, tuple(next_rows)

def attach_attention_backend(model, *, backend="efficient"):
    choices = {"efficient": SDPBackend.EFFICIENT_ATTENTION,
               "math": SDPBackend.MATH, "tiled": "tiled"}
    if backend not in choices:
        raise ExactAttentionError(f"unsupported backend: {backend}")
    if getattr(model, "_t0078_attention", None) is not None:
        raise ExactAttentionError("attention backend already attached")
    saved = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, GQA) or isinstance(module, BackendGQA):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if backend == "tiled":
            replacement = TiledGQA(module.c, gated=module.output_gate is not None)
        else:
            replacement = BackendGQA(module.c, gated=module.output_gate is not None,
                                    backend=choices[backend])
        replacement.load_state_dict(module.state_dict())
        replacement.to(next(module.parameters()).device)
        replacement.train(module.training)
        setattr(parent, attr, replacement)
        saved.append((parent, attr, module))
    if not saved:
        raise ExactAttentionError("no GQA modules found")
    model._t0078_attention = {"backend": backend, "saved": saved,
                              "calls": 0, "errors": 0}
    return model


def detach_attention_backend(model):
    state = getattr(model, "_t0078_attention", None)
    if state is None:
        raise ExactAttentionError("no attention backend attached")
    for parent, attr, original in state["saved"]:
        setattr(parent, attr, original)
    model._t0078_attention = None


def attention_backend_status(model):
    state = getattr(model, "_t0078_attention", None)
    if state is None:
        return {"attached": False}
    return {"attached": True, "backend": state["backend"],
            "modules": len(state["saved"]),
            "calls": state["calls"], "errors": state["errors"]}


def available_backends():
    """Actual forced-dispatch FP32 inventory on the current CUDA device."""
    result = {}
    if not torch.cuda.is_available():
        return {"cuda": False, "backends": result}
    q = torch.randn(2, 6, 17, 64, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION",
                 "CUDNN_ATTENTION", "MATH"):
        backend = getattr(SDPBackend, name)
        try:
            with torch.no_grad():
                with sdpa_kernel([backend]):
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            result[name] = {"available": True, "shape": list(y.shape),
                            "dtype": str(y.dtype)}
        except Exception as exc:  # explicit failure, never hidden fallback
            result[name] = {"available": False,
                            "error": f"{type(exc).__name__}: {exc}"}
    return {"cuda": True, "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda_version": torch.version.cuda,
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "backends": result}
