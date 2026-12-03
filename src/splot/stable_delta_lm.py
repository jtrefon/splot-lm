"""Opt-in SPLOT model with the KDA+ stable delta-rule mixer.

The baseline ``SPLOTLM`` and its I0/GQA/GDN defaults are untouched.  This module
replaces only the three GDN core token mixers with :class:`StableDeltaMixer`
while preserving the existing hybrid 2/4/2 topology, packed document/position
semantics, recurrent R1/R2 loops, sparse MoE routes/balance and native MTP/A2
objective.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from .dense import RMSNorm, _accum
from .sparse import SPLOTLM
from .stable_delta import kda_plus_chunk64, kda_plus_scan


class StableDeltaMixer(nn.Module):
    """Packed causal KDA+ token mixer with an independent recurrent state."""

    ALGORITHMS = ("scan", "chunk64")

    def __init__(self, c, *, algorithm: str = "scan",
                 residual: bool = True):
        super().__init__()
        if algorithm not in self.ALGORITHMS:
            raise ValueError("unknown stable delta algorithm")
        self.algorithm = algorithm
        self.residual = bool(residual)
        self.c = c
        self.heads, self.dim = c.q_heads, c.head_dim
        self.width = self.heads * self.dim
        d, h, w = c.width, self.heads, self.width
        self.q = nn.Linear(d, w, bias=False)
        self.k = nn.Linear(d, w, bias=False)
        self.v = nn.Linear(d, w, bias=False)
        self.z = nn.Linear(d, w, bias=False)
        self.f = nn.Linear(d, w, bias=False)
        self.b_gate = nn.Linear(d, w, bias=False)
        self.w_gate = nn.Linear(d, w, bias=False)
        self.o = nn.Linear(w, d, bias=False)
        self.conv = nn.Parameter(torch.empty(4, 3 * w))
        self.log_A = nn.Parameter(torch.empty(h))
        self.dt_bias = nn.Parameter(torch.empty(h, self.dim))
        self.norm = RMSNorm(self.dim, c.eps)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=c.init_std)
        nn.init.uniform_(self.conv, -0.5, 0.5)
        with torch.no_grad():
            self.log_A.uniform_(1.0, 16.0).log_()
            dt = torch.empty_like(self.dt_bias).uniform_(
                math.log(0.001), math.log(0.1)).exp()
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def decay_log(self, x: torch.Tensor) -> torch.Tensor:
        """Paper decay mapping ``-exp(log_A)*softplus(f(x)+dt_bias)``."""
        if x.ndim != 2 or x.shape[1] != self.c.width:
            raise ValueError("expected [T,d_model] decay input")
        projected = _accum(self.f(x)).reshape(-1, self.heads, self.dim)
        rate = _accum(self.log_A).exp()[None, :, None]
        return -rate * F.softplus(
            projected + _accum(self.dt_bias)[None, :, :])

    def run(self, x: torch.Tensor, previous, *, algorithm: str | None = None):
        """One contiguous valid document run; previous=(state,conv-history)."""
        algorithm = self.algorithm if algorithm is None else algorithm
        if algorithm not in self.ALGORITHMS:
            raise ValueError("unknown stable delta algorithm")
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != self.c.width:
            raise ValueError("expected nonempty [T,d_model] input")
        if not torch.isfinite(x).all().item():
            raise ValueError("model input must be finite")
        raw = torch.cat((self.q(x), self.k(x), self.v(x)), dim=-1)
        if previous is None:
            state = _accum(raw).new_zeros(self.heads, self.dim, self.dim)
            history = raw.new_zeros(3, 3 * self.width)
        else:
            if not isinstance(previous, tuple) or len(previous) != 2:
                raise ValueError("previous state must be (state, history)")
            state, history = previous
            if state.shape != (self.heads, self.dim, self.dim):
                raise ValueError("stable delta state shape mismatch")
            if history.shape != (3, 3 * self.width):
                raise ValueError("stable delta convolution history mismatch")
            if state.dtype != raw.dtype or history.dtype != raw.dtype:
                raise ValueError("stable delta state/history dtype mismatch")
            if state.device != raw.device or history.device != raw.device:
                raise ValueError("stable delta state/history device mismatch")
            if not bool(torch.isfinite(state).all()):
                raise ValueError("stable delta state must be finite")
            if not bool(torch.isfinite(history).all()):
                raise ValueError("stable delta convolution history must be finite")
        window = torch.cat((history, raw), dim=0)
        conv = F.silu((window.unfold(0, 4, 1) * self.conv.T).sum(-1)).to(
            raw.dtype)
        q, k, v = (_accum(y.reshape(-1, self.heads, self.dim))
                   for y in conv.split(self.width, dim=-1))
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) \
            / math.sqrt(self.dim)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = self.decay_log(x)
        erase = _accum(self.b_gate(x)).reshape(
            -1, self.heads, self.dim).sigmoid()
        write = _accum(self.w_gate(x)).reshape(
            -1, self.heads, self.dim).sigmoid()
        with torch.autocast(device_type=x.device.type, enabled=False):
            if algorithm == "scan":
                out, state = kda_plus_scan(
                    q, k, v, g, erase, write, state,
                    residual=self.residual)
            elif algorithm == "chunk64":
                out, state = kda_plus_chunk64(
                    q, k, v, g, erase, write, state,
                    residual=self.residual)
            else:
                raise ValueError("unknown stable delta algorithm")
        z = F.silu(self.z(x).reshape(-1, self.heads, self.dim))
        y = self.o((self.norm(out) * z).reshape(-1, self.width).to(x.dtype))
        return y, (state, window[-3:].clone())

    def forward(self, x, positions, plans, previous):
        out = torch.zeros_like(x)
        states = []
        for batch, runs in enumerate(plans):
            final = previous[batch]
            for indices, continuing in runs:
                index = torch.tensor(indices, device=x.device)
                if continuing and final is None:
                    raise ValueError("missing stable delta prefix state")
                y, final = self.run(x[batch, index],
                                    final if continuing else None)
                out[batch, index] = y.to(out.dtype)
            states.append(final)
        return out, tuple(states)


class StableDeltaLM(SPLOTLM):
    """SPLOTLM with three KDA+ core mixers and all other paths unchanged."""

    def __init__(self, config, *, expert_intermediate=None,
                 algorithm: str | None = None, residual: bool = True):
        super().__init__(config, expert_intermediate=expert_intermediate)
        self.mixer_algorithm = (config.gdn_algorithm if algorithm is None
                                else algorithm)
        self.residual_write = bool(residual)
        if self.mixer_algorithm not in StableDeltaMixer.ALGORITHMS:
            raise ValueError("unknown stable delta algorithm")
        for block in self.core[:3]:
            block.attn = StableDeltaMixer(
                config.dense, algorithm=self.mixer_algorithm,
                residual=self.residual_write)
        # Cache identity must describe the mixer actually installed, not the
        # config default overridden by ``algorithm=``.  RecurrentLM validates
        # cache.algorithm against self.config.gdn_algorithm.
        self.config = replace(config, gdn_algorithm=self.mixer_algorithm)

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())
