"""T0062 opt-in CUDA-graph replay for the exact GDN chunk64 delta kernel.

The graph pool captures the *same eager* ``delta_chunk64`` forward and backward
for a fixed sequence shape. Each graph owns independent static input/output
buffers, so one graph is never reused within a step. The pool is bounded and
falls back to eager execution for unsupported shapes, eval/no-grad, or when a
step exceeds the pool. Default SPLOT execution is unchanged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

import splot.gdn as gdn


class _DeltaCall(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, q, k, v, g, beta, state):
        return self.function(q, k, v, g, beta, state)


def graph_eligible(q, *, grad_enabled, index, pool_size, length, heads, dim):
    return (grad_enabled and index < pool_size and q.ndim == 3
            and q.shape[0] == length and q.shape[1] == heads
            and q.shape[2] == dim)


@dataclass
class DeltaGraphPool:
    """Bounded pool of fixed-shape delta graph callables."""

    length: int
    heads: int
    dim: int
    pool_size: int = 64
    device: str = "cuda"
    warmup_iters: int = 1
    original: Any = None
    graphs: list = field(default_factory=list)
    index: int = 0
    calls: int = 0
    graph_calls: int = 0
    fallback_calls: int = 0
    capture_seconds: float = 0.0
    steps: int = 0

    def __post_init__(self):
        if self.pool_size < 1 or min(self.length, self.heads, self.dim) < 1:
            raise ValueError("invalid graph pool dimensions")
        if torch.device(self.device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("delta graph pool requires CUDA")
        self.original = gdn.delta_chunk64
        started = time.perf_counter()
        for _ in range(self.pool_size):
            q = torch.randn(self.length, self.heads, self.dim,
                            device=self.device) * .2
            k = torch.randn(self.length, self.heads, self.dim,
                            device=self.device) * .2
            v = torch.randn(self.length, self.heads, self.dim,
                            device=self.device) * .2
            g = -torch.rand(self.length, self.heads, device=self.device) * .01
            beta = torch.rand(self.length, self.heads, device=self.device) * .5
            state = torch.randn(self.heads, self.dim, self.dim,
                                device=self.device) * .01
            args = [x.clone().requires_grad_()
                    for x in (q, k, v, g, beta, state)]
            self.graphs.append(torch.cuda.make_graphed_callables(
                _DeltaCall(self.original), tuple(args),
                num_warmup_iters=self.warmup_iters))
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - started

    def begin_step(self):
        self.index = 0
        self.steps += 1

    def __call__(self, q, k, v, g, beta, state):
        self.calls += 1
        if not graph_eligible(
                q, grad_enabled=torch.is_grad_enabled(), index=self.index,
                pool_size=len(self.graphs), length=self.length,
                heads=self.heads, dim=self.dim):
            self.fallback_calls += 1
            return self.original(q, k, v, g, beta, state)
        graph = self.graphs[self.index]
        self.index += 1
        self.graph_calls += 1
        out, final = graph(q, k, v, g, beta, state)
        # The graph owns static output buffers; clone before the next call.
        return out.clone(), final.clone()

    def stats(self):
        return {
            "schema": "splot-t0062-delta-graph-v1",
            "length": self.length,
            "heads": self.heads,
            "dim": self.dim,
            "pool_size": self.pool_size,
            "graphs": len(self.graphs),
            "capture_seconds": self.capture_seconds,
            "steps": self.steps,
            "calls": self.calls,
            "graph_calls": self.graph_calls,
            "fallback_calls": self.fallback_calls,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }


def enable(*, length=512, heads=6, dim=64, pool_size=64, device="cuda"):
    """Patch the module-level delta function and return the active pool."""
    pool = DeltaGraphPool(length=length, heads=heads, dim=dim,
                          pool_size=pool_size, device=device)
    gdn.delta_chunk64 = pool
    return pool


def disable(original=None):
    if original is None:
        raise ValueError("original delta function is required")
    gdn.delta_chunk64 = original
