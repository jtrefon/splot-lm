#!/usr/bin/env python3
"""Opt-in split embedding layout for the T0093 footprint study.

PyTorch's MPS allocator places any allocation above the small-pool threshold in
a multi-hundred-MB large-pool segment.  The actual Nano R2 model has exactly one
parameter above that threshold: the 25,165,824-byte 16384x384 embedding.  This
module replaces that parameter with row-block parameters below the threshold,
so the model can be moved to MPS without ever creating the large-pool segment.

The layout is value- and semantics-preserving: token lookup selects exactly one
row block and the output projection concatenates independent vocabulary-row
dot products.  ``weight`` remains available for compatibility with the
reference model forward, but the long-context runner uses ``forward_split`` and
``project_split`` so it never materialises the full 25 MB tensor.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from splot.gdn import delta_chunk, delta_scan

DEFAULT_MAX_CHUNK_BYTES = 6 * 1024 * 1024


class SplitEmbedding(nn.Module):
    """Row-block embedding with exact lookup and vocabulary projection."""

    def __init__(self, chunks):
        super().__init__()
        if not chunks:
            raise ValueError("at least one embedding chunk is required")
        width = chunks[0].shape[1]
        rows = chunks[0].shape[0]
        if rows <= 0 or width <= 0:
            raise ValueError("embedding chunks must be non-empty")
        if any(chunk.ndim != 2 or chunk.shape[1] != width
               for chunk in chunks):
            raise ValueError("embedding chunks must share a width")
        if any(chunk.shape[0] <= 0 or chunk.shape[0] > rows
               for chunk in chunks):
            raise ValueError("chunk rows must be positive and no larger "
                             "than the first chunk")
        if any(chunk.shape[0] != rows for chunk in chunks[:-1]):
            raise ValueError("only the final chunk may be short")
        torch_dtype = chunks[0].dtype
        if any(chunk.dtype != torch_dtype for chunk in chunks):
            raise ValueError("embedding chunks must share a dtype")
        self.chunks = nn.ParameterList(
            [nn.Parameter(chunk.detach().clone()) for chunk in chunks])
        self.rows = rows
        self.width = width
        self.vocab = sum(chunk.shape[0] for chunk in chunks)

    @property
    def weight(self):
        """Compatibility view for the reference model forward (allocates)."""
        return torch.cat([chunk for chunk in self.chunks], 0)

    def forward_split(self, input_ids):
        if input_ids.dtype != torch.long:
            raise ValueError("embedding ids must be int64")
        if input_ids.numel() == 0:
            return torch.empty((*input_ids.shape, self.width),
                               dtype=self.chunks[0].dtype,
                               device=input_ids.device)
        minimum = int(input_ids.min())
        maximum = int(input_ids.max())
        if minimum < 0 or maximum >= self.vocab:
            raise IndexError(
                f"embedding id outside [0, {self.vocab}): "
                f"min={minimum}, max={maximum}")
        out = torch.empty((*input_ids.shape, self.width),
                          dtype=self.chunks[0].dtype, device=input_ids.device)
        assigned = 0
        for index, chunk in enumerate(self.chunks):
            start = index * self.rows
            stop = start + chunk.shape[0]
            mask = (input_ids >= start) & (input_ids < stop)
            count = int(mask.sum())
            if count:
                selected = input_ids[mask] - start
                out[mask] = F.embedding(selected, chunk)
                assigned += count
        if assigned != input_ids.numel():
            raise RuntimeError("split embedding left rows unassigned")
        return out

    def project_split(self, hidden):
        return torch.cat([F.linear(hidden, chunk) for chunk in self.chunks],
                         dim=-1)

    def extra_repr(self):
        return f"rows={self.rows}, width={self.width}, chunks={len(self.chunks)}"


@dataclass(frozen=True)
class SplitEmbeddingInfo:
    rows_per_chunk: int
    chunks: int
    max_chunk_bytes: int
    total_bytes: int
    width: int
    vocab: int


def split_embedding_(model, max_chunk_bytes=DEFAULT_MAX_CHUNK_BYTES):
    """Replace ``model.embedding`` with sub-threshold row blocks in place."""
    embedding = getattr(model, "embedding", None)
    if embedding is None or not hasattr(embedding, "weight"):
        raise ValueError("model has no embedding weight")
    weight = embedding.weight.detach()
    if weight.ndim != 2:
        raise ValueError("embedding weight must be 2-D")
    vocab, width = weight.shape
    element = weight.element_size()
    rows = max(1, int(max_chunk_bytes // max(1, width * element)))
    rows = min(rows, vocab)
    chunks = [weight[start:min(start + rows, vocab)].clone()
              for start in range(0, vocab, rows)]
    model.embedding = SplitEmbedding(chunks)
    return SplitEmbeddingInfo(
        rows_per_chunk=rows,
        chunks=len(chunks),
        max_chunk_bytes=max(chunk.numel() * chunk.element_size()
                            for chunk in chunks),
        total_bytes=sum(chunk.numel() * chunk.element_size()
                        for chunk in chunks),
        width=width,
        vocab=vocab)


def install_bounded_gdn_conv():
    """Replace GDN's 4-wide unfold with four bounded shifted products.

    The protected architecture module is not edited.  The replacement computes
    the same four-tap convolution in the same tap order without materialising
    an ``[T, 4, 3*width]`` temporary.  Returns the original method so callers
    can restore it.
    """
    import math
    from splot.dense import _accum
    from splot.gdn import GatedDeltaNet

    original = GatedDeltaNet.run

    def bounded_run(self, x, previous, *, algorithm=None):
        algorithm = self.algorithm if algorithm is None else algorithm
        if algorithm not in self.ALGORITHMS:
            raise ValueError("unknown delta algorithm")
        if algorithm == "chunk64":
            self._require_fp32_chunk64(x, previous)
        raw = torch.cat((self.q(x), self.k(x), self.v(x)), dim=-1)
        if previous is None:
            state = _accum(raw).new_zeros(self.heads, self.dim, self.dim)
            history = raw.new_zeros(3, 3 * self.width)
        else:
            state, history = previous
        window = torch.cat((history, raw), dim=0)
        taps = window.shape[0] - 3
        accumulation = window[0:taps] * self.conv[0]
        accumulation = accumulation + window[1:1 + taps] * self.conv[1]
        accumulation = accumulation + window[2:2 + taps] * self.conv[2]
        accumulation = accumulation + window[3:3 + taps] * self.conv[3]
        conv = F.silu(accumulation).to(raw.dtype)
        q, k, v = (_accum(y.reshape(-1, self.heads, self.dim))
                   for y in conv.split(self.width, dim=-1))
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) \
            / math.sqrt(self.dim)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = -_accum(self.log_A).exp() * F.softplus(
            _accum(self.a(x)) + _accum(self.dt_bias))
        beta = _accum(self.b(x)).sigmoid()
        with torch.autocast(device_type=x.device.type, enabled=False):
            if algorithm == "scan":
                out, state = delta_scan(q, k, v, g, beta, state)
            elif algorithm == "chunk":
                out, state = delta_chunk(q, k, v, g, beta, state)
            elif algorithm == "chunk64":
                out, state = self._delta_chunk64(q, k, v, g, beta, state)
            else:
                raise ValueError("unknown delta algorithm")
        z = F.silu(self.z(x).reshape(-1, self.heads, self.dim))
        y = self.o((self.norm(out) * z).reshape(-1, self.width).to(x.dtype))
        return y, (state, window[-3:].clone())

    GatedDeltaNet.run = bounded_run
    return original
