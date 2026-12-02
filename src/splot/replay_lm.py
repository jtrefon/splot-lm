"""Experimental SPLOTLM R1 writer / R2 core-GQA reader.

Isolated reference only. R1 computes the core gated-GQA K/V bank; R2 computes
fresh Q and output gate from its own hidden state and reads the same bank. GDN
states, coda histories, MoE routes and native MTP/A2 outputs remain separate.
No cache continuation is claimed for the replay candidate in this prototype.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .dense import _accum, rope, segments
from .recurrent import RecurrentCache
from .sparse import SparseOutput, SPLOTLM
from .moe import balance_loss


class ReplaySPLOTLM(SPLOTLM):
    def __init__(self, config, *, replay=True):
        super().__init__(config)
        self.replay = bool(replay)
        self._replay_bank = None

    def _write_gqa(self, gqa, x, positions, plans):
        c = gqa.c
        out = torch.zeros_like(x)
        banks = {}
        final_rows = []
        for b, runs in enumerate(plans):
            final = None
            for run_index, (indices, _) in enumerate(runs):
                ix = torch.tensor(indices, device=x.device)
                u = x[b, ix]
                n = len(indices)
                k = rope(gqa.k(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                v = gqa.v(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1)
                q = rope(gqa.q(u).view(n, c.q_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    qr = q.reshape(c.kv_heads, c.q_heads // c.kv_heads, n, c.head_dim)
                    score = torch.einsum("hgtd,hsd->hgts", _accum(qr), _accum(k)) / math.sqrt(c.head_dim)
                    allowed = torch.arange(n, device=x.device)[None, :] <= torch.arange(n, device=x.device)[:, None]
                    prob = score.masked_fill(~allowed, float("-inf")).softmax(-1)
                    y = torch.einsum("hgts,hsd->hgtd", prob, _accum(v)).to(x.dtype)
                y = y.reshape(c.q_heads, n, c.head_dim).transpose(0, 1).reshape(n, -1)
                if gqa.output_gate is not None:
                    y = y * gqa.output_gate(u).sigmoid()
                out[b, ix] = gqa.o(y).to(out.dtype)
                banks[(b, run_index)] = (k, v)
                final = (k, v)
            final_rows.append(final)
        return out, tuple(final_rows), banks

    def _read_gqa(self, gqa, x, positions, plans, banks):
        c = gqa.c
        out = torch.zeros_like(x)
        for b, runs in enumerate(plans):
            for run_index, (indices, _) in enumerate(runs):
                ix = torch.tensor(indices, device=x.device)
                u = x[b, ix]
                n = len(indices)
                k, v = banks[(b, run_index)]
                q = rope(gqa.q(u).view(n, c.q_heads, c.head_dim).transpose(0, 1),
                         positions[b, ix], c.rope_theta)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    qr = q.reshape(c.kv_heads, c.q_heads // c.kv_heads, n, c.head_dim)
                    score = torch.einsum("hgtd,hsd->hgts", _accum(qr), _accum(k)) / math.sqrt(c.head_dim)
                    allowed = torch.arange(k.shape[1], device=x.device)[None, :] <= torch.arange(n, device=x.device)[:, None]
                    prob = score.masked_fill(~allowed, float("-inf")).softmax(-1)
                    y = torch.einsum("hgts,hsd->hgtd", prob, _accum(v)).to(x.dtype)
                y = y.reshape(c.q_heads, n, c.head_dim).transpose(0, 1).reshape(n, -1)
                if gqa.output_gate is not None:
                    y = y * gqa.output_gate(u).sigmoid()
                out[b, ix] = gqa.o(y).to(out.dtype)
        return out

    def forward(self, input_ids, document_ids, position_ids, valid, *, loops=None,
                readouts=None, offset2_depths=(), cache=None, use_cache=False):
        if not self.replay:
            return super().forward(input_ids, document_ids, position_ids, valid,
                                   loops=loops, readouts=readouts,
                                   offset2_depths=offset2_depths, cache=cache,
                                   use_cache=use_cache)
        if loops is None:
            loops = self.config.default_loops
        if loops != 2:
            raise ValueError("replay candidate requires R1/R2 (loops=2)")
        if cache is not None:
            raise ValueError("replay cache continuation is not implemented in this prototype")
        if use_cache:
            raise ValueError("replay cache is not implemented in this prototype")
        requested = (loops,) if readouts is None else tuple(sorted(set(readouts)))
        if requested != (1, 2):
            raise ValueError("replay candidate requires readouts (1,2)")
        if tuple(offset2_depths) != (1, 2):
            raise ValueError("replay candidate requires offset2 depths (1,2)")
        c = self.config
        if input_ids.ndim != 2 or not input_ids.numel() or any(
                t.shape != input_ids.shape for t in (document_ids, position_ids, valid)):
            raise ValueError("expected nonempty matching [B,T] tensors")
        if any(t.dtype != torch.long for t in (input_ids, document_ids, position_ids)) or valid.dtype != torch.bool:
            raise ValueError("expected int64 IDs and bool mask")
        if any(t.device != input_ids.device for t in (document_ids, position_ids, valid)):
            raise ValueError("metadata device mismatch")
        plans, rows = segments(document_ids, position_ids, valid, (None,) * input_ids.shape[0])
        z = self.embedding(input_ids)
        for i, block in enumerate(self.prelude):
            z, _ = block(z, position_ids, plans, (None,) * input_ids.shape[0])
        h = z
        logits, hidden = {}, {}
        routing = []
        bank = None
        for r in (1, 2):
            if r > 1:
                if c.injection == "additive":
                    h = h + (c.injection_strength / r) * z
                elif c.injection == "convex":
                    h = h + (c.injection_strength / r) * (z - h)
            if self.depth is not None:
                h = h + self.depth[r - 1]
            for i, block in enumerate(self.core):
                if i < 3:
                    y, state = block.attn(block.n1(h), position_ids, plans,
                                          (None,) * input_ids.shape[0])
                    h = h + c.gamma() * y
                    y, route = block.moe(block.n2(h), valid)
                    h = h + c.gamma() * y
                    if route is not None:
                        routing.append((("C", r, i), route))
                else:
                    n1 = block.n1(h)
                    if r == 1:
                        y, _, bank = self._write_gqa(block.attn, n1, position_ids, plans)
                    else:
                        y = self._read_gqa(block.attn, n1, position_ids, plans, bank)
                    h = h + c.gamma() * y
                    y, route = block.moe(block.n2(h), valid)
                    h = h + c.gamma() * y
                    if route is not None:
                        routing.append((("C", r, i), route))
            hidden[r] = h.masked_fill(~valid[..., None], 0)
            y = h
            for i, block in enumerate(self.coda):
                y, _ = block(y, position_ids, plans, (None,) * input_ids.shape[0])
            logits[r] = F.linear(self.norm(y), self.embedding.weight).masked_fill(~valid[..., None], 0)
        aux = {r: F.linear(self.offset_norm(self.offset_projection(hidden[r])),
                           self.embedding.weight).masked_fill(~valid[..., None], 0)
               for r in (1, 2)}
        return SparseOutput(logits, hidden, None, aux, balance_loss(routing),
                            routing=tuple(routing))

    def kv_stream_inventory(self):
        return {"r1_core_gqa_kv": 1, "r2_core_gqa_kv": 0,
                "removed_r2_stream": 1,
                "note": "core-only analytical count; GDN/coda streams unchanged"}

    def projection_mac_delta(self):
        c = self.config.dense
        return {"removed_r2_kv_macs": 2 * c.width * c.kv_heads * c.head_dim,
                "cache_bytes_per_token_fp32": 2 * c.kv_heads * c.head_dim * 4}


@dataclass(frozen=True)
class ReplayBank:
    """Immutable per-row current-document K/V bank with transactional replay."""
    owner: object
    config_id: str
    device: str
    dtype: str
    rows: tuple = ()

    def _validate(self):
        if not self.config_id or not isinstance(self.rows, tuple):
            raise ValueError("replay bank identity invalid")
        seen = set()
        for row, (document, positions, keys, values) in enumerate(self.rows):
            if row in seen or type(document) is not int or document < 0:
                raise ValueError("replay bank row identity invalid")
            seen.add(row)
            if not isinstance(positions, tuple) or any(
                    type(p) is not int or p < 0 for p in positions):
                raise ValueError("replay bank positions invalid")
            if tuple(positions) != tuple(range(len(positions))):
                raise ValueError("replay bank positions must start at zero")
            if keys.ndim != 3 or values.ndim != 3 or keys.shape != values.shape:
                raise ValueError("replay bank tensor shape invalid")
            if keys.device.type != self.device or values.device.type != self.device:
                raise ValueError("replay bank device mismatch")
            if str(keys.dtype) != self.dtype or str(values.dtype) != self.dtype:
                raise ValueError("replay bank dtype mismatch")
            if not bool(torch.isfinite(keys).all()) or not bool(torch.isfinite(values).all()):
                raise ValueError("replay bank nonfinite values")

    def append(self, row, document, positions, keys, values):
        self._validate()
        if type(row) is not int or not (0 <= row < 2):
            raise ValueError("replay bank row out of bounds")
        old = self.rows[row] if row < len(self.rows) else None
        if old is not None:
            if document != old[0] or positions != tuple(
                    range(len(old[1]), len(old[1]) + len(positions))):
                raise ValueError("replay bank append must continue current document")
            keys = torch.cat((old[2], keys), dim=1)
            values = torch.cat((old[3], values), dim=1)
            positions = old[1] + tuple(positions)
        rows = list(self.rows)
        while len(rows) <= row:
            rows.append(None)
        rows[row] = (document, tuple(positions), keys, values)
        out = ReplayBank(self.owner, self.config_id, self.device, self.dtype,
                         tuple(item for item in rows if item is not None))
        out._validate()
        return out

    def rollback(self, row, length):
        self._validate()
        if type(row) is not int or not (0 <= row < len(self.rows)):
            raise ValueError("replay bank row out of bounds")
        document, positions, keys, values = self.rows[row]
        if type(length) is not int or not (0 <= length < len(positions)):
            raise ValueError("replay bank rollback length invalid")
        rows = list(self.rows)
        rows[row] = (document, positions[:length], keys[:, :length].clone(),
                     values[:, :length].clone())
        return ReplayBank(self.owner, self.config_id, self.device, self.dtype,
                          tuple(rows))
