"""Experimental SPLOT wrapper: one early conditional-memory injection.

Isolated from the default model.  The base SPLOT forward, native MTP readouts,
recurrent cache ownership and document segmentation remain the reference path;
memory is optional and supplied as explicit causal row IDs/masks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .conditional_memory import ConditionalMemory, MemoryConfig
from .mtp import MTPLM, MTPOutput
from .recurrent import RecurrentCache
from .dense import segments


class MemoryMTPLM(MTPLM):
    def __init__(self, config, memory_config: MemoryConfig | None = None):
        super().__init__(config)
        self.memory = ConditionalMemory(
            memory_config or MemoryConfig(d=config.dense.width))

    def parameter_count(self):
        return super().parameter_count() + self.memory.parameter_count()

    def forward(self, input_ids, document_ids, position_ids, valid, *,
                loops=None, readouts=None, offset2_depths=(), cache=None,
                use_cache=False, memory_rows=None, memory_valid=None):
        c = self.config
        loops = c.default_loops if loops is None else loops
        if not isinstance(loops, int) or isinstance(loops, bool) or not 1 <= loops <= c.max_loops:
            raise ValueError("invalid requested depth")
        requested = (loops,) if readouts is None else tuple(readouts)
        if (not requested or any(not isinstance(r, int) or isinstance(r, bool)
                                 or not 1 <= r <= loops for r in requested)):
            raise ValueError("invalid readout depths")
        requested = tuple(sorted(set(requested)))
        depths = tuple(offset2_depths)
        if any(type(r) is not int or r not in requested for r in depths):
            raise ValueError("offset-2 depths must be selected NTP readouts")
        if input_ids.ndim != 2 or not input_ids.numel() or any(
                t.shape != input_ids.shape for t in
                (document_ids, position_ids, valid)):
            raise ValueError("expected nonempty matching [B,T] tensors")
        if any(t.dtype != torch.long for t in
               (input_ids, document_ids, position_ids)) or valid.dtype != torch.bool:
            raise ValueError("expected int64 IDs and bool mask")
        if any(t.device != input_ids.device for t in
               (document_ids, position_ids, valid)):
            raise ValueError("metadata device mismatch")
        if cache is not None and not use_cache:
            raise ValueError("cache requires use_cache")
        if use_cache and (self.training or torch.is_grad_enabled()):
            raise ValueError("cache requires eval and no_grad/inference_mode")
        b = input_ids.shape[0]
        keys = ([("P", 0, i) for i in range(c.prelude)] +
                [("C", r, i) for r in range(1, loops + 1) for i in range(c.core)] +
                [("Q", r, i) for r in requested for i in range(c.coda)])
        previous = {} if cache is None else dict(cache.states)
        if cache is not None and (
                cache.owner is not self._cache_owner or len(cache.rows) != b
                or cache.loops != loops or cache.readouts != requested
                or cache.algorithm != c.gdn_algorithm
                or len(cache.states) != len(keys) or set(previous) != set(keys)):
            raise ValueError("cache ownership/depth/readout/layout mismatch")
        plans, rows = segments(document_ids, position_ids, valid,
                              cache.rows if cache else (None,) * b)
        states = {}
        routing = []

        def run(stack, x, stage, r, gamma=1.0):
            for i, block in enumerate(stack):
                key = (stage, r, i)
                x, state, route = self._apply_block(
                    block, x, position_ids, plans, previous.get(key, (None,) * b),
                    gamma, valid, key)
                if route is not None:
                    routing.append((key, route))
                if use_cache:
                    states[key] = state
            return x

        z = run(self.prelude, self.embedding(input_ids), "P", 0)
        if memory_rows is not None:
            if memory_rows.shape[:2] != input_ids.shape:
                raise ValueError("memory rows batch/sequence mismatch")
            z = self.memory(z, memory_rows, memory_valid)
        elif memory_valid is not None:
            raise ValueError("memory_valid requires memory_rows")
        h = z
        logits, hidden = {}, {}
        for r in range(1, loops + 1):
            if r > 1:
                a = c.injection_strength / r
                if c.injection == "additive":
                    h = h + a * z
                elif c.injection == "convex":
                    h = (1 - a) * h + a * z
            if self.depth is not None:
                h = h + self.depth[r - 1]
            h = run(self.core, h, "C", r, c.gamma())
            if r in requested:
                hidden[r] = h.masked_fill(~valid[..., None], 0)
                y = run(self.coda, h, "Q", r)
                logits[r] = F.linear(self.norm(y),
                                     self.embedding.weight).masked_fill(
                                         ~valid[..., None], 0)
        next_cache = RecurrentCache(
            self._cache_owner, rows, loops, requested,
            tuple((key, states[key]) for key in keys),
            c.gdn_algorithm) if use_cache else None
        aux = {r: F.linear(self.offset_norm(self.offset_projection(hidden[r])),
                           self.embedding.weight).masked_fill(~valid[..., None], 0)
               for r in sorted(set(depths))}
        return MTPOutput(logits, hidden, next_cache, aux, routing=tuple(routing))
