"""Actual SPLOT hybrid wrapper with opt-in causal conditional memory (M0).

The default ``SPLOTLM`` path is untouched.  ``SPLOTMemoryLM`` adds a trainable
hashed n-gram table and a gated early residual after the prelude, then keeps the
actual 3-GDN/1-GQA core, sparse top-2+shared MoE, R1/R2 recurrence, native A2
objective and recurrent cache semantics.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .conditional_memory import (CausalMemoryAddresser, ConditionalMemory,
                                 MemoryCache, MemoryConfig, MemoryRowState)
from .dense import RowState, segments
from .moe import balance_loss
from .mtp import MTPOutput
from .recurrent import RecurrentCache
from .sparse import SPLOTLM, SparseOutput


@dataclass(frozen=True)
class SPLOTMemoryCache:
    """Opaque cache combining the recurrent state and causal address history."""

    base: RecurrentCache
    memory: MemoryCache

    @property
    def owner(self):
        return self.base.owner

    @property
    def rows(self):
        return self.base.rows

    @property
    def loops(self):
        return self.base.loops

    @property
    def readouts(self):
        return self.base.readouts

    @property
    def states(self):
        return self.base.states

    @property
    def algorithm(self):
        return self.base.algorithm


class SPLOTMemoryLM(SPLOTLM):
    """Opt-in M0 conditional memory in the actual SPLOT sparse hybrid."""

    def __init__(self, config, *, expert_intermediate=None,
                 memory_config: MemoryConfig | None = None):
        super().__init__(config, expert_intermediate=expert_intermediate)
        self.memory_config = memory_config
        self.memory = (ConditionalMemory(memory_config)
                       if memory_config is not None else None)
        self.memory_addresser = (CausalMemoryAddresser(memory_config)
                                 if memory_config is not None else None)
        self._memory_stats = {
            "lookups": 0, "missing": 0, "unique_keys": 0,
            "duplicate_lookups": 0, "collisions": 0, "rows_used": 0,
            "forwards": 0,
        }

    def parameter_count(self):
        value = super().parameter_count()
        if self.memory is not None:
            value += self.memory.parameter_count()
        return value

    def memory_stats(self):
        result = dict(self._memory_stats)
        if self.memory is not None:
            result["table_parameters"] = self.memory.table_parameter_count()
            result["table_bytes"] = (self.memory.table_parameter_count()
                                     * self.memory.table.element_size())
        else:
            result["table_parameters"] = 0
            result["table_bytes"] = 0
        return result

    def _validate_memory_cache(self, cache, b: int, loops: int, requested,
                               keys) -> None:
        if not isinstance(cache, SPLOTMemoryCache):
            raise ValueError("memory model requires SPLOTMemoryCache")
        base = cache.base
        memory = cache.memory
        if (base.owner is not self._cache_owner
                or memory.owner is not self._cache_owner):
            raise ValueError("cache ownership mismatch")
        if (base.loops != loops or base.readouts != requested
                or base.algorithm != self.config.gdn_algorithm):
            raise ValueError("cache depth/readout/algorithm mismatch")
        if len(base.rows) != b or len(memory.rows) != b:
            raise ValueError("cache row count mismatch")
        if len(base.states) != len(keys) or set(dict(base.states)) != set(keys):
            raise ValueError("cache layout mismatch")
        if memory.config_id != self.memory_addresser.config_id:
            raise ValueError("memory cache config mismatch")
        reference = next(self.parameters())
        def check_tensor_tree(value):
            if value is None:
                return
            if torch.is_tensor(value):
                if value.device != reference.device or value.dtype != reference.dtype:
                    raise ValueError("cache state dtype/device mismatch")
                return
            if isinstance(value, (tuple, list)):
                for item in value:
                    check_tensor_tree(item)
                return
            raise ValueError("cache state structure invalid")
        for _, row_states in base.states:
            for state in row_states:
                check_tensor_tree(state)
        for base_row, memory_row in zip(base.rows, memory.rows):
            if memory_row is None:
                if base_row is not None:
                    raise ValueError("memory cache state missing for row")
                continue
            if not isinstance(memory_row, MemoryRowState):
                raise ValueError("memory cache row state invalid")
            if base_row is None:
                raise ValueError("memory cache has no recurrent row")
            if not isinstance(base_row, RowState):
                raise ValueError("memory cache recurrent row invalid")
            if (memory_row.document != base_row.document
                    or memory_row.position != base_row.length - 1):
                raise ValueError("memory cache document/position mismatch")
            history = tuple(memory_row.history)
            if history and history[-1][1] != memory_row.position:
                raise ValueError("memory cache history/prefix mismatch")
            if not history and not memory_row.ended:
                raise ValueError("memory cache history/prefix mismatch")
            for index, (token, position) in enumerate(history):
                if type(token) is not int or type(position) is not int:
                    raise ValueError("memory cache history invalid")
                if index and position != history[index - 1][1] + 1:
                    raise ValueError("memory cache history not contiguous")
                if token == self.memory_config.bos_id and position != 0:
                    raise ValueError("BOS outside document start")
                if (token != self.memory_config.bos_id
                        and token in self.memory_config.special_ids):
                    raise ValueError("control token retained in history")

    def forward(self, input_ids, document_ids, position_ids, valid, *,
                loops=None, readouts=None, offset2_depths=(), cache=None,
                use_cache=False):
        if self.memory is None:
            return super().forward(
                input_ids, document_ids, position_ids, valid, loops=loops,
                readouts=readouts, offset2_depths=offset2_depths,
                cache=cache, use_cache=use_cache)
        c = self.config
        loops = c.default_loops if loops is None else loops
        if (not isinstance(loops, int) or isinstance(loops, bool)
                or not 1 <= loops <= c.max_loops):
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
                tensor.shape != input_ids.shape for tensor in
                (document_ids, position_ids, valid)):
            raise ValueError("expected nonempty matching [B,T] tensors")
        if any(tensor.dtype != torch.long for tensor in
               (input_ids, document_ids, position_ids)) \
                or valid.dtype != torch.bool:
            raise ValueError("expected int64 IDs and bool mask")
        if any(tensor.device != input_ids.device for tensor in
               (document_ids, position_ids, valid)):
            raise ValueError("metadata device mismatch")
        if cache is not None and not use_cache:
            raise ValueError("cache requires use_cache")
        if use_cache and (self.training or torch.is_grad_enabled()):
            raise ValueError("cache requires eval and no_grad/inference_mode")
        b = input_ids.shape[0]
        keys = ([("P", 0, i) for i in range(c.prelude)]
                + [("C", r, i) for r in range(1, loops + 1)
                   for i in range(c.core)]
                + [("Q", r, i) for r in requested for i in range(c.coda)])
        base_cache = None
        memory_cache = None
        if cache is not None:
            self._validate_memory_cache(cache, b, loops, requested, keys)
            base_cache = cache.base
            memory_cache = cache.memory
        previous = {} if base_cache is None else dict(base_cache.states)
        previous_rows = (memory_cache.rows if memory_cache is not None
                         else (None,) * b)
        plans, rows = segments(
            document_ids, position_ids, valid,
            base_cache.rows if base_cache is not None else (None,) * b)
        tokens = input_ids.detach().cpu().reshape(-1).tolist()
        docs = document_ids.detach().cpu().reshape(-1).tolist()
        positions = position_ids.detach().cpu().reshape(-1).tolist()
        flags = valid.detach().cpu().reshape(-1).tolist()
        address_rows, address_mask, next_memory_rows, stats = (
            self.memory_addresser.advance(
                tokens, docs, positions, flags, previous=previous_rows))
        address_rows = address_rows.to(input_ids.device)
        address_mask = address_mask.to(input_ids.device)

        states = {}
        routing = []

        def run(stack, x, stage, r, gamma=1.0):
            for i, block in enumerate(stack):
                key = (stage, r, i)
                x, state, route = self._apply_block(
                    block, x, position_ids, plans,
                    previous.get(key, (None,) * b), gamma, valid, key)
                if route is not None:
                    routing.append((key, route))
                if use_cache:
                    states[key] = state
            return x

        try:
            z = run(self.prelude, self.embedding(input_ids), "P", 0)
            z = self.memory(z, address_rows, address_mask)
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
                    logits[r] = F.linear(
                        self.norm(y), self.embedding.weight).masked_fill(
                            ~valid[..., None], 0)
        except BaseException:
            if self.memory.pending_handle is not None:
                self.memory.abort_compact_grads()
            raise

        if use_cache:
            base = RecurrentCache(
                self._cache_owner, rows, loops, requested,
                tuple((key, states[key]) for key in keys),
                c.gdn_algorithm)
            memory = MemoryCache(
                self._cache_owner, self.memory_addresser.config_id,
                tuple(next_memory_rows))
            next_cache = SPLOTMemoryCache(base, memory)
        else:
            next_cache = None
        aux = {
            r: F.linear(self.offset_norm(self.offset_projection(hidden[r])),
                        self.embedding.weight).masked_fill(
                            ~valid[..., None], 0)
            for r in sorted(set(depths))
        }
        for key in self._memory_stats:
            if key == "forwards":
                self._memory_stats[key] += 1
            else:
                self._memory_stats[key] += int(stats.get(key, 0))
        return SparseOutput(logits, hidden, next_cache, aux,
                            balance_loss(routing), routing=tuple(routing))
