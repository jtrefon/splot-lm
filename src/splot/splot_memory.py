"""Actual SPLOT hybrid wrapper with opt-in causal conditional memory (M0).

The default ``SPLOTLM`` path is untouched.  ``SPLOTMemoryLM`` adds a trainable
hashed n-gram table and a gated early residual after the prelude, then keeps the
actual 3-GDN/1-GQA core, sparse top-2+shared MoE, R1/R2 recurrence, native A2
objective and recurrent cache semantics.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .conditional_memory import (CausalMemoryAddresser, ConditionalMemory,
                                 MemoryAddressPlan, MemoryCache, MemoryConfig,
                                 MemoryRowState, _metadata_bytes,
                                 _plan_payload_digest)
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
                 memory_config: MemoryConfig | None = None, pass_routers=1,
                 addresser: CausalMemoryAddresser | None = None):
        super().__init__(config, expert_intermediate=expert_intermediate,
                         pass_routers=pass_routers)
        self.memory_config = memory_config
        self.memory = (ConditionalMemory(memory_config)
                       if memory_config is not None else None)
        if memory_config is None:
            if addresser is not None:
                raise ValueError("addresser requires enabled memory")
            self.memory_addresser = None
        elif addresser is None:
            self.memory_addresser = CausalMemoryAddresser(memory_config)
        else:
            if not isinstance(addresser, CausalMemoryAddresser):
                raise ValueError("addresser must be a CausalMemoryAddresser")
            if addresser.config != memory_config:
                raise ValueError("addresser config mismatch")
            self.memory_addresser = addresser
        self._address_plan_token = object()
        self._active_address_plan = None
        self._memory_stats = {
            "lookups": 0, "missing": 0, "unique_keys": 0,
            "duplicate_lookups": 0, "collisions": 0, "rows_used": 0,
            "forwards": 0, "address_generation_forwards": 0,
            "address_plan_reuses": 0, "address_metadata_bytes": 0,
            "address_transfer_bytes": 0,
        }

    def parameter_count(self):
        value = super().parameter_count()
        if self.memory is not None:
            value += self.memory.parameter_count()
        return value

    def memory_counters(self):
        """Internal cumulative counters suitable for checkpoint restore."""
        return dict(self._memory_stats)

    def restore_memory_counters(self, values):
        counters = self.memory_counters()
        if not isinstance(values, dict):
            raise ValueError("memory counters must be a dict")
        for key, value in values.items():
            if key in counters:
                counters[key] = int(value)
        self._memory_stats = counters
        return dict(counters)

    def memory_stats(self):
        result = dict(self._memory_stats)
        if self.memory is not None:
            result["table_parameters"] = self.memory.table_parameter_count()
            result["table_bytes"] = (self.memory.table_parameter_count()
                                     * self.memory.table.element_size())
            result["transaction_stats"] = self.memory.transaction_stats()
        else:
            result["table_parameters"] = 0
            result["table_bytes"] = 0
            result["transaction_stats"] = {}
        return result

    def address_cache_stats(self):
        """Optional computational-cache counters; never part of state_dict."""
        cache = getattr(self.memory_addresser, "cache", None)
        if cache is None:
            return None
        snapshot = cache.snapshot()
        snapshot["estimated_bytes"] = cache.estimate_bytes()
        return snapshot

    def clear_address_cache(self):
        clearer = getattr(self.memory_addresser, "clear_cache", None)
        if clearer is not None:
            clearer()

    def build_memory_address_plan(self, input_ids, document_ids, position_ids,
                                  valid, previous_rows=None) -> MemoryAddressPlan:
        """Precompute a verified causal plan from model-owned metadata.

        The plan contains rows derived by :class:`CausalMemoryAddresser`; it
        never accepts caller-supplied row IDs.  ``forward`` rechecks the input
        fingerprint and the row/mask payload digest before use.
        """
        if self.memory_addresser is None:
            raise ValueError("memory address plan requires enabled memory")
        if previous_rows is None:
            previous_rows = (None,) * input_ids.shape[0]
        cpu = tuple(value.detach().cpu().contiguous() for value in
                    (input_ids, document_ids, position_ids, valid))
        rows, mask, states, stats = self.memory_addresser.advance_tensors(
            *cpu, previous=previous_rows)
        fingerprint = self.memory_addresser.fingerprint_tensors(
            *cpu, previous=previous_rows)
        transfer_bytes = (rows.numel() * rows.element_size()
                          + mask.numel() * mask.element_size())
        plan = MemoryAddressPlan(
            owner=self._address_plan_token,
            config_id=self.memory_addresser.config_id,
            fingerprint=fingerprint, rows=rows, mask=mask, states=states,
            stats=stats,
            payload_digest=_plan_payload_digest(rows, mask, states, stats),
            metadata_bytes=_metadata_bytes(cpu),
            transfer_bytes=transfer_bytes)
        return plan

    @contextmanager
    def prepared_memory_address_plan(self, plan: MemoryAddressPlan):
        """Use one model-owned plan in the nested forward(s).

        The plan is reusable and revalidated on every forward.  Nested plans
        are rejected; the context is intentionally single-threaded.
        """
        if not isinstance(plan, MemoryAddressPlan):
            raise ValueError("invalid address plan type")
        if self._active_address_plan is not None:
            raise RuntimeError("nested address plan context")
        self._active_address_plan = plan
        try:
            yield plan
        finally:
            self._active_address_plan = None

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
                use_cache=False, address_plan=None):
        if self.memory is None:
            if address_plan is not None:
                raise ValueError("address plan requires enabled memory")
            return super().forward(
                input_ids, document_ids, position_ids, valid, loops=loops,
                readouts=readouts, offset2_depths=offset2_depths,
                cache=cache, use_cache=use_cache)
        c = self.config
        prior_handle = self.memory.pending_handle
        loops = c.default_loops if loops is None else loops
        if (not isinstance(loops, int) or isinstance(loops, bool)
                or not 1 <= loops <= c.max_loops):
            raise ValueError("invalid requested depth")
        self._check_pass_routers(loops)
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
        if address_plan is None:
            address_plan = self._active_address_plan
        elif self._active_address_plan is not None \
                and address_plan is not self._active_address_plan:
            raise ValueError("conflicting address plans")
        if address_plan is not None:
            if not isinstance(address_plan, MemoryAddressPlan):
                raise ValueError("invalid address plan type")
            fingerprint = self.memory_addresser.fingerprint_tensors(
                input_ids, document_ids, position_ids, valid,
                previous=previous_rows)
            address_plan.verify(self._address_plan_token,
                                self.memory_addresser.config_id, fingerprint)
            address_rows = address_plan.rows
            address_mask = address_plan.mask
            next_memory_rows = address_plan.states
            stats = dict(address_plan.stats)
        else:
            tokens = input_ids.detach().cpu().reshape(-1).tolist()
            docs = document_ids.detach().cpu().reshape(-1).tolist()
            positions = position_ids.detach().cpu().reshape(-1).tolist()
            flags = valid.detach().cpu().reshape(-1).tolist()
            if getattr(self.memory_addresser, "explicit_batch", False):
                address_rows, address_mask, next_memory_rows, stats = (
                    self.memory_addresser.advance(
                        tokens, docs, positions, flags,
                        previous=previous_rows, batch=b))
            else:
                address_rows, address_mask, next_memory_rows, stats = (
                    self.memory_addresser.advance(
                        tokens, docs, positions, flags,
                        previous=previous_rows))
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
            output = SparseOutput(logits, hidden, next_cache, aux,
                                  balance_loss(routing), routing=tuple(routing))
        except BaseException:
            current = self.memory.pending_handle
            if current is not None and current is not prior_handle:
                self.memory.abort_compact_grads(current)
            raise
        for key in self._memory_stats:
            if key == "forwards":
                self._memory_stats[key] += 1
            elif key == "address_plan_reuses":
                self._memory_stats[key] += int(address_plan is not None)
            elif key == "address_generation_forwards":
                self._memory_stats[key] += int(address_plan is None)
            elif key == "address_metadata_bytes":
                self._memory_stats[key] += int(
                    address_plan.metadata_bytes if address_plan is not None
                    else sum(tensor.numel() * tensor.element_size()
                             for tensor in (input_ids, document_ids,
                                            position_ids, valid)))
            elif key == "address_transfer_bytes":
                self._memory_stats[key] += int(
                    address_rows.numel() * address_rows.element_size()
                    + address_mask.numel() * address_mask.element_size())
            else:
                self._memory_stats[key] += int(stats.get(key, 0))
        return output
