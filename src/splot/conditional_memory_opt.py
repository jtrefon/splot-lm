"""Exact opt-in causal-address adapter for the actual SPLOT conditional memory.

The default reference path is :class:`splot.conditional_memory.CausalMemoryAddresser`
and is never modified or replaced by this module.  ``OptimizedCausalMemoryAddresser``
is an explicit opt-in subclass that re-executes the same causal state machine and
returns the same ``rows``, ``mask``, ``MemoryRowState`` tuple and per-call stats,
but:

* memoizes only the pure ``(order, head, complete raw-ID n-gram) -> row``
  function in a finite deterministic LRU whose namespace covers every
  address-affecting configuration field;
* hashes one packed payload per cache miss instead of four ``update`` calls;
* assembles the address matrix in flat Python lists and creates the long/bool
  tensors once at the end; and
* validates shape/dtype/device and the previous-state batch against the actual
  input batch before any cache or output mutation.

The cache stores only integer row IDs.  It never stores tensors, learned state,
document/position/history state, or caller tokens beyond the in-memory keys
needed for the LRU.  No cache is serialized or added to a model state dict.  A
cache-capacity change is a new adapter instance; ``bind`` clears all entries and
counters when the semantic address namespace changes.  Cache mutations are
staged in a copy and committed only after a successful call, so a validation
failure cannot change cache contents or cursors.

This module is a bounded CPU reference prototype.  It does not import a trainer,
tokenizer backend, corpus loader or accelerator backend, and it is not wired into
any default model path.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from collections import OrderedDict

import torch

from .conditional_memory import (CausalMemoryAddresser, MemoryConfig,
                                 MemoryRowState)

MAX_CACHE_CAPACITY = 65536
DEFAULT_CACHE_CAPACITY = 4096
ADDRESS_NAMESPACE_VERSION = "splot-causal-address-v1"


class AddressAdapterError(ValueError):
    """Invalid address-adapter configuration, input or cache request."""


def address_namespace(config: MemoryConfig) -> str:
    """Immutable identity of every configuration field that changes an address."""
    config.validate()
    payload = {
        "version": ADDRESS_NAMESPACE_VERSION,
        "orders": list(config.orders),
        "heads": config.heads,
        "rows": config.rows,
        "seed": config.seed,
        "vocab_size": config.vocab_size,
        "special_ids": list(config.special_ids),
        "bos_id": config.bos_id,
        "eos_id": config.eos_id,
        "allow_bos_sentinel": config.allow_bos_sentinel,
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _hash_row(config: MemoryConfig, order: int, head: int, tokens: tuple) -> int:
    """Byte-identical row hash to the actual reference (one packed body)."""
    hasher = hashlib.blake2b(digest_size=8, person=b"splotngram")
    hasher.update(struct.pack("<BBQ", order, head, config.seed))
    hasher.update(struct.pack(f"<{len(tokens)}I", *tokens))
    return int.from_bytes(hasher.digest(), "little") % config.rows


class BoundedRowAddressCache:
    """Finite deterministic LRU over pure ``(order, head, raw_tokens)`` keys.

    ``capacity=0`` disables storage while keeping the same call contract.  The
    cache is intentionally not an ``nn.Module``; it is invisible to model
    ``state_dict``, checkpoint serialization and the base optimizer.
    """

    def __init__(self, capacity: int = DEFAULT_CACHE_CAPACITY):
        if type(capacity) is not int or not 0 <= capacity <= MAX_CACHE_CAPACITY:
            raise AddressAdapterError("cache capacity out of bounds")
        self.capacity = capacity
        self.namespace: str | None = None
        self._data = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.calls = 0

    def bind(self, namespace: str) -> bool:
        if not isinstance(namespace, str) or not namespace:
            raise AddressAdapterError("cache namespace required")
        if self.namespace == namespace:
            return False
        self.clear()
        self.namespace = namespace
        return True

    def clear(self) -> None:
        self._data.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.calls = 0

    def snapshot(self) -> dict:
        return {
            "capacity": self.capacity,
            "entries": len(self._data),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "calls": self.calls,
            "namespace": self.namespace,
        }

    def estimate_bytes(self) -> int:
        """CPython shallow-size estimate; not process RSS or device memory."""
        total = sys.getsizeof(self._data)
        for key, value in self._data.items():
            total += sys.getsizeof(key) + sys.getsizeof(key[2])
            total += sys.getsizeof(value)
        return total

    def inventory(self) -> dict:
        """Bound and purity facts suitable for evidence, never raw keys."""
        entries = len(self._data)
        pure = all(
            type(key) is tuple and len(key) == 3
            and type(key[0]) is int and type(key[1]) is int
            and type(key[2]) is tuple
            and all(type(token) is int for token in key[2])
            and type(value) is int and value >= 0
            for key, value in self._data.items())
        return {
            "capacity": self.capacity,
            "entries": entries,
            "bounded": 0 <= entries <= self.capacity,
            "estimated_bytes": self.estimate_bytes(),
            "values_are_ints_only": pure,
            "namespace": self.namespace,
        }


class OptimizedCausalMemoryAddresser(CausalMemoryAddresser):
    """Opt-in exact addresser with bounded computational memoization.

    The reference state machine is re-executed unchanged.  Only the pure row
    function is memoized.  A caller must construct this class explicitly and
    pass it to an opt-in model constructor; no default path imports or uses it.
    """

    explicit_batch = True

    def __init__(self, config: MemoryConfig,
                 capacity: int = DEFAULT_CACHE_CAPACITY):
        super().__init__(config)
        self.cache = BoundedRowAddressCache(capacity)
        self.namespace = address_namespace(config)
        self.cache.bind(self.namespace)

    # -- validation --------------------------------------------------------
    def _validate_previous(self, previous, batch):
        if previous is None:
            previous = (None,) * batch
        if not isinstance(previous, (tuple, list)):
            raise AddressAdapterError("previous address state must be a sequence")
        if len(previous) != batch or not batch:
            raise AddressAdapterError("previous address state batch mismatch")
        for state in previous:
            if state is None:
                continue
            if not isinstance(state, MemoryRowState):
                raise AddressAdapterError("previous address state invalid")
            if state.document is not None and type(state.document) is not int:
                raise AddressAdapterError("previous document invalid")
            if state.position is not None and type(state.position) is not int:
                raise AddressAdapterError("previous position invalid")
            if not isinstance(state.history, (tuple, list)):
                raise AddressAdapterError("previous history invalid")
            for item in state.history:
                if (not isinstance(item, (tuple, list)) or len(item) != 2
                        or type(item[0]) is not int
                        or type(item[1]) is not int):
                    raise AddressAdapterError("previous history entry invalid")
            if type(state.ended) is not bool:
                raise AddressAdapterError("previous ended flag invalid")
        return tuple(previous)

    def _validate_batch(self, tokens, batch):
        if type(batch) is not int or batch <= 0:
            raise AddressAdapterError("batch must be a positive integer")
        if len(tokens) % batch:
            raise AddressAdapterError("address chunk must be a rectangular batch")
        width = len(tokens) // batch
        if width <= 0:
            raise AddressAdapterError("empty address chunk")
        return width

    # -- list API ----------------------------------------------------------
    def advance(self, tokens, docs, positions, valid, previous=None, *,
                batch=None):
        """Return ``(rows, mask, next_states, stats)`` for one chunk.

        ``batch`` is optional for backward-compatible list calls.  When given,
        it is checked against the previous-state length and the flat input
        length before any cache access.
        """
        self._validate(tokens, docs, positions, valid)
        if previous is None:
            if batch is None:
                batch = 1
            previous = (None,) * batch
        elif batch is None:
            batch = len(previous)
        previous = self._validate_previous(previous, batch)
        width = self._validate_batch(tokens, batch)
        return self._advance_lists(tokens, docs, positions, valid,
                                   previous, batch, width)

    def _advance_lists(self, tokens, docs, positions, valid, previous,
                       batch, width):
        config = self.config
        orders = config.orders
        heads = config.heads
        n_orders = len(orders)
        stride = n_orders * heads
        rows_flat = [-1] * (batch * width * stride)
        mask_flat = [False] * (batch * width * stride)
        states = []
        stats = {"lookups": 0, "missing": 0, "unique_keys": 0,
                 "duplicate_lookups": 0, "collisions": 0, "rows_used": 0}
        seen = set()
        row_owner = {}
        special = config.special_ids
        bos = config.bos_id
        eos = config.eos_id
        allow_bos = config.allow_bos_sentinel
        keep = max(orders) - 1

        cache = self.cache
        cache.bind(self.namespace)
        capacity = cache.capacity
        base_data = cache._data
        shadow = None
        local_hits = 0
        local_misses = 0
        local_evictions = 0
        lookups = 0

        for row in range(batch):
            state = previous[row]
            if state is None:
                document = None
                position = None
                history = ()
                ended = False
            else:
                document = state.document
                position = state.position
                history = tuple(state.history)
                ended = bool(state.ended)
            for index in range(width):
                offset = row * width + index
                token = tokens[offset]
                doc = docs[offset]
                pos = positions[offset]
                flag = valid[offset]
                if not flag:
                    document = None
                    position = None
                    history = ()
                    ended = False
                    continue
                if doc != document:
                    if document is not None and pos != 0:
                        raise AddressAdapterError(
                            "document change must start at position 0")
                    if document is None and pos != 0:
                        raise AddressAdapterError(
                            "chunk must start at document position 0")
                    document = doc
                    position = pos
                    history = ()
                    ended = False
                else:
                    if ended:
                        raise AddressAdapterError(
                            "content after EOS in the same document")
                    if position is None or pos != position + 1:
                        raise AddressAdapterError("positions are not contiguous")
                    position = pos
                if token in special:
                    if token == bos and pos == 0 and allow_bos:
                        history = ((token, pos),)
                        ended = False
                    elif token == eos:
                        history = ()
                        ended = True
                    else:
                        history = ()
                        ended = False
                    continue
                base = offset * stride
                for order_index, order in enumerate(orders):
                    if len(history) < order - 1:
                        stats["missing"] += 1
                        continue
                    window = history[-(order - 1):] + ((token, pos),)
                    if any(item[0] in special for item in window[:-1]):
                        if not (allow_bos and window[0][0] == bos
                                and window[0][1] == 0):
                            stats["missing"] += 1
                            continue
                    key_tokens = tuple(item[0] for item in window)
                    for head in range(heads):
                        lookups += 1
                        key = (order, head, key_tokens)
                        data = base_data if shadow is None else shadow
                        addr = data.get(key)
                        if addr is None:
                            local_misses += 1
                            addr = _hash_row(config, order, head, key_tokens)
                            if capacity:
                                if shadow is None:
                                    shadow = base_data.copy()
                                    data = shadow
                                data[key] = addr
                                if len(data) > capacity:
                                    data.popitem(last=False)
                                    local_evictions += 1
                        else:
                            local_hits += 1
                            if shadow is None:
                                shadow = base_data.copy()
                                data = shadow
                            data.move_to_end(key)
                        slot = base + order_index * heads + head
                        rows_flat[slot] = addr
                        mask_flat[slot] = True
                        stats["lookups"] += 1
                        if key in seen:
                            stats["duplicate_lookups"] += 1
                        else:
                            seen.add(key)
                            stats["unique_keys"] += 1
                            owner_key = (order, head, addr)
                            owner = row_owner.get(owner_key)
                            if owner is not None and owner != key:
                                stats["collisions"] += 1
                            elif owner is None:
                                row_owner[owner_key] = key
                                stats["rows_used"] += 1
                history = history + ((token, pos),)
                if len(history) > keep:
                    history = history[-keep:]
            states.append(MemoryRowState(
                document=document, position=position,
                history=tuple(history), ended=ended))

        if lookups != stats["lookups"]:
            raise AddressAdapterError("internal lookup accounting mismatch")
        rows = torch.tensor(rows_flat, dtype=torch.long).view(
            batch, width, n_orders, heads)
        mask = torch.tensor(mask_flat, dtype=torch.bool).view(
            batch, width, n_orders, heads)
        # Commit only after the whole call, including tensor construction,
        # succeeds.  A validation failure leaves live cache contents and
        # counters exactly unchanged.
        if shadow is not None:
            cache._data = shadow
        cache.hits += local_hits
        cache.misses += local_misses
        cache.evictions += local_evictions
        cache.calls += 1
        return rows, mask, tuple(states), stats

    # -- tensor API --------------------------------------------------------
    def advance_tensors(self, input_ids, document_ids, position_ids, valid,
                        previous=None):
        tensors = (input_ids, document_ids, position_ids, valid)
        if any(not torch.is_tensor(value) for value in tensors):
            raise AddressAdapterError("address tensors required")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise AddressAdapterError("empty or non-2-D address chunk")
        if any(value.shape != input_ids.shape for value in tensors[1:]):
            raise AddressAdapterError("address input shape mismatch")
        if any(value.dtype != torch.long for value in tensors[:3]) \
                or valid.dtype != torch.bool:
            raise AddressAdapterError("address input dtype mismatch")
        if any(value.device != input_ids.device for value in tensors[1:]):
            raise AddressAdapterError("address input device mismatch")
        batch = input_ids.shape[0]
        if previous is None:
            previous = (None,) * batch
        elif not isinstance(previous, (tuple, list)) \
                or len(previous) != batch:
            # Explicitly reject a malformed previous batch even when the
            # flattened token count is divisible by the supplied row count.
            raise AddressAdapterError(
                "previous address state batch mismatch")
        cpu = tuple(value.detach().cpu().contiguous() for value in tensors)
        return self.advance(
            cpu[0].reshape(-1).tolist(), cpu[1].reshape(-1).tolist(),
            cpu[2].reshape(-1).tolist(), cpu[3].reshape(-1).tolist(),
            previous=previous, batch=batch)

    # -- cache surface -----------------------------------------------------
    def cache_snapshot(self) -> dict:
        return self.cache.snapshot()

    def cache_inventory(self) -> dict:
        return self.cache.inventory()

    def clear_cache(self) -> None:
        self.cache.clear()
        self.cache.bind(self.namespace)
