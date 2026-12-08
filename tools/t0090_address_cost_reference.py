"""Independent standard-library oracle for the T0090/010 causal address stage.

This module deliberately imports neither ``torch`` nor ``splot``.  It restates
the batched address contract of the actual M0 ``CausalMemoryAddresser`` from
scratch: per-row document/position/history state, same-document valid-prefix
n-gram windows, missing addresses as ``None``/``-1``/``False``, and the
per-call statistics.  It also provides an independent deterministic LRU counter
used to audit the candidate cache counters.

Nothing here is wired into the model, trainer or default path.
"""
from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from dataclasses import dataclass

SCHEMA = "splot-T0090-address-cost-oracle-v1"
MAX_ROWS = 1 << 20
MAX_HEADS = 64
MAX_VOCAB = 1 << 20


class OracleError(ValueError):
    """Invalid oracle configuration, input or cache request."""


@dataclass(frozen=True)
class ScalarConfig:
    orders: tuple = (2, 3)
    heads: int = 4
    rows: int = 4096
    seed: int = 0
    vocab_size: int = 16384
    special_ids: tuple = (0, 1, 2, 3, 4, 5, 6, 7)
    bos_id: int = 1
    eos_id: int = 2
    allow_bos_sentinel: bool = True

    def validate(self):
        if type(self.orders) is not tuple or self.orders != (2, 3):
            raise OracleError("orders must be (2,3)")
        for name, value, upper in (("heads", self.heads, MAX_HEADS),
                                   ("rows", self.rows, MAX_ROWS),
                                   ("vocab_size", self.vocab_size, MAX_VOCAB)):
            if type(value) is not int or not 1 <= value <= upper:
                raise OracleError(f"{name} out of bounds")
        if type(self.seed) is not int or not 0 <= self.seed <= 2 ** 64 - 1:
            raise OracleError("seed out of bounds")
        if tuple(self.special_ids) != tuple(sorted(set(self.special_ids))):
            raise OracleError("special ids must be unique and sorted")
        if any(type(item) is not int or item < 0 or item >= self.vocab_size
               for item in self.special_ids):
            raise OracleError("special ids invalid")
        if type(self.bos_id) is not int or type(self.eos_id) is not int:
            raise OracleError("bos/eos must be integers")
        if self.bos_id == self.eos_id:
            raise OracleError("bos and eos must differ")
        if (self.bos_id not in self.special_ids
                or self.eos_id not in self.special_ids):
            raise OracleError("bos/eos must be special ids")
        if type(self.allow_bos_sentinel) is not bool:
            raise OracleError("allow_bos_sentinel must be boolean")


@dataclass(frozen=True)
class ScalarState:
    document: int | None = None
    position: int | None = None
    history: tuple = ()
    ended: bool = False


def hash_row(config: ScalarConfig, order: int, head: int, tokens) -> int:
    """Independent re-derivation of the M0 8-byte BLAKE2b n-gram row."""
    hasher = hashlib.blake2b(digest_size=8, person=b"splotngram")
    hasher.update(struct.pack("<B", order))
    hasher.update(struct.pack("<B", head))
    hasher.update(struct.pack("<Q", config.seed))
    for token in tokens:
        hasher.update(struct.pack("<I", token))
    return int.from_bytes(hasher.digest(), "little") % config.rows


def _validate(config: ScalarConfig, tokens, docs, positions, valid):
    if not all(isinstance(value, list) for value in
               (tokens, docs, positions, valid)):
        raise OracleError("address inputs must be lists")
    length = len(tokens)
    if length == 0:
        raise OracleError("empty address chunk")
    if any(len(value) != length for value in (docs, positions, valid)):
        raise OracleError("address input length mismatch")
    for token in tokens:
        if type(token) is not int or not 0 <= token < config.vocab_size:
            raise OracleError("token id out of bounds")
    for doc, pos, flag in zip(docs, positions, valid):
        if type(doc) is not int or type(pos) is not int or type(flag) is not bool:
            raise OracleError("document/position/valid type invalid")
        if flag and (doc < 0 or pos < 0):
            raise OracleError("valid token has invalid document/position")
        if not flag and (doc != -1 or pos != 0):
            raise OracleError("padding token metadata invalid")


def advance(config: ScalarConfig, tokens, docs, positions, valid, previous=None,
            trace=None):
    """Return ``(rows, mask, states, stats)`` in plain nested Python values.

    ``rows`` is ``batch x width x orders x heads`` with ``-1`` for a missing
    address; ``mask`` mirrors it with booleans.  ``states`` is a tuple of
    :class:`ScalarState`.  Statistics match the actual per-call counters.
    When ``trace`` is a list, the ordered ``(order, head, token_tuple)`` cache
    keys are appended to it so an independent LRU model can audit counters.
    """
    config.validate()
    _validate(config, tokens, docs, positions, valid)
    batch = len(previous) if previous is not None else 1
    if previous is None:
        previous = (None,) * batch
    if len(previous) != batch or not batch:
        raise OracleError("previous address state batch mismatch")
    if len(tokens) % batch:
        raise OracleError("address chunk must be a rectangular batch")
    width = len(tokens) // batch
    orders = config.orders
    heads = config.heads
    rows = [[[[-1 for _ in range(heads)] for _ in orders]
             for _ in range(width)] for _ in range(batch)]
    mask = [[[[False for _ in range(heads)] for _ in orders]
             for _ in range(width)] for _ in range(batch)]
    states = []
    stats = {"lookups": 0, "missing": 0, "unique_keys": 0,
             "duplicate_lookups": 0, "collisions": 0, "rows_used": 0}
    seen = set()
    row_owner = {}
    for row in range(batch):
        state = previous[row]
        if state is None:
            document = None
            position = None
            history = ()
            ended = False
        else:
            if not isinstance(state, ScalarState):
                raise OracleError("previous address state invalid")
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
                    raise OracleError("document change must start at position 0")
                if document is None and pos != 0:
                    raise OracleError("chunk must start at document position 0")
                document = doc
                position = pos
                history = ()
                ended = False
            else:
                if ended:
                    raise OracleError("content after EOS in the same document")
                if position is None or pos != position + 1:
                    raise OracleError("positions are not contiguous")
                position = pos
            if token in config.special_ids:
                if (token == config.bos_id and pos == 0
                        and config.allow_bos_sentinel):
                    history = ((token, pos),)
                    ended = False
                elif token == config.eos_id:
                    history = ()
                    ended = True
                else:
                    history = ()
                    ended = False
                continue
            for order_index, order in enumerate(orders):
                if len(history) < order - 1:
                    stats["missing"] += 1
                    continue
                window = history[-(order - 1):] + ((token, pos),)
                if any(item[0] in config.special_ids
                       for item in window[:-1]):
                    if not (config.allow_bos_sentinel
                            and window[0][0] == config.bos_id
                            and window[0][1] == 0):
                        stats["missing"] += 1
                        continue
                key_tokens = tuple(item[0] for item in window)
                for head in range(heads):
                    addr = hash_row(config, order, head, key_tokens)
                    rows[row][index][order_index][head] = addr
                    mask[row][index][order_index][head] = True
                    key = (order, head, key_tokens)
                    if trace is not None:
                        trace.append(key)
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
            keep = max(orders) - 1
            if len(history) > keep:
                history = history[-keep:]
        states.append(ScalarState(document=document, position=position,
                                  history=tuple(history), ended=ended))
    return rows, mask, tuple(states), stats


class LruCounter:
    """Deterministic independent LRU model keyed by opaque cache keys."""

    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 0:
            raise OracleError("cache capacity must be a nonnegative integer")
        self.capacity = capacity
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._order = OrderedDict()

    def access(self, key) -> str:
        if key in self._order:
            self.hits += 1
            self._order.move_to_end(key)
            return "hit"
        self.misses += 1
        if self.capacity:
            self._order[key] = None
            if len(self._order) > self.capacity:
                self._order.popitem(last=False)
                self.evictions += 1
        return "miss"

    def entries(self) -> int:
        return len(self._order)

    def counts(self) -> dict:
        return {"hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "entries": len(self._order)}
