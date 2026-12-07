"""T0090/010 isolated exact opt-in causal-address cost adapter.

This is an off-model, CPU-only research tool.  It does not import a model,
trainer, tokenizer backend or corpus loader and it is not wired into any
default SPLOT path.  The reference remains the actual
``splot.conditional_memory.CausalMemoryAddresser``; this module only builds the
same rows/mask/states/stats through:

* a finite, deterministic LRU memo keyed by the complete ordered raw-ID n-gram
  plus order, head and the memory-configuration digest (seed/row count included
  through that digest), and
* a list-based scatter that writes the address matrix once at the end instead
  of performing one tensor item assignment per address.

The cache stores only pure token-n-gram -> row values.  It never stores
document, position or history state; causal state remains the caller-visible
``MemoryRowState`` tuple returned from each call.  There is no module-level or
class-level mutable cache.

Scope limits: authored synthetic workloads, CPU only, no model allocation, no
training, no corpus, no accelerator, no production wiring and no claim about
actual-vocabulary quality or end-to-end model speed.
"""
from __future__ import annotations

import hashlib
import json
import random
import struct
import sys
from collections import OrderedDict

import torch

from splot.conditional_memory import MemoryConfig, MemoryRowState

SCHEMA = "splot-T0090-address-cost-v10"
ATTEMPT = 10
BRANCH = "research/T0090-address-cost"

ORDERS = (2, 3)
HEADS = 4
ROWS = 4096
COLLISION_ROWS = 64
SEEDS = (0, 1, 2)
VOCAB_SIZE = 16384
SPECIAL_IDS = (0, 1, 2, 3, 4, 5, 6, 7)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
RES_ID = 4

# (label, batch, width): actual B/T sequence shapes, no model allocation.
SHAPES = (("B1T128", 1, 128), ("B1T512", 1, 512),
          ("B8T128", 8, 128), ("B8T512", 8, 512))
WORKLOADS = ("repetitive", "unique", "mixed")
CACHE_CAPACITIES = (0, 256, 4096, 16384)
MAX_CACHE_CAPACITY = 65536
MAX_FIXTURE_BYTES = 128 * 1024 * 1024
DEFAULT_REPEATS = 5

# Predeclared engineering gate (fixed before any measurement).  Both cold and
# warm regimes must satisfy every clause; no post-hoc threshold tuning.
PREDECLARED_GATE = {
    "reduction_required": 0.20,
    "unique_regression_limit": 0.10,
    "primary_capacity": 4096,
    "row_capacity": ROWS,
    "shapes": ("B1T512", "B8T512"),
    "reduction_workloads": ("repetitive", "mixed"),
    "regression_workloads": ("unique",),
    "regimes": ("cold", "warm"),
    "paired_repeats_per_cell": DEFAULT_REPEATS,
    "pooling": "median of paired candidate/reference ratios over seeds 0,1,2",
    "scope": "address-stage only; not end-to-end model speed or quality",
}

_WORD_SALT = "splot-t0090-010-word-v1:"
PL_WORDS = (
    "kot", "pies", "dom", "szkola", "uczen", "nauczyciel", "ksiazka",
    "woda", "ogien", "ziemia", "matka", "ojciec", "dziecko", "miasto",
    "wies", "droga", "las", "rzeka", "gora", "pole", "praca", "nauka",
    "pamiec", "jezyk", "slowo", "zdanie", "liczba", "wynik", "badanie",
    "model",
)
EN_WORDS = (
    "the", "cat", "dog", "house", "school", "student", "teacher", "book",
    "water", "fire", "earth", "mother", "father", "child", "city",
    "village", "road", "forest", "river", "mountain", "field", "work",
    "science", "memory", "language", "word", "sentence", "number",
    "result", "study", "model",
)


class AddressCostError(ValueError):
    """Invalid configuration, input, workload or cache request."""


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def memory_config(seed: int, rows: int = ROWS) -> MemoryConfig:
    return MemoryConfig(seed=seed, rows=rows, vocab_size=VOCAB_SIZE,
                        special_ids=SPECIAL_IDS, bos_id=BOS_ID,
                        eos_id=EOS_ID)


def hash_row(config: MemoryConfig, order: int, head: int, tokens) -> int:
    """Exact M0 n-gram row using one packed payload update."""
    hasher = hashlib.blake2b(digest_size=8, person=b"splotngram")
    header = struct.pack("<BBQ", order, head, config.seed)
    body = struct.pack(f"<{len(tokens)}I", *tokens)
    hasher.update(header)
    hasher.update(body)
    return int.from_bytes(hasher.digest(), "little") % config.rows


def addressing_id(config: MemoryConfig) -> str:
    """Identity covering every field that can change an address or its mask."""
    return _sha(_json({
        "orders": list(config.orders),
        "heads": config.heads,
        "rows": config.rows,
        "seed": config.seed,
        "vocab_size": config.vocab_size,
        "special_ids": list(config.special_ids),
        "bos_id": config.bos_id,
        "eos_id": config.eos_id,
        "allow_bos_sentinel": config.allow_bos_sentinel,
    }))


class BoundedAddressCache:
    """Finite deterministic LRU over ``(order, head, token_tuple)`` keys.

    ``capacity=0`` disables storage.  ``bind`` clears all entries and counters
    when the addressing identity changes, so an instance can never reuse an
    address across incompatible seeds, row counts or address semantics.
    """

    def __init__(self, capacity: int):
        if type(capacity) is not int or not 0 <= capacity <= MAX_CACHE_CAPACITY:
            raise AddressCostError("cache capacity out of bounds")
        self.capacity = capacity
        self.namespace = None
        self._data = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def bind(self, namespace: str) -> bool:
        if not isinstance(namespace, str) or not namespace:
            raise AddressCostError("cache namespace required")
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

    def push(self, order: int, head: int, tokens: tuple, value: int) -> None:
        key = (order, head, tokens)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
            self.evictions += 1

    def access(self, key, value: int = 0):
        """Small direct interface used by eviction tests and LRU auditing."""
        if key in self._data:
            self.hits += 1
            self._data.move_to_end(key)
            return "hit"
        self.misses += 1
        if self.capacity:
            self._data[key] = value
            if len(self._data) > self.capacity:
                self._data.popitem(last=False)
                self.evictions += 1
        return "miss"

    def snapshot(self) -> dict:
        return {"capacity": self.capacity, "entries": len(self._data),
                "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "namespace": self.namespace}

    def estimate_bytes(self) -> int:
        """CPython shallow-size estimate, not RSS."""
        total = sys.getsizeof(self._data)
        for key, value in self._data.items():
            total += sys.getsizeof(key) + sys.getsizeof(key[2])
            total += sys.getsizeof(value)
        return total


class CachedCausalAddresser:
    """Exact opt-in address builder with bounded computational memoization."""

    def __init__(self, config: MemoryConfig, capacity: int = ROWS):
        config.validate()
        if tuple(config.orders) != ORDERS:
            raise AddressCostError("orders must be (2,3)")
        self.config = config
        self.config_id = config.digest()
        self.address_id = addressing_id(config)
        self.cache = BoundedAddressCache(capacity)
        self.cache.bind(self.address_id)

    # -- validation mirrored from the actual addresser -------------------
    def _validate(self, tokens, docs, positions, valid):
        if not all(isinstance(value, list) for value in
                   (tokens, docs, positions, valid)):
            raise AddressCostError("address inputs must be lists")
        length = len(tokens)
        if length == 0:
            raise AddressCostError("empty address chunk")
        if any(len(value) != length for value in (docs, positions, valid)):
            raise AddressCostError("address input length mismatch")
        for token in tokens:
            if type(token) is not int or not 0 <= token < self.config.vocab_size:
                raise AddressCostError("token id out of bounds")
        for doc, pos, flag in zip(docs, positions, valid):
            if type(doc) is not int or type(pos) is not int \
                    or type(flag) is not bool:
                raise AddressCostError("document/position/valid type invalid")
            if flag and (doc < 0 or pos < 0):
                raise AddressCostError(
                    "valid token has invalid document/position")
            if not flag and (doc != -1 or pos != 0):
                raise AddressCostError("padding token metadata invalid")

    def advance(self, tokens, docs, positions, valid, previous=None):
        """Return ``(rows, mask, next_states, stats)`` for one chunk."""
        self._validate(tokens, docs, positions, valid)
        return self._advance_lists(tokens, docs, positions, valid, previous)

    def _advance_lists(self, tokens, docs, positions, valid, previous):
        config = self.config
        batch = len(previous) if previous is not None else 1
        if previous is None:
            previous = (None,) * batch
        if len(previous) != batch or not batch:
            raise AddressCostError("previous address state batch mismatch")
        if len(tokens) % batch:
            raise AddressCostError("address chunk must be a rectangular batch")
        width = len(tokens) // batch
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
        cache.bind(self.address_id)
        data = cache._data
        capacity = cache.capacity
        hits = 0
        misses = 0
        evictions = 0
        lookups = 0

        for row in range(batch):
            state = previous[row]
            if state is None:
                document = None
                position = None
                history = ()
                ended = False
            else:
                if not isinstance(state, MemoryRowState):
                    raise AddressCostError("previous address state invalid")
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
                        raise AddressCostError(
                            "document change must start at position 0")
                    if document is None and pos != 0:
                        raise AddressCostError(
                            "chunk must start at document position 0")
                    document = doc
                    position = pos
                    history = ()
                    ended = False
                else:
                    if ended:
                        raise AddressCostError(
                            "content after EOS in the same document")
                    if position is None or pos != position + 1:
                        raise AddressCostError("positions are not contiguous")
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
                        addr = data.get(key)
                        if addr is None:
                            misses += 1
                            addr = hash_row(config, order, head, key_tokens)
                            if capacity:
                                data[key] = addr
                                if len(data) > capacity:
                                    data.popitem(last=False)
                                    evictions += 1
                        else:
                            hits += 1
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

        cache.hits += hits
        cache.misses += misses
        cache.evictions += evictions
        rows = torch.tensor(rows_flat, dtype=torch.long).view(
            batch, width, n_orders, heads)
        mask = torch.tensor(mask_flat, dtype=torch.bool).view(
            batch, width, n_orders, heads)
        if lookups != stats["lookups"]:
            raise AddressCostError("internal lookup accounting mismatch")
        return rows, mask, tuple(states), stats

    def advance_tensors(self, input_ids, document_ids, position_ids, valid,
                        previous=None):
        tensors = (input_ids, document_ids, position_ids, valid)
        if any(not torch.is_tensor(value) for value in tensors):
            raise AddressCostError("address tensors required")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise AddressCostError("empty or non-2-D address chunk")
        if any(value.shape != input_ids.shape for value in tensors[1:]):
            raise AddressCostError("address input shape mismatch")
        if any(value.dtype != torch.long for value in tensors[:3]) \
                or valid.dtype != torch.bool:
            raise AddressCostError("address input dtype mismatch")
        if any(value.device != input_ids.device for value in tensors[1:]):
            raise AddressCostError("address input device mismatch")
        cpu = tuple(value.detach().cpu().contiguous() for value in tensors)
        batch = input_ids.shape[0]
        if previous is None:
            previous = (None,) * batch
        return self.advance(
            cpu[0].reshape(-1).tolist(), cpu[1].reshape(-1).tolist(),
            cpu[2].reshape(-1).tolist(), cpu[3].reshape(-1).tolist(),
            previous=previous)

    def cache_snapshot(self) -> dict:
        return self.cache.snapshot()


def word_id(word: str, vocab_size: int = VOCAB_SIZE) -> int:
    raw = hashlib.sha256((_WORD_SALT + word).encode("utf-8")).digest()
    return 8 + int.from_bytes(raw[:8], "little") % (vocab_size - 8)


def _word_pool():
    seen = {}
    values = []
    for word in PL_WORDS + EN_WORDS:
        value = word_id(word)
        if value in seen:
            continue
        seen[value] = word
        values.append(value)
    return tuple(values)


POOL = _word_pool()


def _repetitive_documents(row: int, count: int):
    docs = []
    templates = (
        (POOL[0], POOL[1], POOL[2], POOL[3], POOL[4], POOL[5]),
        (POOL[6], POOL[7], POOL[8], POOL[9], POOL[10]),
        (POOL[11], POOL[12], POOL[13], POOL[14], POOL[15], POOL[16]),
        (POOL[17], POOL[18], POOL[19], POOL[20]),
    )
    for index in range(count):
        first = templates[(index + row) % len(templates)]
        second = templates[(index + row + 1) % len(templates)]
        body = list(first) + list(second)
        if index % 5 == 4:
            body = body[:3] + [RES_ID] + body[3:]
        docs.append([BOS_ID] + body + [EOS_ID])
    return docs


def _unique_document(rng: random.Random, length: int):
    body = [rng.randrange(8, VOCAB_SIZE) for _ in range(max(1, length - 2))]
    return [BOS_ID] + body + [EOS_ID]


def build_workload(name: str, batch: int, width: int, seed: int) -> dict:
    """Authored PL/EN-shaped workload with causal special boundaries."""
    if name not in WORKLOADS:
        raise AddressCostError("unknown workload")
    if type(batch) is not int or batch <= 0:
        raise AddressCostError("batch must be positive")
    if type(width) is not int or width < 32:
        raise AddressCostError("width must be at least 32")
    rng = random.Random(f"t0090-010:{name}:{batch}:{width}:{seed}")
    tokens, docs, positions, valid = [], [], [], []
    document_total = 0
    for row in range(batch):
        documents = []
        doc_count = max(8, width // 24)
        if name == "repetitive":
            documents = _repetitive_documents(row, doc_count)
        elif name == "unique":
            documents = [_unique_document(rng, 64) for _ in range(doc_count)]
        else:
            # Four short repetitive documents (~14 tokens each) followed by one
            # 64-token unique document keeps roughly half the token budget in
            # each regime instead of letting long unique documents dominate.
            repetitive = _repetitive_documents(row, doc_count * 2)
            unique = [_unique_document(rng, 64) for _ in range(doc_count)]
            rep_index = 0
            uniq_index = 0
            while len(documents) < doc_count * 2 \
                    and (rep_index < len(repetitive) or uniq_index < len(unique)):
                for _ in range(4):
                    if rep_index < len(repetitive):
                        documents.append(repetitive[rep_index])
                        rep_index += 1
                if uniq_index < len(unique):
                    documents.append(unique[uniq_index])
                    uniq_index += 1
        filled = 0
        for local, doc_tokens in enumerate(documents):
            if filled >= width:
                break
            take = min(len(doc_tokens), width - filled)
            for pos, token in enumerate(doc_tokens[:take]):
                tokens.append(token)
                docs.append(row * 100000 + document_total)
                positions.append(pos)
                valid.append(True)
            filled += take
            document_total += 1
        while filled < width:
            tokens.append(PAD_ID)
            docs.append(-1)
            positions.append(0)
            valid.append(False)
            filled += 1
    return {"name": name, "batch": batch, "width": width, "seed": seed,
            "tokens": tokens, "documents": docs, "positions": positions,
            "valid": valid, "count": len(tokens)}


def to_tensors(workload: dict) -> dict:
    batch, width = workload["batch"], workload["width"]
    shape = (batch, width)
    return {
        "input_ids": torch.tensor(workload["tokens"], dtype=torch.long).view(shape),
        "document_ids": torch.tensor(workload["documents"], dtype=torch.long).view(shape),
        "position_ids": torch.tensor(workload["positions"], dtype=torch.long).view(shape),
        "valid": torch.tensor(workload["valid"], dtype=torch.bool).view(shape),
    }


def state_payload(states) -> list:
    return [None if state is None else {
        "document": state.document,
        "position": state.position,
        "history": [list(item) for item in state.history],
        "ended": bool(state.ended),
    } for state in states]


def nested(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def address_digest(rows, mask, states, stats) -> str:
    return _sha(_json({
        "rows": nested(rows),
        "mask": nested(mask),
        "states": state_payload(states),
        "stats": stats,
    }))


def find_row_zero_key(config: MemoryConfig, max_pairs: int = 4096):
    """Deterministically find a reachable authored n-gram whose row is zero."""
    pool = POOL
    for order in config.orders:
        for head in range(config.heads):
            for first in pool:
                for second in pool:
                    if order == 2:
                        key = (first, second)
                    else:
                        key = (first, second, pool[3])
                    if hash_row(config, order, head, key) == 0:
                        return {"order": order, "head": head,
                                "tokens": list(key)}
    raise AddressCostError("no row-zero key found in authored pool")


def row_zero_fixture(config: MemoryConfig):
    """Build a document containing a valid row 0 and a missing position."""
    found = find_row_zero_key(config)
    tokens = [BOS_ID] + list(found["tokens"]) + [POOL[5], EOS_ID]
    # Position 1 is BOS with too little history for every order -> missing.
    return {"tokens": tokens,
            "documents": [0] * len(tokens),
            "positions": list(range(len(tokens))),
            "valid": [True] * len(tokens),
            "target_index": len(found["tokens"]),
            "found": found}
