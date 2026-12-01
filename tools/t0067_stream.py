"""T0067 bounded deterministic training-stream reader. Standard library only.

The reader is a single-owner prototype: no background daemon, no test split, no
unbounded cache. It preserves a pinned manifest/order, reads each block at most
once per epoch with a byte-bounded LRU, emits exactly the six arrays consumed by
collate, and resumes from *consumed batch index*, never prefetched count.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from t0067_byte_accounting import validate_block

MIB = 1024 ** 2
MAX_CACHE_BYTES = 16 * MIB
MAX_BATCH_SIZE = 64
HEX = set("0123456789abcdef")


class StreamError(ValueError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


@dataclass(frozen=True)
class StreamIdentity:
    manifest_sha256: str
    tokenizer_sha256: str
    source_sha256: str
    shard_sha256: str

    def validate(self):
        for name in ("manifest_sha256", "tokenizer_sha256", "source_sha256",
                     "shard_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - HEX:
                raise StreamError(f"{name} must be a 64-character hex digest")


class BlockSource:
    """Source protocol: pinned identity plus deterministic block ids."""
    identity: StreamIdentity
    block_ids: list

    def read_block(self, block_id):
        raise NotImplementedError


def _batch_arrays(blocks, length):
    keys = ("input_ids", "document_ids", "position_ids", "valid")
    labels = ({1: [], 2: []})
    arrays = {key: [] for key in keys}
    for block in blocks:
        validate_block(block, length)
        for key in keys:
            arrays[key].append(list(block[key]))
        for offset in (1, 2):
            labels[offset].append(list(block["labels"][offset]))
    arrays["labels_1"] = labels[1]
    arrays["labels_2"] = labels[2]
    if not all(len(value) == len(blocks) for value in arrays.values()):
        raise StreamError("batch array row count mismatch")
    return arrays


class BoundedBatchReader:
    def __init__(self, source, block_ids, *, batch_size=8, length=512,
                 cache_bytes=4 * MIB, max_queue=1):
        if not isinstance(source, BlockSource):
            raise StreamError("source must implement BlockSource")
        source.identity.validate()
        ids = list(block_ids)
        if not ids or any(type(item) is not int for item in ids):
            raise StreamError("block ids must be nonempty integers")
        if len(set(ids)) != len(ids):
            raise StreamError("duplicate block ids")
        if not (1 <= batch_size <= MAX_BATCH_SIZE):
            raise StreamError("batch_size out of bounds")
        if not (1 <= max_queue <= 2):
            raise StreamError("max_queue must be 1 or 2")
        if not (0 < cache_bytes <= MAX_CACHE_BYTES):
            raise StreamError("cache_bytes must be in (0,16 MiB]")
        if length <= 0:
            raise StreamError("block length must be positive")
        self.source = source
        self.block_ids = ids
        self.batch_size = batch_size
        self.length = length
        self.cache_bytes = cache_bytes
        self.max_queue = max_queue
        self.order_sha256 = digest(ids)
        self._cache = OrderedDict()
        self._cache_used = 0
        self._next_batch = 0
        self._prefetched = None
        self._stats = {"blocks_read": 0, "cache_hits": 0, "cache_misses": 0,
                       "bytes_read": 0, "batches": 0, "prefetched": 0}

    def _get_block(self, block_id):
        if block_id in self._cache:
            self._cache.move_to_end(block_id)
            self._stats["cache_hits"] += 1
            return self._cache[block_id]
        self._stats["cache_misses"] += 1
        block = self.source.read_block(block_id)
        if not isinstance(block, dict):
            raise StreamError("source block is not an object")
        raw = canonical(block)
        size = len(raw)
        if size > self.cache_bytes:
            raise StreamError("block exceeds cache byte budget")
        while self._cache and self._cache_used + size > self.cache_bytes:
            _, old = self._cache.popitem(last=False)
            self._cache_used -= len(canonical(old))
        self._cache[block_id] = block
        self._cache_used += size
        self._stats["blocks_read"] += 1
        self._stats["bytes_read"] += size
        return block

    def _build(self, index):
        start = index * self.batch_size
        ids = self.block_ids[start:start + self.batch_size]
        if not ids:
            return None
        blocks = [self._get_block(block_id) for block_id in ids]
        arrays = _batch_arrays(blocks, self.length)
        batch = {"batch_index": index, "block_ids": ids,
                 "arrays": arrays, "blocks": len(ids)}
        batch["batch_sha256"] = digest({"block_ids": ids, "arrays": arrays})
        return batch

    def prefetch(self):
        if self._prefetched is not None:
            return
        index = self._next_batch
        if index * self.batch_size >= len(self.block_ids):
            return
        self._prefetched = (index, self._build(index))
        self._stats["prefetched"] += 1

    def read_next(self):
        if self._prefetched is not None:
            index, batch = self._prefetched
            self._prefetched = None
            if index != self._next_batch:
                raise StreamError("prefetch index mismatch")
        else:
            index = self._next_batch
            batch = self._build(index)
        if batch is None:
            return None
        self._next_batch += 1
        self._stats["batches"] += 1
        if self.max_queue:
            self.prefetch()
        return batch

    def __iter__(self):
        while True:
            batch = self.read_next()
            if batch is None:
                return
            yield batch

    def state(self):
        return {"order_sha256": self.order_sha256,
                "next_batch_index": self._next_batch,
                "consumed_batches": self._stats["batches"],
                "batch_size": self.batch_size,
                "block_count": len(self.block_ids),
                "identity": {"manifest_sha256": self.source.identity.manifest_sha256,
                             "tokenizer_sha256": self.source.identity.tokenizer_sha256,
                             "source_sha256": self.source.identity.source_sha256,
                             "shard_sha256": self.source.identity.shard_sha256}}

    def resume(self, state):
        if state.get("order_sha256") != self.order_sha256:
            raise StreamError("order hash mismatch")
        if state.get("batch_size") != self.batch_size:
            raise StreamError("batch size mismatch")
        if state.get("block_count") != len(self.block_ids):
            raise StreamError("block count mismatch")
        index = state.get("next_batch_index")
        max_batches = (len(self.block_ids) + self.batch_size - 1) // self.batch_size
        if type(index) is not int or not (0 <= index <= max_batches):
            raise StreamError("resume index invalid")
        self._next_batch = index
        self._prefetched = None
        return self

    def stats(self):
        return {**self._stats, "cache_bytes_used": self._cache_used,
                "cache_entries": len(self._cache), "cache_limit": self.cache_bytes}

    def close(self):
        self._cache.clear()
        self._cache_used = 0
        self._prefetched = None


class SyntheticBlockSource(BlockSource):
    """Tiny deterministic source for tests; block bytes stay under the fixture cap."""

    def __init__(self, blocks, identity=None):
        self.blocks = {block["block_id"]: block for block in blocks}
        self.block_ids = [block["block_id"] for block in blocks]
        self.identity = identity or StreamIdentity(
            manifest_sha256="a" * 64, tokenizer_sha256="b" * 64,
            source_sha256="c" * 64, shard_sha256="d" * 64)
        self.reads = []

    def read_block(self, block_id):
        if block_id not in self.blocks:
            raise StreamError("missing block")
        self.reads.append(block_id)
        return self.blocks[block_id]


def open_v4_reader(root, manifest_sha256, *, batch_size=8, seed=42,
                   epoch=0, cache_bytes=4 * MIB, limit=None):
    """Linux integration adapter. Imports the real V4 adapter only when called."""
    import corpus_bridge_v4 as bridge
    dataset = bridge.V4Dataset.open(Path(root), manifest_sha256)
    schedule = dataset.schedule("train", 1, seed)
    ids = [item["block_id"] for item in schedule.epoch_order(epoch)]
    if limit is not None:
        ids = ids[:limit]
    shards = digest({path: shard.sha256 for path, shard in dataset.shards.items()})
    identity = StreamIdentity(
        manifest_sha256=dataset.manifest_sha256,
        tokenizer_sha256=dataset.manifest["tokenizer_sha256"],
        source_sha256=dataset.manifest["sources_sha256"],
        shard_sha256=shards)
    source = _V4Source(dataset, ids, identity)
    return BoundedBatchReader(source, ids, batch_size=batch_size,
                              length=bridge.SEQUENCE_LENGTH,
                              cache_bytes=cache_bytes)


class _V4Source(BlockSource):
    def __init__(self, dataset, block_ids, identity):
        self.dataset = dataset
        self.block_ids = block_ids
        self.identity = identity

    def read_block(self, block_id):
        return self.dataset.read_block(block_id)
