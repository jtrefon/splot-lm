"""T0069 transactional v4 reader. Standard library only.

The reader reserves one batch, and advances its cursor only after an explicit
``commit`` following a successful optimizer update.  It does not keep a second
block LRU: the real V4 dataset page/shard cache is reused.  Identity, schedule
seed/epoch, batch shape and committed-prefix hashes are part of the resumable
cursor.  No JSON serialization is used for block sizing or hashing.
"""
from __future__ import annotations

import hashlib
import sys
from array import array
from dataclasses import asdict, dataclass

from t0069_byte_accounting import validate_block

MAX_BLOCKS = 200_000
MAX_BATCH_SIZE = 64
HEX = set("0123456789abcdef")


class StreamError(ValueError):
    pass


class TransactionError(StreamError):
    pass


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _hex(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - HEX:
        raise StreamError(f"{name} must be a 64-character hex digest")


@dataclass(frozen=True)
class StreamIdentity:
    manifest_sha256: str
    tokenizer_sha256: str
    source_sha256: str
    shard_sha256: str

    def validate(self):
        for name in ("manifest_sha256", "tokenizer_sha256",
                     "source_sha256", "shard_sha256"):
            _hex(getattr(self, name), name)


@dataclass(frozen=True)
class StreamOrder:
    block_ids: tuple
    seed: int
    epoch: int
    batch_size: int

    def validate(self):
        if not self.block_ids or any(type(item) is not int for item in self.block_ids):
            raise StreamError("block ids must be nonempty integers")
        if len(set(self.block_ids)) != len(self.block_ids):
            raise StreamError("duplicate block ids")
        if len(self.block_ids) > MAX_BLOCKS:
            raise StreamError("order exceeds bounded block cap")
        if type(self.seed) is not int or self.seed < 0:
            raise StreamError("seed invalid")
        if type(self.epoch) is not int or self.epoch < 0:
            raise StreamError("epoch invalid")
        if not (1 <= self.batch_size <= MAX_BATCH_SIZE):
            raise StreamError("batch_size out of bounds")

    @property
    def sha256(self):
        return _digest(":".join(str(item) for item in self.block_ids)
                       + f":{self.seed}:{self.epoch}:{self.batch_size}")


class BlockSource:
    """Actual dataset adapter contract."""
    split = "train"
    identity: StreamIdentity
    block_ids: tuple

    def read_block(self, block_id):
        raise NotImplementedError


def _hash_arrays(arrays):
    hasher = hashlib.sha256()
    for key in ("input_ids", "document_ids", "position_ids", "labels_1",
                "labels_2", "valid"):
        rows = arrays[key]
        hasher.update(key.encode("ascii"))
        for row in rows:
            hasher.update(len(row).to_bytes(4, "little"))
            if key == "valid":
                packed = array("b", (1 if item else 0 for item in row))
            else:
                packed = array("q", (int(item) for item in row))
            hasher.update(packed.tobytes())
    return hasher.hexdigest()


def _batch_arrays(blocks, length):
    arrays = {"input_ids": [], "document_ids": [], "position_ids": [],
              "valid": [], "labels_1": [], "labels_2": []}
    for block in blocks:
        validate_block(block, length, special_ids=None)
        for key in ("input_ids", "document_ids", "position_ids", "valid"):
            arrays[key].append(list(block[key]))
        arrays["labels_1"].append(list(block["labels"][1]))
        arrays["labels_2"].append(list(block["labels"][2]))
    if any(len(value) != len(blocks) for value in arrays.values()):
        raise StreamError("batch array row count mismatch")
    return arrays


class BoundedBatchReader:
    def __init__(self, source, order, *, length=512, max_reserved_bytes=16 * 1024 ** 2):
        if not isinstance(source, BlockSource):
            raise StreamError("source must implement BlockSource")
        if getattr(source, "split", None) != "train":
            raise StreamError("only train split is allowed")
        source.identity.validate()
        order.validate()
        if tuple(source.block_ids) != tuple(order.block_ids):
            raise StreamError("source/order block identity mismatch")
        if not (0 < max_reserved_bytes <= 16 * 1024 ** 2):
            raise StreamError("reserved memory cap must be in (0,16 MiB]")
        self.source = source
        self.order = order
        self.length = length
        self.max_reserved_bytes = max_reserved_bytes
        self._next_batch = 0
        self._committed = []
        self._block_id_set = set(order.block_ids)
        self._reserved = None
        self._cursor_id = _digest(":".join((
            source.identity.manifest_sha256, source.identity.tokenizer_sha256,
            source.identity.source_sha256, source.identity.shard_sha256,
            order.sha256, str(order.seed), str(order.epoch),
            str(order.batch_size))))

    def _batch(self, index):
        start = index * self.order.batch_size
        ids = self.order.block_ids[start:start + self.order.batch_size]
        if not ids:
            return None
        blocks = []
        for block_id in ids:
            if block_id not in self._block_id_set:
                raise StreamError("requested block id is not in the pinned source")
            block = self.source.read_block(block_id)
            if not isinstance(block, dict):
                raise StreamError("source block is not an object")
            if block.get("block_id") != block_id:
                raise StreamError("source returned the wrong block id")
            if block.get("split") != "train":
                raise StreamError("source returned a non-train block")
            blocks.append(block)
        arrays = _batch_arrays(blocks, self.length)
        batch = {"batch_index": index, "block_ids": list(ids),
                 "arrays": arrays, "blocks": len(ids)}
        batch["batch_sha256"] = _hash_arrays(arrays)
        batch["estimated_bytes"] = _estimate_batch(arrays)
        if batch["estimated_bytes"] > self.max_reserved_bytes:
            raise StreamError("reserved batch exceeds memory cap")
        return batch

    def reserve_next(self):
        if self._reserved is not None:
            raise TransactionError("a batch is already reserved")
        index = self._next_batch
        batch = self._batch(index)
        if batch is None:
            return None
        self._reserved = batch
        return batch

    def commit(self, batch, *, update_success=True):
        if self._reserved is None:
            raise TransactionError("no reserved batch")
        if not update_success:
            self._reserved = None
            raise TransactionError("optimizer update failed; cursor not advanced")
        if (batch.get("batch_index") != self._reserved["batch_index"]
                or batch.get("batch_sha256") != self._reserved["batch_sha256"]):
            raise TransactionError("committed batch does not match reservation")
        self._committed.append(batch["batch_sha256"])
        self._next_batch += 1
        self._reserved = None
        return self._next_batch

    def rollback(self):
        if self._reserved is not None:
            self._reserved = None
            return True
        return False

    def state(self):
        return {"cursor_id": self._cursor_id,
                "identity": asdict(self.source.identity),
                "order_sha256": self.order.sha256,
                "seed": self.order.seed, "epoch": self.order.epoch,
                "batch_size": self.order.batch_size,
                "block_count": len(self.order.block_ids),
                "next_batch_index": self._next_batch,
                "consumed_batches": len(self._committed),
                "committed_hashes": list(self._committed),
                "committed_sha256": self._committed_digest()}

    def _committed_digest(self):
        return _digest("".join(self._committed))

    def resume(self, state):
        if state.get("cursor_id") != self._cursor_id:
            raise StreamError("cursor identity mismatch")
        if state.get("identity") != asdict(self.source.identity):
            raise StreamError("identity mismatch")
        if state.get("order_sha256") != self.order.sha256:
            raise StreamError("order hash mismatch")
        for key in ("seed", "epoch", "batch_size"):
            if state.get(key) != getattr(self.order, key):
                raise StreamError(f"{key} mismatch")
        if state.get("block_count") != len(self.order.block_ids):
            raise StreamError("block count mismatch")
        consumed = state.get("consumed_batches")
        index = state.get("next_batch_index")
        max_batches = ((len(self.order.block_ids) + self.order.batch_size - 1)
                       // self.order.batch_size)
        if type(consumed) is not int or type(index) is not int:
            raise StreamError("cursor counts invalid")
        if consumed != index or not (0 <= index <= max_batches):
            raise StreamError("consumed/next cursor mismatch")
        hashes = state.get("committed_hashes")
        if (not isinstance(hashes, list) or len(hashes) != consumed
                or any(not isinstance(item, str) or len(item) != 64 for item in hashes)):
            raise StreamError("committed hash list invalid")
        if state.get("committed_sha256") != _digest("".join(hashes)):
            raise StreamError("committed digest mismatch")
        self._next_batch = index
        self._committed = list(hashes)
        self._reserved = None
        return self

    def memory_accounting(self):
        order_bytes = sys.getsizeof(self.order.block_ids) + 28 * len(self.order.block_ids)
        reserved = (self._reserved["estimated_bytes"]
                    if self._reserved is not None else 0)
        return {"order_bytes_estimate": order_bytes + sys.getsizeof(self._block_id_set),
                "reserved_bytes_estimate": reserved,
                "committed_hashes_bytes": sys.getsizeof(self._committed)
                + 64 * len(self._committed),
                "max_reserved_bytes": self.max_reserved_bytes,
                "block_lru_entries": 0}

    def close(self):
        self._reserved = None
        self._committed = []


def _estimate_batch(arrays):
    # Python list-of-int overhead is deliberately conservative.
    return sum(sys.getsizeof(value) + 28 * sum(len(row) for row in value)
               for value in arrays.values())


class V4BlockSource(BlockSource):
    split = "train"

    def __init__(self, dataset, order, identity):
        self.dataset = dataset
        self.identity = identity
        self.block_ids = tuple(order.block_ids)
        self._seen = None

    def read_block(self, block_id):
        block = self.dataset.read_block(block_id)
        if block.get("block_id") != block_id:
            raise StreamError("V4 returned wrong block id")
        if block.get("split") != "train":
            raise StreamError("V4 returned non-train block")
        return block


def open_v4_reader(root, manifest_sha256, *, batch_size=8, seed=42, epoch=0,
                   max_blocks=MAX_BLOCKS):
    """Import the real V4 adapter only when this Linux-side entry point is called."""
    import corpus_bridge_v4 as bridge
    dataset = bridge.V4Dataset.open(root, manifest_sha256)
    schedule = dataset.schedule("train", batch_size, seed)
    ids = tuple(item["block_id"] for item in schedule.epoch_order(epoch))
    if len(ids) > max_blocks:
        raise StreamError("V4 train order exceeds bounded block cap")
    order = StreamOrder(ids, seed, epoch, batch_size)
    shards = _digest(":".join(f"{path}:{shard.sha256}"
                              for path, shard in sorted(dataset.shards.items())))
    identity = StreamIdentity(
        manifest_sha256=dataset.manifest_sha256,
        tokenizer_sha256=dataset.manifest["tokenizer_sha256"],
        source_sha256=dataset.manifest["sources_sha256"],
        shard_sha256=shards)
    source = V4BlockSource(dataset, order, identity)
    return BoundedBatchReader(source, order, length=bridge.SEQUENCE_LENGTH)
