"""T0074 deterministic causal hashed n-gram address reference.

Standard library only. Addresses for prediction after position p use only the
valid, contiguous, same-document prefix ending at p. Missing history returns
``None``, never row 0. BOS is an explicit doc-start sentinel only; other control,
EOS, padding, document gaps and invalid positions break the address history.
No table rows are allocated: this is an address/collision oracle, not a model.
"""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass, field

MAX_ORDERS = (2, 3)
MAX_HEADS = 16
MAX_ROWS = 1 << 20
MAX_CHUNK = 8192
MAX_TRACKED_KEYS = 200000
HEX = set("0123456789abcdef")


class NgramError(ValueError):
    pass


def _hex(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - HEX:
        raise NgramError(f"{name} must be a 64-character hex digest")


@dataclass(frozen=True)
class NgramConfig:
    tokenizer_sha256: str
    orders: tuple = (2, 3)
    heads: int = 4
    rows_per_head: int = 16384
    row_dim: int = 32
    seed: int = 0
    vocab_size: int = 32768
    special_ids: tuple = (0, 1, 2, 3, 4, 5, 6, 7)
    bos_id: int = 1
    eos_id: int = 2
    allow_bos_sentinel: bool = True
    max_chunk_tokens: int = MAX_CHUNK
    max_tracked_keys: int = MAX_TRACKED_KEYS

    def validate(self):
        _hex(self.tokenizer_sha256, "tokenizer_sha256")
        if tuple(self.orders) != (2, 3):
            raise NgramError("orders must be bigram and trigram")
        if not (1 <= self.heads <= MAX_HEADS):
            raise NgramError("heads out of bounds")
        if not (1 <= self.rows_per_head <= MAX_ROWS):
            raise NgramError("rows_per_head out of bounds")
        if not (1 <= self.row_dim <= 1024):
            raise NgramError("row_dim out of bounds")
        if type(self.seed) is not int or self.seed < 0:
            raise NgramError("seed must be nonnegative integer")
        if not (1 <= self.vocab_size <= 65536):
            raise NgramError("vocab_size out of bounds")
        if any(type(item) is not int or item < 0 or item >= self.vocab_size
               for item in self.special_ids):
            raise NgramError("special ids invalid")
        if self.bos_id not in self.special_ids or self.eos_id not in self.special_ids:
            raise NgramError("bos/eos must be special ids")
        if type(self.bos_id) is not int or type(self.eos_id) is not int:
            raise NgramError("bos/eos must be integers")
        if not (1 <= self.max_chunk_tokens <= MAX_CHUNK):
            raise NgramError("max_chunk_tokens out of bounds")
        if not (1 <= self.max_tracked_keys <= MAX_TRACKED_KEYS):
            raise NgramError("max_tracked_keys out of bounds")

    @property
    def parameter_count(self):
        return len(self.orders) * self.heads * self.rows_per_head * self.row_dim

    @property
    def parameter_bytes_fp32(self):
        return self.parameter_count * 4

    @property
    def parameter_bytes_int8(self):
        return self.parameter_count

    @property
    def table_rows(self):
        return {str(order): self.heads * self.rows_per_head for order in self.orders}

    def accounting(self):
        return {"orders": list(self.orders), "heads": self.heads,
                "rows_per_head": self.rows_per_head,
                "rows_total_per_order": {str(o): self.heads * self.rows_per_head
                                         for o in self.orders},
                "row_dim": self.row_dim,
                "parameter_count": self.parameter_count,
                "parameter_bytes_fp32": self.parameter_bytes_fp32,
                "parameter_bytes_int8": self.parameter_bytes_int8,
                "logical_lookup_bytes_per_token": len(self.orders) * self.heads * self.row_dim * 4,
                "cold_page_bytes_per_lookup_cap": 4096,
                "cold_page_bytes_per_token_cap": len(self.orders) * self.heads * 4096}


@dataclass
class NgramState:
    document_id: int | None = None
    position: int | None = None
    history: tuple = ()
    tokenizer_sha256: str = ""
    config_id: str = ""


class NgramAddresser:
    def __init__(self, config: NgramConfig):
        config.validate()
        self.config = config
        self.state = NgramState(tokenizer_sha256=config.tokenizer_sha256,
                                config_id=self._config_id())
        self._stats = {str(order): {
            "lookups": 0, "missing": 0, "unique_keys": 0,
            "duplicate_lookups": 0, "collisions": 0, "rows_used": 0,
            "heads": {str(head): {"lookups": 0, "unique_keys": 0,
                                  "duplicate_lookups": 0, "collisions": 0,
                                  "rows_used": 0}
                      for head in range(config.heads)}}
            for order in config.orders}
        self._seen_keys = set()
        self._row_owner = {}
        self._tracking_truncated = False

    def _config_id(self):
        payload = json.dumps(asdict(self.config), sort_keys=True,
                             separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def export_state(self):
        return {"document_id": self.state.document_id,
                "position": self.state.position,
                "history": [list(item) for item in self.state.history],
                "tokenizer_sha256": self.state.tokenizer_sha256,
                "config_id": self.state.config_id,
                "config": asdict(self.config)}

    def resume_state(self, state):
        if state.get("config_id") != self._config_id():
            raise NgramError("addresser config mismatch")
        if state.get("tokenizer_sha256") != self.config.tokenizer_sha256:
            raise NgramError("addresser tokenizer mismatch")
        history = state.get("history")
        if not isinstance(history, list) or any(
                not isinstance(item, list) or len(item) != 2
                or type(item[0]) is not int or type(item[1]) is not int
                for item in history):
            raise NgramError("addresser state history invalid")
        self.state = NgramState(
            document_id=state.get("document_id"),
            position=state.get("position"),
            history=tuple((item[0], item[1]) for item in history),
            tokenizer_sha256=self.config.tokenizer_sha256,
            config_id=self._config_id())
        return self

    def reset(self):
        self.state = NgramState(tokenizer_sha256=self.config.tokenizer_sha256,
                                config_id=self._config_id())

    def _row(self, order, head, tokens):
        hasher = hashlib.blake2b(digest_size=8, person=b"splotngram")
        hasher.update(struct.pack("<B", order))
        hasher.update(struct.pack("<B", head))
        hasher.update(struct.pack("<Q", self.config.seed))
        for token in tokens:
            hasher.update(struct.pack("<I", token))
        return int.from_bytes(hasher.digest(), "little") % self.config.rows_per_head

    def _track(self, order, head, tokens, row):
        key = (order, head, tuple(tokens))
        stats = self._stats[str(order)]
        head_stats = stats["heads"][str(head)]
        if len(self._seen_keys) >= self.config.max_tracked_keys and key not in self._seen_keys:
            raise NgramError("collision tracking cap exceeded")
        stats["lookups"] += 1
        head_stats["lookups"] += 1
        if key in self._seen_keys:
            stats["duplicate_lookups"] += 1
            head_stats["duplicate_lookups"] += 1
            return
        self._seen_keys.add(key)
        stats["unique_keys"] += 1
        head_stats["unique_keys"] += 1
        owner_key = (order, head, row)
        owner = self._row_owner.get(owner_key)
        if owner is not None and owner != key:
            stats["collisions"] += 1
            head_stats["collisions"] += 1
        elif owner is None:
            self._row_owner[owner_key] = key
            stats["rows_used"] += 1
            head_stats["rows_used"] += 1

    def _valid(self, tokens, document_ids, position_ids, valid):
        if not all(isinstance(value, list) for value in
                   (tokens, document_ids, position_ids, valid)):
            raise NgramError("all inputs must be lists")
        length = len(tokens)
        if length == 0 or length > self.config.max_chunk_tokens:
            raise NgramError("chunk length out of bounds")
        if any(len(value) != length for value in (document_ids, position_ids, valid)):
            raise NgramError("input length mismatch")
        for token in tokens:
            if type(token) is not int or not (0 <= token < self.config.vocab_size):
                raise NgramError("token id out of bounds")
        for doc, pos, flag in zip(document_ids, position_ids, valid):
            if type(doc) is not int or type(pos) is not int or type(flag) is not bool:
                raise NgramError("document/position/valid type invalid")
            if flag and (doc < 0 or pos < 0):
                raise NgramError("valid token has invalid document/position")
            if not flag and (doc != -1 or pos != 0):
                raise NgramError("padding token metadata invalid")

    def process_chunk(self, tokens, document_ids, position_ids, valid):
        self._valid(tokens, document_ids, position_ids, valid)
        addresses = []
        for token, doc, pos, flag in zip(tokens, document_ids, position_ids, valid):
            if not flag:
                self.state.document_id = None
                self.state.position = None
                self.state.history = ()
                addresses.append({str(order): None for order in self.config.orders})
                continue
            if doc != self.state.document_id:
                if self.state.document_id is not None and pos != 0:
                    raise NgramError("document change must start at position 0")
                if self.state.document_id is None and pos != 0:
                    raise NgramError("chunk must start at document position 0")
                self.state.document_id = doc
                self.state.position = pos
                self.state.history = ()
            else:
                if self.state.position is None or pos != self.state.position + 1:
                    raise NgramError("positions are not contiguous")
                self.state.position = pos
            row_by_order = {str(order): None for order in self.config.orders}
            if token in self.config.special_ids:
                if token == self.config.bos_id and self.config.allow_bos_sentinel:
                    self.state.history = ((token, pos),)
                else:
                    self.state.history = ()
                addresses.append(row_by_order)
                continue
            for order in self.config.orders:
                if len(self.state.history) < order - 1:
                    self._stats[str(order)]["missing"] += 1
                    continue
                window = self.state.history[-(order - 1):] + ((token, pos),)
                if any(item[0] in self.config.special_ids for item in window[:-1]):
                    if not (self.config.allow_bos_sentinel
                            and window[0][0] == self.config.bos_id
                            and window[0][1] == 0):
                        self._stats[str(order)]["missing"] += 1
                        continue
                for head in range(self.config.heads):
                    row = self._row(order, head, [item[0] for item in window])
                    self._track(order, head, [item[0] for item in window], row)
                    if row_by_order[str(order)] is None:
                        row_by_order[str(order)] = []
                    row_by_order[str(order)].append(row)
            self.state.history = self.state.history + ((token, pos),)
            keep = max(self.config.orders) - 1
            if len(self.state.history) > keep:
                self.state.history = self.state.history[-keep:]
            addresses.append(row_by_order)
        return addresses

    def stats(self):
        rows = 0
        collisions = 0
        for order in self.config.orders:
            rows += self._stats[str(order)]["rows_used"]
            collisions += self._stats[str(order)]["collisions"]
        return {"orders": self._stats, "rows_used_total": rows,
                "collisions_total": collisions,
                "unique_keys_total": len(self._seen_keys),
                "tracking_cap": self.config.max_tracked_keys,
                "tracking_truncated": self._tracking_truncated,
                "parameter_count": self.config.parameter_count,
                "parameter_bytes_fp32": self.config.parameter_bytes_fp32,
                "parameter_bytes_int8": self.config.parameter_bytes_int8}
