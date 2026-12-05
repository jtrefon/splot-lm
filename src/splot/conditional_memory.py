"""Trainable causal conditional memory and compact sparse-row optimizer.

The table is physical shared memory; logical recurrent state is not duplicated.
Missing addresses are masked to zero and an all-missing token is an exact
identity path.  T0090 attempt-002 adds strict transaction ownership, batched
selected-row gradients/state and a verified precomputed address plan.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class MemoryConfig:
    d: int = 384
    orders: tuple = (2, 3)
    heads: int = 4
    rows: int = 4096
    row_dim: int = 32
    init_std: float = 0.02
    seed: int = 0
    vocab_size: int = 16384
    special_ids: tuple = (0, 1, 2, 3, 4, 5, 6, 7)
    bos_id: int = 1
    eos_id: int = 2
    allow_bos_sentinel: bool = True
    strict_handles: bool = False

    def validate(self):
        for name, value in (("d", self.d), ("heads", self.heads),
                            ("rows", self.rows), ("row_dim", self.row_dim)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be positive integer")
        if tuple(self.orders) != (2, 3):
            raise ValueError("orders must be (2,3)")
        if not math.isfinite(self.init_std) or self.init_std <= 0:
            raise ValueError("init_std invalid")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if tuple(self.special_ids) != tuple(sorted(set(self.special_ids))):
            raise ValueError("special ids must be unique and sorted")
        if any(type(item) is not int or item < 0 or item >= self.vocab_size
               for item in self.special_ids):
            raise ValueError("special ids invalid")
        if type(self.bos_id) is not int or type(self.eos_id) is not int:
            raise ValueError("bos/eos must be integers")
        if self.bos_id == self.eos_id:
            raise ValueError("bos and eos must differ")
        if (self.bos_id not in self.special_ids
                or self.eos_id not in self.special_ids):
            raise ValueError("bos/eos must be special ids")
        if type(self.allow_bos_sentinel) is not bool:
            raise ValueError("allow_bos_sentinel must be boolean")
        if type(self.strict_handles) is not bool:
            raise ValueError("strict_handles must be boolean")

    @property
    def K(self):
        return len(self.orders) * self.heads * self.row_dim

    def digest(self) -> str:
        payload = {
            "d": self.d, "orders": list(self.orders), "heads": self.heads,
            "rows": self.rows, "row_dim": self.row_dim,
            "init_std": self.init_std, "seed": self.seed,
            "vocab_size": self.vocab_size,
            "special_ids": list(self.special_ids),
            "bos_id": self.bos_id, "eos_id": self.eos_id,
            "allow_bos_sentinel": self.allow_bos_sentinel,
        }
        return hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class MemoryRowState:
    """Per-row causal address history at the end of a processed chunk."""

    document: int | None = None
    position: int | None = None
    history: tuple = ()
    ended: bool = False


@dataclass(frozen=True)
class MemoryCache:
    owner: object
    config_id: str
    rows: tuple


def _hash_row(config: MemoryConfig, order: int, head: int,
              tokens: tuple) -> int:
    hasher = hashlib.blake2b(digest_size=8, person=b"splotngram")
    hasher.update(struct.pack("<B", order))
    hasher.update(struct.pack("<B", head))
    hasher.update(struct.pack("<Q", config.seed))
    for token in tokens:
        hasher.update(struct.pack("<I", token))
    return int.from_bytes(hasher.digest(), "little") % config.rows


def _previous_repr(previous) -> list:
    if previous is None:
        return []
    values = []
    for state in previous:
        if state is None:
            values.append(None)
        elif isinstance(state, MemoryRowState):
            values.append([state.document, state.position,
                           [list(item) for item in state.history],
                           bool(state.ended)])
        else:
            raise ValueError("previous address state invalid")
    return values


def _plan_payload_digest(rows, mask, states, stats) -> str:
    hasher = hashlib.sha256()
    for value in (rows, mask):
        tensor = value.detach().cpu().contiguous()
        hasher.update(str(tuple(tensor.shape)).encode("ascii"))
        hasher.update(str(tensor.dtype).encode("ascii"))
        hasher.update(tensor.numpy().tobytes())
    hasher.update(json.dumps(_previous_repr(states), sort_keys=True,
                             separators=(",", ":")).encode())
    hasher.update(json.dumps(stats, sort_keys=True,
                             separators=(",", ":")).encode())
    return hasher.hexdigest()


@dataclass(frozen=True)
class MemoryAddressPlan:
    """Model-owned precomputed address plan with causal identity checks.

    The plan never accepts caller-supplied row IDs: it is produced by
    :class:`CausalMemoryAddresser` from the same input metadata, and forward
    revalidates the metadata fingerprint and the row/mask payload digest.
    """

    owner: object
    config_id: str
    fingerprint: str
    rows: torch.Tensor
    mask: torch.Tensor
    states: tuple
    stats: dict
    payload_digest: str
    metadata_bytes: int
    transfer_bytes: int

    def verify(self, owner, config_id: str, fingerprint: str) -> None:
        if self.owner is not owner:
            raise ValueError("address plan belongs to another model")
        if self.config_id != config_id:
            raise ValueError("address plan config mismatch")
        if self.fingerprint != fingerprint:
            raise ValueError("address plan input fingerprint mismatch")
        digest = _plan_payload_digest(self.rows, self.mask, self.states,
                                      self.stats)
        if digest != self.payload_digest:
            raise ValueError("address plan payload altered")


class CausalMemoryAddresser:
    """Bounded causal n-gram address builder with explicit missing row 0.

    Inputs are metadata lists (or CPU/accelerator tensors through
    :meth:`advance_tensors`).  Only the same-document valid prefix ending at
    the current token contributes.  BOS is an allowed document-start sentinel;
    EOS terminates the document; other control tokens and padding break the
    history.  Missing addresses are -1 in the row tensor and masked false,
    distinct from a valid row 0.
    """

    def __init__(self, config: MemoryConfig):
        config.validate()
        self.config = config

    @property
    def config_id(self) -> str:
        return self.config.digest()

    def _validate(self, tokens, docs, positions, valid):
        if not all(isinstance(value, list) for value in
                   (tokens, docs, positions, valid)):
            raise ValueError("address inputs must be lists")
        length = len(tokens)
        if length == 0:
            raise ValueError("empty address chunk")
        if any(len(value) != length for value in (docs, positions, valid)):
            raise ValueError("address input length mismatch")
        for token in tokens:
            if type(token) is not int or not 0 <= token < self.config.vocab_size:
                raise ValueError("token id out of bounds")
        for doc, pos, flag in zip(docs, positions, valid):
            if type(doc) is not int or type(pos) is not int or type(flag) is not bool:
                raise ValueError("document/position/valid type invalid")
            if flag and (doc < 0 or pos < 0):
                raise ValueError("valid token has invalid document/position")
            if not flag and (doc != -1 or pos != 0):
                raise ValueError("padding token metadata invalid")

    def advance(self, tokens, docs, positions, valid, previous=None):
        """Return (rows, mask, next_states, stats) for one chunk.

        ``previous`` is a sequence of :class:`MemoryRowState` or None values.
        The method is pure: a validation failure leaves the caller's previous
        states and cache untouched.
        """
        self._validate(tokens, docs, positions, valid)
        batch = len(previous) if previous is not None else 1
        if previous is None:
            previous = (None,) * batch
        if len(previous) != batch or not batch:
            raise ValueError("previous address state batch mismatch")
        # Inputs are batched as [B,T] lists flattened row-major.
        if len(tokens) % batch:
            raise ValueError("address chunk must be a rectangular batch")
        width = len(tokens) // batch
        rows = torch.full((batch, width, len(self.config.orders),
                           self.config.heads), -1, dtype=torch.long)
        mask = torch.zeros_like(rows, dtype=torch.bool)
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
                if not isinstance(state, MemoryRowState):
                    raise ValueError("previous address state invalid")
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
                        raise ValueError("document change must start at position 0")
                    if document is None and pos != 0:
                        raise ValueError("chunk must start at document position 0")
                    document = doc
                    position = pos
                    history = ()
                    ended = False
                else:
                    if ended:
                        raise ValueError("content after EOS in the same document")
                    if position is None or pos != position + 1:
                        raise ValueError("positions are not contiguous")
                    position = pos
                if token in self.config.special_ids:
                    if (token == self.config.bos_id and pos == 0
                            and self.config.allow_bos_sentinel):
                        history = ((token, pos),)
                        ended = False
                    elif token == self.config.eos_id:
                        history = ()
                        ended = True
                    else:
                        history = ()
                        ended = False
                    continue
                for order_index, order in enumerate(self.config.orders):
                    if len(history) < order - 1:
                        stats["missing"] += 1
                        continue
                    window = history[-(order - 1):] + ((token, pos),)
                    if any(item[0] in self.config.special_ids
                           for item in window[:-1]):
                        if not (self.config.allow_bos_sentinel
                                and window[0][0] == self.config.bos_id
                                and window[0][1] == 0):
                            stats["missing"] += 1
                            continue
                    key_tokens = tuple(item[0] for item in window)
                    for head in range(self.config.heads):
                        addr = _hash_row(self.config, order, head, key_tokens)
                        rows[row, index, order_index, head] = addr
                        mask[row, index, order_index, head] = True
                        key = (order, head, key_tokens)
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
                keep = max(self.config.orders) - 1
                if len(history) > keep:
                    history = history[-keep:]
            states.append(MemoryRowState(
                document=document, position=position,
                history=tuple(history), ended=ended))
        return rows, mask, tuple(states), stats

    def advance_tensors(self, input_ids, document_ids, position_ids, valid,
                        previous=None):
        """Tensor wrapper that performs one CPU metadata copy and validates."""
        tensors = (input_ids, document_ids, position_ids, valid)
        if any(not torch.is_tensor(value) for value in tensors):
            raise ValueError("address tensors required")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("empty or non-2-D address chunk")
        if any(value.shape != input_ids.shape for value in tensors[1:]):
            raise ValueError("address input shape mismatch")
        if any(value.dtype != torch.long for value in tensors[:3]) \
                or valid.dtype != torch.bool:
            raise ValueError("address input dtype mismatch")
        if any(value.device != input_ids.device for value in tensors[1:]):
            raise ValueError("address input device mismatch")
        cpu = tuple(value.detach().cpu().contiguous() for value in tensors)
        rows, mask, states, stats = self.advance(
            cpu[0].reshape(-1).tolist(), cpu[1].reshape(-1).tolist(),
            cpu[2].reshape(-1).tolist(), cpu[3].reshape(-1).tolist(),
            previous=previous)
        return rows, mask, states, stats

    def fingerprint_tensors(self, input_ids, document_ids, position_ids, valid,
                            previous=None) -> str:
        hasher = hashlib.sha256()
        hasher.update(b"splot-memory-address-plan-v1")
        for value in (input_ids, document_ids, position_ids, valid):
            tensor = value.detach().cpu().contiguous()
            hasher.update(str(tuple(tensor.shape)).encode("ascii"))
            hasher.update(str(tensor.dtype).encode("ascii"))
            hasher.update(tensor.numpy().tobytes())
        hasher.update(json.dumps(_previous_repr(previous), sort_keys=True,
                                 separators=(",", ":")).encode())
        return hasher.hexdigest()


def _metadata_bytes(tensors) -> int:
    return sum(value.numel() * value.element_size() for value in tensors)


class MemoryGradientHandle:
    """Durable token for one forward's compact selected-row gradients."""

    __slots__ = ("identifier", "owner", "gathers", "consumed", "closed")

    def __init__(self, identifier: int, owner, gathers: dict):
        self.identifier = identifier
        self.owner = owner
        self.gathers = gathers
        self.consumed = False
        self.closed = False


@dataclass(frozen=True)
class CompactRowGradientGroup:
    order: int
    head: int
    rows: torch.Tensor
    grad: torch.Tensor


class CompactRowGradients(Mapping):
    """Batched selected-row gradients with a lazy legacy mapping view."""

    __slots__ = ("groups", "_group_map")

    def __init__(self, groups):
        self.groups = tuple(groups)
        self._group_map = {(group.order, group.head): group
                           for group in self.groups}

    def __getitem__(self, key):
        if (not isinstance(key, tuple) or len(key) != 3
                or any(type(item) is not int for item in key)):
            raise KeyError(key)
        order, head, row = key
        group = self._group_map.get((order, head))
        if group is None:
            raise KeyError(key)
        index = int(torch.searchsorted(
            group.rows, torch.tensor(row, device=group.rows.device)).item())
        if index >= group.rows.numel() or int(group.rows[index]) != row:
            raise KeyError(key)
        return group.grad[index]

    def __iter__(self):
        for group in self.groups:
            for row in group.rows.detach().cpu().tolist():
                yield (group.order, group.head, int(row))

    def __len__(self):
        return sum(group.rows.numel() for group in self.groups)


def merge_compact_row_gradients(batches) -> CompactRowGradients:
    """Deterministically reduce repeated addresses across microbatch batches.

    Each ``(order, head)`` group concatenates rows, sorts unique IDs and
    accumulates duplicate gradients with ``index_add_``.  The result is the
    exact sum of the input contributions and does not depend on microbatch
    arrival order for a fixed set of rows.
    """
    grouped = {}
    for batch in batches:
        if not isinstance(batch, CompactRowGradients):
            raise ValueError("microbatch gradients must be CompactRowGradients")
        for group in batch.groups:
            if (tuple(group.rows.shape) != (group.grad.shape[0],)
                    or group.grad.ndim != 2):
                raise ValueError("compact gradient group shape mismatch")
            grouped.setdefault((group.order, group.head), []).append(group)
    merged = []
    for (order, head), groups in sorted(grouped.items()):
        dtype = groups[0].grad.dtype
        device = groups[0].grad.device
        width = groups[0].grad.shape[1]
        rows = []
        grads = []
        for group in groups:
            if group.grad.dtype != dtype or group.grad.device != device \
                    or group.grad.shape[1] != width:
                raise ValueError("compact gradient dtype/device/width mismatch")
            rows.append(group.rows)
            grads.append(group.grad)
        row = torch.cat(rows, dim=0)
        grad = torch.cat(grads, dim=0)
        unique, inverse = torch.unique(row, sorted=True, return_inverse=True)
        reduced = torch.zeros((unique.numel(), width), dtype=dtype,
                              device=device)
        reduced.index_add_(0, inverse, grad)
        merged.append(CompactRowGradientGroup(order, head, unique, reduced))
    return CompactRowGradients(merged)


class ConditionalMemory(nn.Module):
    """Early gated residual: h + sigmoid(gate([h,u])) * u, u = W_mem e."""

    def __init__(self, config: MemoryConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.table = nn.Parameter(torch.empty(
            len(config.orders), config.heads, config.rows, config.row_dim),
            requires_grad=False)
        self._pending_handle = None
        self._handle_counter = 0
        self._transaction_stats = {"missing_gradient_groups": 0,
                                   "transactions": 0, "committed": 0,
                                   "released": 0, "aborted": 0}
        self.W_mem = nn.Linear(config.K, config.d, bias=False)
        self.W_gate = nn.Linear(2 * config.d, 1, bias=True)
        with torch.no_grad():
            self.table.normal_(0.0, config.init_std)
            self.W_mem.weight.normal_(0.0, config.init_std)
            self.W_gate.weight.normal_(0.0, 0.01)
            self.W_gate.bias.fill_(0.5)  # live gate at initialization

    @property
    def pending_handle(self):
        return self._pending_handle

    @property
    def _last_gathers(self):
        """Compatibility view for qualified T0075/T0077 tests."""
        return {} if self._pending_handle is None else self._pending_handle.gathers

    @property
    def _pending_grads(self):
        return self._pending_handle is not None

    def transaction_stats(self):
        return dict(self._transaction_stats)

    def restore_transaction_stats(self, values):
        if not isinstance(values, dict):
            raise ValueError("transaction stats must be a dict")
        for key, value in values.items():
            if key in self._transaction_stats:
                self._transaction_stats[key] = int(value)
        return dict(self._transaction_stats)

    def forward(self, hidden, rows, valid=None):
        """hidden [B,T,d]; rows [B,T,orders,heads] row IDs; -1/mask is missing."""
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.d:
            raise ValueError("hidden shape must [B,T,d]")
        expected = (hidden.shape[0], hidden.shape[1], len(self.config.orders),
                    self.config.heads)
        if tuple(rows.shape) != expected:
            raise ValueError("rows shape mismatch")
        if valid is None:
            valid = rows >= 0
        if tuple(valid.shape) != expected or valid.dtype != torch.bool:
            raise ValueError("valid mask mismatch")
        if rows.dtype != torch.int64 or valid.device != hidden.device or rows.device != hidden.device:
            raise ValueError("rows/valid dtype or device mismatch")
        if bool(torch.any(valid & ((rows < 0) | (rows >= self.config.rows)))):
            raise ValueError("valid row out of bounds")
        training = torch.is_grad_enabled()
        if training and self._pending_handle is not None \
                and not self._pending_handle.closed:
            raise RuntimeError("previous compact gradient transaction not committed")
        gathers = {}
        parts = []
        for order_index in range(len(self.config.orders)):
            for head in range(self.config.heads):
                mask = valid[..., order_index, head]
                row_ids = rows[..., order_index, head]
                selected_ids = torch.unique(row_ids[mask], sorted=True)
                if selected_ids.numel():
                    gathered = self.table[order_index, head].index_select(
                        0, selected_ids).detach()
                    if training:
                        gathered.requires_grad_(True)
                    inverse = torch.zeros_like(row_ids)
                    inverse[mask] = torch.searchsorted(selected_ids, row_ids[mask])
                    part = gathered[inverse] * mask.unsqueeze(-1)
                    if training:
                        gathers[(order_index, head)] = (
                            selected_ids, inverse, mask, gathered)
                else:
                    part = hidden.new_zeros((*hidden.shape[:2], self.config.row_dim))
                parts.append(part)
        e = torch.cat(parts, dim=-1)
        u = self.W_mem(e)
        gate = torch.sigmoid(self.W_gate(torch.cat((hidden, u), dim=-1)))
        if training:
            self._handle_counter += 1
            self._transaction_stats["transactions"] += 1
            self._pending_handle = MemoryGradientHandle(
                self._handle_counter, self, gathers)
        return hidden + gate * u

    def _resolve_handle(self, handle):
        if handle is None:
            if self.config.strict_handles:
                raise RuntimeError("compact gradient handle is required")
            handle = self._pending_handle
        if (handle is None or handle is not self._pending_handle
                or handle.owner is not self):
            raise RuntimeError("missing or stale compact gradient handle")
        if handle.closed:
            raise RuntimeError("compact gradient handle is closed")
        return handle

    def compact_row_grads(self, handle=None) -> CompactRowGradients:
        """Validate every expected gradient, then consume the transaction.

        A present all-zero row gradient is valid and distinct from a missing
        address (which never creates a gather).  In strict mode a gather whose
        gradient is absent is an error, and no validation failure consumes the
        handle or mutates optimizer/table state.
        """
        handle = self._resolve_handle(handle)
        if handle.consumed:
            raise RuntimeError("compact gradient handle already consumed")
        groups = []
        missing = 0
        for key in sorted(handle.gathers):
            ids, _, _, gathered = handle.gathers[key]
            gradient = gathered.grad
            if gradient is None:
                missing += 1
                if self.config.strict_handles:
                    raise RuntimeError(
                        "missing selected-row gradient for order/head "
                        f"{key}")
                continue
            if tuple(gradient.shape) != (ids.numel(), self.config.row_dim):
                raise ValueError("selected-row gradient shape mismatch")
            if gradient.dtype != self.table.dtype \
                    or gradient.device != self.table.device:
                raise ValueError("selected-row gradient dtype/device mismatch")
            if not bool(torch.isfinite(gradient).all()):
                raise FloatingPointError("nonfinite selected-row gradient")
            groups.append(CompactRowGradientGroup(
                key[0], key[1], ids.detach(), gradient.detach()))
        self._transaction_stats["missing_gradient_groups"] += missing
        result = CompactRowGradients(groups)
        handle.consumed = True
        return result

    def release_compact_grads(self, handle=None, *, committed=False):
        """Close a consumed handle without necessarily committing an update.

        Gradient accumulation releases each microbatch handle after extracting
        its compact rows; one final optimizer transaction commits the whole
        accumulated update.  ``clear_compact_grads`` keeps its historical
        committed semantics.
        """
        handle = self._resolve_handle(handle)
        for _, _, _, gathered in handle.gathers.values():
            gathered.grad = None
        handle.closed = True
        if committed:
            self._transaction_stats["committed"] += 1
        else:
            self._transaction_stats["released"] += 1
        if self._pending_handle is handle:
            self._pending_handle = None

    def record_commit(self):
        """Record one committed accumulated update boundary."""
        if self._pending_handle is not None \
                and not self._pending_handle.closed:
            raise RuntimeError("cannot commit with an open gradient handle")
        self._transaction_stats["committed"] += 1

    def clear_compact_grads(self, handle=None):
        self.release_compact_grads(handle, committed=True)

    def abort_compact_grads(self, handle=None):
        handle = self._resolve_handle(handle)
        for _, _, _, gathered in handle.gathers.values():
            gathered.grad = None
        handle.closed = True
        self._transaction_stats["aborted"] += 1
        if self._pending_handle is handle:
            self._pending_handle = None

    def selected_rows(self, rows, valid=None):
        if valid is None:
            valid = rows >= 0
        selected = set()
        rows = rows.detach().cpu()
        valid = valid.detach().cpu()
        for b in range(rows.shape[0]):
            for t in range(rows.shape[1]):
                for oi in range(rows.shape[2]):
                    for h in range(rows.shape[3]):
                        if bool(valid[b, t, oi, h]):
                            selected.add((oi, h, int(rows[b, t, oi, h])))
        return selected

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def table_parameter_count(self):
        return self.table.numel()


@dataclass
class _RowGroupState:
    ids: torch.Tensor
    m: torch.Tensor
    v: torch.Tensor
    step: torch.Tensor


@dataclass(frozen=True)
class PreparedRowGroup:
    order: int
    head: int
    rows: torch.Tensor
    old: torch.Tensor
    updated: torch.Tensor
    new_ids: torch.Tensor
    new_m: torch.Tensor
    new_v: torch.Tensor
    new_step: torch.Tensor
    selected_rows: int
    zero_rows: int


SPARSE_STATE_VERSION = 3
PREPARED_STEP_VERSION = 3


@dataclass
class PreparedSparseStep:
    optimizer: object
    groups: tuple
    selected_rows: int
    zero_rows: int
    version: int = PREPARED_STEP_VERSION
    transaction_id: int = 0
    generation: int = 0
    state_revision: int = 0
    table_version: int = 0
    epoch: object = None
    staged_versions: tuple = ()
    applied: bool = False
    stale: bool = False


class _LegacySparseState(MutableMapping):
    """Live row view over the compact batched state for old callers/tests."""

    def __init__(self, optimizer):
        self.optimizer = optimizer

    def __getitem__(self, key):
        return self.optimizer._legacy_get(key)

    def __setitem__(self, key, value):
        self.optimizer._legacy_set(key, value)

    def __delitem__(self, key):
        self.optimizer._legacy_delete(key)

    def __iter__(self):
        for (order, head), group in sorted(self.optimizer._groups.items()):
            for row in group.ids.detach().cpu().tolist():
                yield (order, head, int(row))

    def __len__(self):
        return sum(group.ids.numel() for group in self.optimizer._groups.values())

    def __eq__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        if len(self) != len(other):
            return False
        for key in self:
            if key not in other:
                return False
            left = self[key]
            right = other[key]
            if not isinstance(right, Mapping) or set(left) != set(right):
                return False
            if left["step"] != right["step"]:
                return False
            for name in ("m", "v"):
                if not torch.equal(left[name], right[name]):
                    return False
        return True


class SparseRowAdamW:
    """Compact per-row AdamW; absent rows have no moments, step or decay.

    ``prepare`` validates every input and existing state group before any
    mutation and returns a versioned single-use prepared step.  ``apply``
    rechecks the optimizer epoch, state generation/revision, table version and
    staged tensor versions before replacing the table and compact batched
    state.  ``step_grads`` is the atomic wrapper.  The selected-row math, state
    lookup/merge and step counters are batched; only the legacy mapping adapter
    performs per-row Python metadata.  A fatal runtime/device failure during
    the final table copy is the documented crash boundary; recover from the
    last fully committed checkpoint, never a partially written one.
    """

    def __init__(self, table, *, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, skip_zero_grad=True):
        if not isinstance(table, nn.Parameter) or table.ndim != 4:
            raise ValueError("table must be a 4-D parameter")
        if (not math.isfinite(lr) or lr <= 0
                or not all(math.isfinite(x) and 0 <= x < 1 for x in betas)
                or not math.isfinite(eps) or eps <= 0
                or not math.isfinite(weight_decay) or weight_decay < 0
                or not isinstance(skip_zero_grad, bool)):
            raise ValueError("invalid optimizer hyperparameters")
        if not torch.is_floating_point(table):
            raise ValueError("table must be floating point")
        self.table = table
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.skip_zero_grad = bool(skip_zero_grad)
        self._groups = {}
        self._shape = tuple(table.shape)
        self._zero_rows_last = 0
        self._selected_rows_last = 0
        self._transactions = 0
        self._generation = 0
        self._state_revision = 0
        self._prepare_counter = 0
        self._outstanding = None
        self._epoch = object()

    @property
    def state(self):
        return _LegacySparseState(self)

    @property
    def outstanding(self):
        return self._outstanding

    @property
    def generation(self):
        return self._generation

    def zero_grad(self):
        self.table.grad = None

    def _validate_key(self, key):
        if (not isinstance(key, tuple) or len(key) != 3
                or any(type(item) is not int for item in key)):
            raise ValueError("row key must be (order,head,row) integers")
        order, head, row = key
        if not (0 <= order < self._shape[0] and 0 <= head < self._shape[1]
                and 0 <= row < self._shape[2]):
            raise ValueError("row key out of bounds")

    def _validate_tensor(self, value, name):
        if (not isinstance(value, torch.Tensor)
                or tuple(value.shape) != tuple(self._shape[3:])):
            raise ValueError(f"{name} row tensor shape invalid")
        if value.dtype != self.table.dtype:
            raise ValueError(f"{name} row tensor dtype mismatch")
        if value.device not in (self.table.device, torch.device("cpu")):
            raise ValueError(f"{name} row tensor device mismatch")
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"nonfinite {name} row tensor")

    def _validate_rows(self, rows, name):
        if not torch.is_tensor(rows) or rows.ndim != 1 \
                or rows.dtype != torch.int64:
            raise ValueError(f"{name} rows must be 1-D int64")
        if rows.numel() == 0:
            return
        if rows.device != self.table.device:
            raise ValueError(f"{name} rows device mismatch")
        if bool(torch.any(rows < 0)) or bool(
                torch.any(rows >= self._shape[2])):
            raise ValueError(f"{name} rows out of bounds")
        if rows.numel() > 1 and not bool(torch.all(rows[1:] > rows[:-1])):
            raise ValueError(f"{name} rows must be sorted unique")

    def _validate_state_group(self, key, group):
        if not isinstance(group, _RowGroupState):
            raise ValueError("compact sparse state group invalid")
        self._validate_rows(group.ids, "state")
        count = group.ids.numel()
        if (tuple(group.m.shape) != (count, self._shape[3])
                or tuple(group.v.shape) != (count, self._shape[3])):
            raise ValueError("compact sparse state shape mismatch")
        if group.m.dtype != self.table.dtype \
                or group.v.dtype != self.table.dtype:
            raise ValueError("compact sparse state dtype mismatch")
        if group.m.device != self.table.device \
                or group.v.device != self.table.device:
            raise ValueError("compact sparse state device mismatch")
        if group.step.dtype != torch.int64 or group.step.ndim != 1 \
                or group.step.numel() != count:
            raise ValueError("compact sparse step invalid")
        if bool(torch.any(group.step < 0)):
            raise ValueError("compact sparse step invalid")
        if not bool(torch.isfinite(group.m).all()) \
                or not bool(torch.isfinite(group.v).all()):
            raise FloatingPointError("nonfinite compact sparse state")
        if bool(torch.any(group.v < 0)):
            raise FloatingPointError("negative sparse variance")

    def _coerce_groups(self, grads):
        if isinstance(grads, CompactRowGradients):
            return grads.groups
        if not isinstance(grads, Mapping):
            raise ValueError("grads must be a compact batch or mapping")
        items = {}
        for key, grad in grads.items():
            self._validate_key(key)
            self._validate_tensor(grad, "gradient")
            if grad.device != self.table.device:
                raise ValueError("gradient device mismatch")
            items.setdefault(key[:2], []).append((key[2], grad.detach()))
        groups = []
        for (order, head), values in sorted(items.items()):
            values.sort(key=lambda item: item[0])
            rows = torch.tensor([row for row, _ in values], dtype=torch.long,
                                device=self.table.device)
            grad = torch.stack([value for _, value in values], dim=0)
            groups.append(CompactRowGradientGroup(order, head, rows, grad))
        return tuple(groups)

    def _lookup_state(self, state, rows):
        if state is None or state.ids.numel() == 0:
            zeros = torch.zeros((rows.numel(), self._shape[3]),
                                 dtype=self.table.dtype,
                                 device=self.table.device)
            return (zeros, torch.zeros_like(zeros),
                    torch.zeros(rows.numel(), dtype=torch.long,
                                device=self.table.device))
        index = torch.searchsorted(state.ids, rows)
        clipped = index.clamp_max(state.ids.numel() - 1)
        matched = (index < state.ids.numel()) & (state.ids[clipped] == rows)
        old_m = torch.zeros((rows.numel(), self._shape[3]),
                            dtype=self.table.dtype, device=self.table.device)
        old_v = torch.zeros_like(old_m)
        old_step = torch.zeros(rows.numel(), dtype=torch.long,
                               device=self.table.device)
        old_m[matched] = state.m[clipped[matched]]
        old_v[matched] = state.v[clipped[matched]]
        old_step[matched] = state.step[clipped[matched]]
        return old_m, old_v, old_step

    def _merge_state(self, state, rows, m, v, step):
        if state is None or state.ids.numel() == 0:
            return rows, m, v, step
        index = torch.searchsorted(state.ids, rows)
        clipped = index.clamp_max(state.ids.numel() - 1)
        matched = (index < state.ids.numel()) & (state.ids[clipped] == rows)
        keep = torch.ones(state.ids.numel(), dtype=torch.bool,
                          device=self.table.device)
        keep[index[matched]] = False
        new_ids = torch.cat((state.ids[keep], rows))
        new_m = torch.cat((state.m[keep], m))
        new_v = torch.cat((state.v[keep], v))
        new_step = torch.cat((state.step[keep], step))
        order = torch.argsort(new_ids)
        return (new_ids[order], new_m[order], new_v[order],
                new_step[order])

    def _validate_prepared_group(self, group: PreparedRowGroup):
        if not isinstance(group, PreparedRowGroup):
            raise ValueError("prepared row group invalid")
        count = group.rows.numel()
        if (tuple(group.old.shape) != (count, self._shape[3])
                or tuple(group.updated.shape) != (count, self._shape[3])
                or tuple(group.new_ids.shape) != (group.new_ids.numel(),)
                or tuple(group.new_m.shape) != (group.new_ids.numel(),
                                                self._shape[3])
                or tuple(group.new_v.shape) != tuple(group.new_m.shape)
                or tuple(group.new_step.shape) != (group.new_ids.numel(),)):
            raise ValueError("prepared row group shape mismatch")
        for name, value in (("old", group.old), ("updated", group.updated),
                            ("new_m", group.new_m), ("new_v", group.new_v)):
            if value.dtype != self.table.dtype \
                    or value.device != self.table.device:
                raise ValueError(f"prepared {name} dtype/device mismatch")
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError(f"nonfinite prepared {name}")
        if bool(torch.any(group.new_v < 0)):
            raise FloatingPointError("negative prepared sparse variance")
        if group.new_step.dtype != torch.int64 \
                or bool(torch.any(group.new_step <= 0)):
            raise ValueError("prepared sparse step invalid")
        if int(group.selected_rows) != count:
            raise ValueError("prepared selected-row count mismatch")
        if int(group.zero_rows) < 0:
            raise ValueError("prepared zero-row count invalid")

    def _stage_versions(self, groups):
        staged = []
        for group in groups:
            for tensor in (group.rows, group.updated, group.new_ids,
                           group.new_m, group.new_v, group.new_step):
                staged.append((tensor, int(tensor._version)))
        return tuple(staged)

    def prepare(self, grads) -> PreparedSparseStep:
        """Validate all gradients and compact state, then stage the update.

        Validation is nonmutating.  A successful prepare becomes the single
        outstanding staged transaction; an earlier outstanding step becomes
        stale.  ``apply`` rechecks the epoch, table version, state revision and
        staged tensor versions before any table/state replacement.
        """
        groups = self._coerce_groups(grads)
        for key in sorted(self._groups):
            self._validate_state_group(key, self._groups[key])
        prepared = []
        total_selected = 0
        total_zero = 0
        beta1, beta2 = self.betas
        with torch.no_grad():
            for group in sorted(groups, key=lambda item: (item.order, item.head)):
                self._validate_rows(group.rows, "gradient")
                if group.grad.dtype != self.table.dtype \
                        or group.grad.device != self.table.device \
                        or group.grad.ndim != 2 \
                        or group.grad.shape[0] != group.rows.numel() \
                        or group.grad.shape[1] != self._shape[3]:
                    raise ValueError("gradient matrix shape/dtype/device mismatch")
                if not bool(torch.isfinite(group.grad).all()):
                    raise FloatingPointError("nonfinite selected-row gradient")
                if self.skip_zero_grad:
                    nonzero = torch.any(group.grad != 0, dim=1)
                else:
                    nonzero = torch.ones(group.rows.numel(), dtype=torch.bool,
                                         device=self.table.device)
                zero_rows = int((~nonzero).sum())
                total_zero += zero_rows
                rows = group.rows[nonzero]
                if rows.numel() == 0:
                    continue
                grad = group.grad[nonzero]
                total_selected += rows.numel()
                state = self._groups.get((group.order, group.head))
                old_m, old_v, old_step = self._lookup_state(state, rows)
                # Preserve the frozen attempt-001 elementwise order:
                # ``add_(grad, alpha)`` and ``addcmul_(grad, grad, value)``.
                m = old_m * beta1 + (1 - beta1) * grad
                v = old_v * beta2 + (1 - beta2) * grad * grad
                step = old_step + 1
                bias1 = 1 - beta1 ** step.to(dtype=m.dtype)
                bias2 = 1 - beta2 ** step.to(dtype=m.dtype)
                old_values = self.table.data[group.order, group.head].index_select(
                    0, rows)
                rows_current = old_values
                if self.weight_decay:
                    rows_current = rows_current * (1 - self.lr * self.weight_decay)
                update = self.lr * (m / bias1.unsqueeze(1)) / (
                    (v / bias2.unsqueeze(1)).sqrt() + self.eps)
                updated = rows_current - update
                new_ids, new_m, new_v, new_step = self._merge_state(
                    state, rows, m, v, step)
                candidate = PreparedRowGroup(
                    group.order, group.head, rows, old_values, updated,
                    new_ids, new_m, new_v, new_step, int(rows.numel()),
                    zero_rows)
                self._validate_prepared_group(candidate)
                prepared.append(candidate)
        if self._outstanding is not None:
            self._outstanding.stale = True
        self._prepare_counter += 1
        step = PreparedSparseStep(
            self, tuple(prepared), total_selected, total_zero,
            version=PREPARED_STEP_VERSION,
            transaction_id=self._prepare_counter,
            generation=self._generation,
            state_revision=self._state_revision,
            table_version=int(self.table._version),
            epoch=self._epoch,
            staged_versions=self._stage_versions(prepared))
        self._outstanding = step
        return step

    def apply(self, prepared: PreparedSparseStep):
        if not isinstance(prepared, PreparedSparseStep) \
                or prepared.optimizer is not self:
            raise ValueError("prepared sparse step belongs to another optimizer")
        if prepared.version != PREPARED_STEP_VERSION:
            raise ValueError("prepared sparse step version mismatch")
        if prepared.applied:
            raise RuntimeError("prepared sparse step already applied")
        if prepared.stale or prepared is not self._outstanding:
            raise RuntimeError("stale prepared sparse step")
        if prepared.epoch is not self._epoch:
            raise RuntimeError("prepared sparse step predates optimizer reload")
        if (prepared.generation != self._generation
                or prepared.state_revision != self._state_revision):
            raise RuntimeError("sparse optimizer state generation mismatch")
        if int(self.table._version) != prepared.table_version:
            raise RuntimeError("table mutated after sparse prepare")
        for tensor, version in prepared.staged_versions:
            if int(tensor._version) != version:
                raise RuntimeError("staged sparse data mutated after prepare")
        for group in prepared.groups:
            self._validate_prepared_group(group)
        # Stage the whole table and state map locally, then swap atomically.
        # A validation failure leaves the live table/moments untouched; a
        # fatal runtime/device failure during the final copy is the documented
        # crash boundary and is recovered from the last committed checkpoint.
        with torch.no_grad():
            staged_table = self.table.detach().clone()
            staged_groups = dict(self._groups)
            for group in prepared.groups:
                staged_table[group.order, group.head].index_copy_(
                    0, group.rows, group.updated)
                staged_groups[(group.order, group.head)] = _RowGroupState(
                    group.new_ids, group.new_m, group.new_v, group.new_step)
            self.table.data.copy_(staged_table)
            self._groups = staged_groups
        prepared.applied = True
        self._outstanding = None
        self._generation += 1
        self._state_revision += 1
        self._zero_rows_last = prepared.zero_rows
        self._selected_rows_last = prepared.selected_rows
        self._transactions += 1

    def step_grads(self, grads):
        self.apply(self.prepare(grads))

    def step(self, touched_rows):
        touched = sorted(set(touched_rows))
        if self.table.grad is None:
            raise RuntimeError("table gradient missing")
        grads = {key: self.table.grad[key].detach() for key in touched}
        self.step_grads(grads)

    def inventory(self) -> dict:
        rows = sum(group.ids.numel() for group in self._groups.values())
        elements = sum(group.m.numel() + group.v.numel()
                       for group in self._groups.values())
        bytes_ = sum(group.m.numel() * group.m.element_size()
                     + group.v.numel() * group.v.element_size()
                     + group.step.numel() * group.step.element_size()
                     for group in self._groups.values())
        finite = all(bool(torch.isfinite(group.m).all())
                     and bool(torch.isfinite(group.v).all())
                     and bool(torch.all(group.step >= 0))
                     for group in self._groups.values())
        return {"rows": rows, "elements": elements, "bytes": bytes_,
                "groups": len(self._groups), "finite": finite,
                "generation": self._generation,
                "outstanding": self._outstanding is not None,
                "transactions": self._transactions,
                "selected_rows_last": self._selected_rows_last,
                "zero_rows_last": self._zero_rows_last,
                "step_max": max((int(group.step.max())
                                 for group in self._groups.values()
                                 if group.step.numel()), default=0)}

    # -- legacy row mapping ------------------------------------------------
    def _legacy_get(self, key):
        self._validate_key(key)
        order, head, row = key
        group = self._groups.get((order, head))
        if group is None:
            raise KeyError(key)
        index = int(torch.searchsorted(group.ids, torch.tensor(
            row, device=self.table.device)).item())
        if index >= group.ids.numel() or int(group.ids[index]) != row:
            raise KeyError(key)
        return {"m": group.m[index], "v": group.v[index],
                "step": int(group.step[index])}

    def _legacy_set(self, key, value):
        self._validate_key(key)
        self._state_revision += 1
        if not isinstance(value, Mapping) or set(value) != {"m", "v", "step"}:
            raise ValueError("sparse row state fields invalid")
        # Direct legacy mutation is intentionally validation-light so adversarial
        # tests can plant bad state; ``prepare`` validates every group before
        # any table or moment mutation.
        for name in ("m", "v"):
            tensor = value[name]
            if not isinstance(tensor, torch.Tensor) \
                    or tuple(tensor.shape) != tuple(self._shape[3:]):
                raise ValueError(f"{name} row tensor shape invalid")
            if tensor.dtype != self.table.dtype:
                raise ValueError(f"{name} row tensor dtype mismatch")
            if tensor.device not in (self.table.device, torch.device("cpu")):
                raise ValueError(f"{name} row tensor device mismatch")
        if type(value["step"]) is not int or value["step"] < 0:
            raise ValueError("sparse row step invalid")
        order, head, row = key
        m = value["m"].detach().to(self.table.device)
        v = value["v"].detach().to(self.table.device)
        step = torch.tensor([value["step"]], dtype=torch.long,
                            device=self.table.device)
        group = self._groups.get((order, head))
        if group is None:
            self._groups[(order, head)] = _RowGroupState(
                torch.tensor([row], dtype=torch.long, device=self.table.device),
                m.unsqueeze(0), v.unsqueeze(0), step)
            return
        index = torch.searchsorted(group.ids, torch.tensor(
            row, device=self.table.device))
        if index < group.ids.numel() and int(group.ids[index]) == row:
            group.m[index] = m
            group.v[index] = v
            group.step[index] = step[0]
            return
        insert = int(index.item())
        ids = torch.cat((group.ids[:insert],
                         torch.tensor([row], dtype=torch.long,
                                      device=self.table.device),
                         group.ids[insert:]))
        self._groups[(order, head)] = _RowGroupState(
            ids, torch.cat((group.m[:insert], m.unsqueeze(0), group.m[insert:])),
            torch.cat((group.v[:insert], v.unsqueeze(0), group.v[insert:])),
            torch.cat((group.step[:insert], step, group.step[insert:])))

    def _legacy_delete(self, key):
        self._validate_key(key)
        self._state_revision += 1
        order, head, row = key
        group = self._groups.get((order, head))
        if group is None:
            raise KeyError(key)
        index = int(torch.searchsorted(group.ids, torch.tensor(
            row, device=self.table.device)).item())
        if index >= group.ids.numel() or int(group.ids[index]) != row:
            raise KeyError(key)
        keep = torch.ones(group.ids.numel(), dtype=torch.bool,
                          device=self.table.device)
        keep[index] = False
        if bool(keep.any()):
            self._groups[(order, head)] = _RowGroupState(
                group.ids[keep], group.m[keep], group.v[keep],
                group.step[keep])
        else:
            del self._groups[(order, head)]

    # -- state -------------------------------------------------------------
    def state_dict(self):
        groups = {}
        for (order, head), group in sorted(self._groups.items()):
            groups[f"{order},{head}"] = {
                "ids": group.ids.detach().clone(),
                "m": group.m.detach().clone(),
                "v": group.v.detach().clone(),
                "step": group.step.detach().clone()}
        return {
            "format": "splot-sparse-row-adamw-v3",
            "transaction_version": SPARSE_STATE_VERSION,
            "generation": self._generation,
            "transactions": self._transactions,
            "selected_rows_last": self._selected_rows_last,
            "zero_rows_last": self._zero_rows_last,
            "shape": self._shape,
            "lr": self.lr,
            "betas": self.betas,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "skip_zero_grad": self.skip_zero_grad,
            "groups": groups,
        }

    def _load_config(self, state):
        if not isinstance(state, dict):
            raise ValueError("sparse optimizer state must be a dict")
        if tuple(state.get("shape", ())) != self._shape:
            raise ValueError("sparse optimizer table shape mismatch")
        if (state.get("lr") != self.lr
                or tuple(state.get("betas", ())) != self.betas
                or state.get("eps") != self.eps
                or state.get("weight_decay") != self.weight_decay
                or state.get("skip_zero_grad") != self.skip_zero_grad):
            raise ValueError("sparse optimizer config mismatch")

    def _parse_group_key(self, key):
        if not isinstance(key, str) or key.count(",") != 1:
            raise ValueError("sparse group key invalid")
        try:
            order, head = (int(item.strip()) for item in key.split(","))
        except ValueError as exc:
            raise ValueError("sparse group key invalid") from exc
        if not (0 <= order < self._shape[0] and 0 <= head < self._shape[1]):
            raise ValueError("sparse group key out of bounds")
        return order, head

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise ValueError("sparse optimizer state must be a dict")
        state_format = state.get("format")
        if state_format is not None and state_format not in (
                "splot-sparse-row-adamw-v1", "splot-sparse-row-adamw-v2",
                "splot-sparse-row-adamw-v3"):
            raise ValueError("unsupported sparse state format")
        if state_format is None and "rows" not in state:
            raise ValueError("legacy sparse state must contain rows")
        self._load_config(state)
        loaded = {}
        if "groups" in state:
            raw = state["groups"]
            if not isinstance(raw, dict):
                raise ValueError("sparse group state invalid")
            for raw_key, value in raw.items():
                key = self._parse_group_key(raw_key)
                if key in loaded:
                    raise ValueError("duplicate sparse group key")
                if not isinstance(value, dict) \
                        or set(value) != {"ids", "m", "v", "step"}:
                    raise ValueError("sparse group fields invalid")
                ids = value["ids"]
                m, v = value["m"], value["v"]
                step = value["step"]
                if not torch.is_tensor(ids) or ids.dtype != torch.int64:
                    raise ValueError("sparse group ids invalid")
                ids = ids.detach().to(self.table.device)
                self._validate_rows(ids, "state")
                count = ids.numel()
                for name, tensor in (("m", m), ("v", v)):
                    if not torch.is_tensor(tensor) or tensor.ndim != 2 \
                            or tuple(tensor.shape) != (count, self._shape[3]):
                        raise ValueError(f"sparse group {name} shape invalid")
                    if tensor.dtype != self.table.dtype:
                        raise ValueError(f"sparse group {name} dtype mismatch")
                if not torch.is_tensor(step) or step.dtype != torch.int64 \
                        or step.ndim != 1 or step.numel() != count:
                    raise ValueError("sparse group step invalid")
                group = _RowGroupState(
                    ids, m.detach().to(self.table.device).clone(),
                    v.detach().to(self.table.device).clone(),
                    step.detach().to(self.table.device).clone())
                self._validate_state_group(key, group)
                loaded[key] = group
        else:
            raw_rows = state.get("rows", {})
            if not isinstance(raw_rows, dict):
                raise ValueError("sparse row state invalid")
            items = {}
            for key, value in raw_rows.items():
                if not isinstance(key, str):
                    raise ValueError("sparse row key must be a string")
                parts = key.strip("()").split(",")
                if len(parts) != 3:
                    raise ValueError("sparse row key invalid")
                try:
                    parsed = tuple(int(item.strip()) for item in parts)
                except ValueError as exc:
                    raise ValueError("sparse row key invalid") from exc
                self._validate_key(parsed)
                if parsed in items:
                    raise ValueError("duplicate sparse row key")
                if not isinstance(value, dict) \
                        or set(value) != {"m", "v", "step"}:
                    raise ValueError("sparse row state fields invalid")
                m, v = value["m"], value["v"]
                self._validate_tensor(m, "m")
                self._validate_tensor(v, "v")
                if bool(torch.any(v < 0)):
                    raise FloatingPointError("negative sparse variance")
                if type(value["step"]) is not int or value["step"] < 0:
                    raise ValueError("sparse row step invalid")
                items[parsed] = (m.detach().to(self.table.device),
                                 v.detach().to(self.table.device),
                                 int(value["step"]))
            by_group = {}
            for (order, head, row), (m, v, step) in sorted(items.items()):
                by_group.setdefault((order, head), []).append(
                    (row, m, v, step))
            for key, values in by_group.items():
                values.sort(key=lambda item: item[0])
                ids = torch.tensor([row for row, _, _, _ in values],
                                   dtype=torch.long, device=self.table.device)
                loaded[key] = _RowGroupState(
                    ids,
                    torch.stack([m for _, m, _, _ in values]),
                    torch.stack([v for _, _, v, _ in values]),
                    torch.tensor([step for _, _, _, step in values],
                                 dtype=torch.long, device=self.table.device))
                self._validate_state_group(key, loaded[key])
        generation = int(state.get("generation", 0))
        transactions = int(state.get("transactions", 0))
        selected_last = int(state.get("selected_rows_last", 0))
        zero_last = int(state.get("zero_rows_last", 0))
        if min(generation, transactions, selected_last, zero_last) < 0:
            raise ValueError("sparse state counters invalid")
        self._groups = loaded
        self._generation = generation
        self._transactions = transactions
        self._selected_rows_last = selected_last
        self._zero_rows_last = zero_last
        self._state_revision += 1
        self._outstanding = None
        self._epoch = object()
        return self
