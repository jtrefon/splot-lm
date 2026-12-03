"""T0075 isolated trainable conditional memory and sparse-row optimizer.

Not integrated into SPLOT forward. The table is physical shared memory; logical
recurrent state is not duplicated. Missing addresses are masked to zero and an
all-missing token is an exact identity path.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class CausalMemoryAddresser:
    """Bounded causal n-gram address builder with explicit missing row 0.

    Inputs are metadata lists (or tensors convertible on CPU).  Only the
    same-document valid prefix ending at the current token contributes.  BOS is
    an allowed document-start sentinel; EOS terminates the document; other
    control tokens and padding break the history.  Missing addresses are -1
    in the row tensor and masked false, distinct from a valid row 0.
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



class MemoryGradientHandle:
    """Durable token for one forward's compact selected-row gradients."""

    __slots__ = ("identifier", "gathers", "consumed", "closed")

    def __init__(self, identifier: int, gathers: dict):
        self.identifier = identifier
        self.gathers = gathers
        self.consumed = False
        self.closed = False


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
            self._pending_handle = MemoryGradientHandle(
                self._handle_counter, gathers)
        return hidden + gate * u

    def _resolve_handle(self, handle):
        if handle is None:
            if self.config.strict_handles:
                raise RuntimeError("compact gradient handle is required")
            handle = self._pending_handle
        if handle is None or handle is not self._pending_handle:
            raise RuntimeError("missing or stale compact gradient handle")
        if handle.closed:
            raise RuntimeError("compact gradient handle is closed")
        return handle

    def compact_row_grads(self, handle=None):
        handle = self._resolve_handle(handle)
        if handle.consumed:
            raise RuntimeError("compact gradient handle already consumed")
        grads = {}
        for (order_index, head), (ids, _, _, gathered) in sorted(
                handle.gathers.items()):
            if gathered.grad is None:
                continue
            grad = gathered.grad.detach()
            if not bool(torch.isfinite(grad).all()):
                raise FloatingPointError("nonfinite selected-row gradient")
            for index, row in enumerate(ids.detach().cpu().tolist()):
                grads[(order_index, head, int(row))] = grad[index].detach().clone()
        handle.consumed = True
        return grads

    def clear_compact_grads(self, handle=None):
        handle = self._resolve_handle(handle)
        for _, _, _, gathered in handle.gathers.values():
            gathered.grad = None
        handle.closed = True
        if self._pending_handle is handle:
            self._pending_handle = None

    def abort_compact_grads(self, handle=None):
        self.clear_compact_grads(handle)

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


class SparseRowAdamW:
    """Compact per-row AdamW; absent rows have no moments, step or decay.

    ``step_grads`` validates every input and prepares every group update before
    mutating the table or state.  The selected-row math is vectorized; only
    metadata keys are handled in Python.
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
        self.state = {}
        self._shape = tuple(table.shape)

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

    def step_grads(self, grads):
        """Validate all input, prepare all groups, then apply atomically."""
        if not isinstance(grads, dict):
            raise ValueError("grads must be a dict")
        validated = {}
        for key, grad in grads.items():
            self._validate_key(key)
            self._validate_tensor(grad, "gradient")
            if grad.device != self.table.device:
                raise ValueError("gradient device mismatch")
            validated[key] = grad.detach()
        groups = {}
        for key, grad in validated.items():
            groups.setdefault(key[:2], []).append((key[2], grad))
        prepared = []
        with torch.no_grad():
            for (order, head), items in sorted(groups.items()):
                items = sorted(items, key=lambda item: item[0])
                rows = torch.tensor([row for row, _ in items],
                                    dtype=torch.long, device=self.table.device)
                grad = torch.stack([value for _, value in items], dim=0)
                if self.skip_zero_grad:
                    nonzero = torch.any(grad != 0, dim=1)
                    rows = rows[nonzero]
                    grad = grad[nonzero]
                if rows.numel() == 0:
                    continue
                keys = [(order, head, int(row))
                        for row in rows.detach().cpu().tolist()]
                old_m = []
                old_v = []
                steps = []
                for key in keys:
                    state = self.state.get(key)
                    if state is None:
                        old_m.append(torch.zeros_like(grad[0]))
                        old_v.append(torch.zeros_like(grad[0]))
                        steps.append(0)
                    else:
                        if (state["m"].dtype != self.table.dtype
                                or state["v"].dtype != self.table.dtype
                                or state["m"].device != self.table.device
                                or state["v"].device != self.table.device):
                            raise ValueError("sparse state dtype/device mismatch")
                        if bool(torch.any(state["v"] < 0)):
                            raise FloatingPointError("negative sparse variance")
                        old_m.append(state["m"])
                        old_v.append(state["v"])
                        steps.append(int(state["step"]))
                m = torch.stack(old_m, 0)
                v = torch.stack(old_v, 0)
                step = torch.tensor(steps, dtype=torch.long,
                                    device=self.table.device) + 1
                beta1, beta2 = self.betas
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                bias1 = (1 - beta1 ** step.to(dtype=m.dtype)).unsqueeze(1)
                bias2 = (1 - beta2 ** step.to(dtype=m.dtype)).unsqueeze(1)
                rows_current = self.table.data[order, head].index_select(0, rows)
                if self.weight_decay:
                    rows_current = rows_current * (1 - self.lr * self.weight_decay)
                update = self.lr * (m / bias1) / ((v / bias2).sqrt() + self.eps)
                prepared.append((order, head, rows, rows_current - update,
                                 m, v, step, keys))
            # All validation and math succeeded; only now mutate.
            for order, head, rows, updated, m, v, step, keys in prepared:
                self.table.data[order, head].index_copy_(0, rows, updated)
                step_values = step.detach().cpu().tolist()
                for index, key in enumerate(keys):
                    # Views avoid one device copy per selected row; the
                    # selected-row math itself is already vectorized.
                    self.state[key] = {
                        "m": m[index],
                        "v": v[index],
                        "step": int(step_values[index])}

    def step(self, touched_rows):
        touched = sorted(set(touched_rows))
        if self.table.grad is None:
            raise RuntimeError("table gradient missing")
        grads = {key: self.table.grad[key].detach() for key in touched}
        self.step_grads(grads)

    def state_dict(self):
        return {
            "shape": self._shape,
            "lr": self.lr,
            "betas": self.betas,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "skip_zero_grad": self.skip_zero_grad,
            "rows": {str(key): {"m": value["m"].detach().clone(),
                                "v": value["v"].detach().clone(),
                                "step": value["step"]}
                     for key, value in sorted(self.state.items())}}

    def load_state_dict(self, state):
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
        loaded = {}
        raw_rows = state.get("rows", {})
        if not isinstance(raw_rows, dict):
            raise ValueError("sparse row state invalid")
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
            if parsed in loaded:
                raise ValueError("duplicate sparse row key")
            if not isinstance(value, dict) or set(value) != {"m", "v", "step"}:
                raise ValueError("sparse row state fields invalid")
            m, v = value["m"], value["v"]
            self._validate_tensor(m, "m")
            self._validate_tensor(v, "v")
            if bool(torch.any(v < 0)):
                raise FloatingPointError("negative sparse variance")
            if type(value["step"]) is not int or value["step"] < 0:
                raise ValueError("sparse row step invalid")
            loaded[parsed] = {
                "m": m.detach().clone().to(self.table.device),
                "v": v.detach().clone().to(self.table.device),
                "step": int(value["step"])}
        self.state = loaded
        return self
