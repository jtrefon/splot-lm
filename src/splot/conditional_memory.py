"""T0075 isolated trainable conditional memory and sparse-row optimizer.

Not integrated into SPLOT forward. The table is physical shared memory; logical
recurrent state is not duplicated. Missing addresses are masked to zero and an
all-missing token is an exact identity path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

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

    def validate(self):
        for name, value in (("d", self.d), ("heads", self.heads),
                            ("rows", self.rows), ("row_dim", self.row_dim)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be positive integer")
        if tuple(self.orders) != (2, 3):
            raise ValueError("orders must be (2,3)")
        if not math.isfinite(self.init_std) or self.init_std <= 0:
            raise ValueError("init_std invalid")

    @property
    def K(self):
        return len(self.orders) * self.heads * self.row_dim


class ConditionalMemory(nn.Module):
    """Early gated residual: h + sigmoid(gate([h,u])) * u, u = W_mem e."""

    def __init__(self, config: MemoryConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.table = nn.Parameter(torch.empty(
            len(config.orders), config.heads, config.rows, config.row_dim),
            requires_grad=False)
        self._last_gathers = {}
        self._pending_grads = False
        self.W_mem = nn.Linear(config.K, config.d, bias=False)
        self.W_gate = nn.Linear(2 * config.d, 1, bias=True)
        with torch.no_grad():
            self.table.normal_(0.0, config.init_std)
            self.W_mem.weight.normal_(0.0, config.init_std)
            self.W_gate.weight.normal_(0.0, 0.01)
            self.W_gate.bias.fill_(0.5)  # live gate at initialization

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
        if torch.is_grad_enabled() and self._pending_grads:
            raise RuntimeError("previous compact gradient transaction not committed")
        self._last_gathers = {}
        parts = []
        for order_index in range(len(self.config.orders)):
            for head in range(self.config.heads):
                mask = valid[..., order_index, head]
                row_ids = rows[..., order_index, head]
                selected_ids = torch.unique(row_ids[mask], sorted=True)
                if selected_ids.numel():
                    gathered = self.table[order_index, head].index_select(
                        0, selected_ids).detach()
                    if torch.is_grad_enabled():
                        gathered.requires_grad_(True)
                    inverse = torch.zeros_like(row_ids)
                    inverse[mask] = torch.searchsorted(selected_ids, row_ids[mask])
                    part = gathered[inverse] * mask.unsqueeze(-1)
                    if torch.is_grad_enabled():
                        self._last_gathers[(order_index, head)] = (
                            selected_ids, inverse, mask, gathered)
                else:
                    part = hidden.new_zeros((*hidden.shape[:2], self.config.row_dim))
                parts.append(part)
        e = torch.cat(parts, dim=-1)
        u = self.W_mem(e)
        gate = torch.sigmoid(self.W_gate(torch.cat((hidden, u), dim=-1)))
        if torch.is_grad_enabled():
            self._pending_grads = True
        return hidden + gate * u

    def compact_row_grads(self):
        if not self._pending_grads:
            raise RuntimeError("no outstanding compact gradient transaction")
        grads = {}
        for (order_index, head), (ids, _, _, gathered) in self._last_gathers.items():
            if gathered.grad is None:
                continue
            grad = gathered.grad.detach()
            if not bool(torch.isfinite(grad).all()):
                raise FloatingPointError("nonfinite selected-row gradient")
            for index, row in enumerate(ids.detach().cpu().tolist()):
                grads[(order_index, head, int(row))] = grad[index].detach().clone()
        return grads

    def clear_compact_grads(self):
        for _, _, _, gathered in self._last_gathers.values():
            gathered.grad = None
        self._last_gathers = {}
        self._pending_grads = False

    def abort_compact_grads(self):
        self.clear_compact_grads()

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
    """Per-row AdamW reference; absent rows have no moments, step or decay."""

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

    def step_grads(self, grads):
        """Vectorized selected-row AdamW; metadata mapping only in Python."""
        if not isinstance(grads, dict):
            raise ValueError("grads must be a dict")
        validated = {}
        for key, grad in grads.items():
            self._validate_key(key)
            if not isinstance(grad, torch.Tensor) or tuple(grad.shape) != tuple(self._shape[3:]):
                raise ValueError("row gradient shape mismatch")
            if grad.device != self.table.device or grad.dtype != self.table.dtype:
                raise ValueError("row gradient device/dtype mismatch")
            if not bool(torch.isfinite(grad).all()):
                raise FloatingPointError("nonfinite row gradient")
            validated[key] = grad.detach()
        groups = {}
        for key, grad in validated.items():
            groups.setdefault(key[:2], []).append((key[2], grad))
        with torch.no_grad():
            for (order, head), items in sorted(groups.items()):
                rows = torch.tensor([row for row, _ in items],
                                    dtype=torch.long, device=self.table.device)
                grad = torch.stack([g for _, g in items], dim=0)
                if self.skip_zero_grad:
                    nonzero = torch.any(grad != 0, dim=1)
                    rows = rows[nonzero]
                    grad = grad[nonzero]
                if rows.numel() == 0:
                    continue
                keys = [(order, head, int(row)) for row in rows.detach().cpu().tolist()]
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
                        old_m.append(state["m"])
                        old_v.append(state["v"])
                        steps.append(state["step"])
                m = torch.stack(old_m, 0)
                v = torch.stack(old_v, 0)
                step = torch.tensor(steps, dtype=torch.long, device=self.table.device) + 1
                beta1, beta2 = self.betas
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                bias1 = (1 - beta1 ** step.float()).unsqueeze(1)
                bias2 = (1 - beta2 ** step.float()).unsqueeze(1)
                rows_current = self.table.data[order, head].index_select(0, rows)
                if self.weight_decay:
                    rows_current = rows_current * (1 - self.lr * self.weight_decay)
                update = self.lr * (m / bias1) / ((v / bias2).sqrt() + self.eps)
                self.table.data[order, head].index_put_((rows,), rows_current - update)
                for index, key in enumerate(keys):
                    self.state[key] = {"m": m[index].detach().clone(),
                                       "v": v[index].detach().clone(),
                                       "step": int(step[index].detach().cpu())}

    def step(self, touched_rows):
        touched = sorted(set(touched_rows))
        if self.table.grad is None:
            raise RuntimeError("table gradient missing")
        for key in touched:
            self._validate_key(key)
        with torch.no_grad():
            for key in touched:
                grad = self.table.grad[key].detach()
                if not bool(torch.isfinite(grad).all()):
                    raise FloatingPointError("nonfinite row gradient")
                if self.skip_zero_grad and not bool(torch.any(grad != 0)):
                    continue
                state = self.state.get(key)
                if state is None:
                    state = {"m": torch.zeros_like(grad), "v": torch.zeros_like(grad),
                             "step": 0}
                    self.state[key] = state
                state["step"] += 1
                beta1, beta2 = self.betas
                state["m"].mul_(beta1).add_(grad, alpha=1 - beta1)
                state["v"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                m_hat = state["m"] / (1 - beta1 ** state["step"])
                v_hat = state["v"] / (1 - beta2 ** state["step"])
                if self.weight_decay:
                    self.table.data[key].mul_(1 - self.lr * self.weight_decay)
                self.table.data[key].addcdiv_(m_hat, v_hat.sqrt().add_(self.eps),
                                              value=-self.lr)

    def state_dict(self):
        return {"shape": self._shape, "lr": self.lr, "betas": self.betas,
                "eps": self.eps, "weight_decay": self.weight_decay,
                "skip_zero_grad": self.skip_zero_grad,
                "rows": {str(key): {"m": value["m"].detach().clone(),
                                    "v": value["v"].detach().clone(),
                                    "step": value["step"]}
                         for key, value in sorted(self.state.items())}}

    def load_state_dict(self, state):
        if tuple(state.get("shape", ())) != self._shape:
            raise ValueError("sparse optimizer table shape mismatch")
        if (state.get("lr") != self.lr or tuple(state.get("betas")) != self.betas
                or state.get("eps") != self.eps
                or state.get("weight_decay") != self.weight_decay
                or state.get("skip_zero_grad") != self.skip_zero_grad):
            raise ValueError("sparse optimizer config mismatch")
        loaded = {}
        raw_rows = state.get("rows", {})
        if not isinstance(raw_rows, dict):
            raise ValueError("sparse row state invalid")
        for key, value in raw_rows.items():
            order, head, row = (int(item) for item in key.strip("()").split(","))
            self._validate_key((order, head, row))
            if not isinstance(value, dict) or set(value) != {"m", "v", "step"}:
                raise ValueError("sparse row state fields invalid")
            m, v = value["m"], value["v"]
            if (not isinstance(m, torch.Tensor) or not isinstance(v, torch.Tensor)
                    or tuple(m.shape) != tuple(self._shape[3:])
                    or tuple(v.shape) != tuple(self._shape[3:])
                    or m.dtype != self.table.dtype or v.dtype != self.table.dtype
                    or not bool(torch.isfinite(m).all())
                    or not bool(torch.isfinite(v).all())
                    or type(value["step"]) is not int or value["step"] < 0):
                raise ValueError("sparse row state invalid")
            loaded[(order, head, row)] = {
                "m": m.detach().clone().to(self.table.device),
                "v": v.detach().clone().to(self.table.device),
                "step": int(value["step"])}
        self.state = loaded
        return self
