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
        self._last_gathers = {}
        parts = []
        for order_index in range(len(self.config.orders)):
            for head in range(self.config.heads):
                mask = valid[..., order_index, head]
                row_ids = rows[..., order_index, head]
                selected_ids = torch.unique(row_ids[mask], sorted=True)
                if selected_ids.numel():
                    gathered = self.table[order_index, head].index_select(
                        0, selected_ids).detach().requires_grad_(True)
                    inverse = torch.zeros_like(row_ids)
                    inverse[mask] = torch.searchsorted(selected_ids, row_ids[mask])
                    part = gathered[inverse] * mask.unsqueeze(-1)
                    self._last_gathers[(order_index, head)] = (
                        selected_ids, inverse, mask, gathered)
                else:
                    part = hidden.new_zeros((*hidden.shape[:2], self.config.row_dim))
                parts.append(part)
        e = torch.cat(parts, dim=-1)
        u = self.W_mem(e)
        gate = torch.sigmoid(self.W_gate(torch.cat((hidden, u), dim=-1)))
        return hidden + gate * u

    def compact_row_grads(self):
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
        if lr <= 0 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1) or eps <= 0:
            raise ValueError("invalid optimizer hyperparameters")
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
        """Update exactly the supplied selected-row gradients, atomically."""
        if not isinstance(grads, dict):
            raise ValueError("grads must be a dict")
        validated = {}
        for key, grad in grads.items():
            self._validate_key(key)
            if not isinstance(grad, torch.Tensor) or tuple(grad.shape) != tuple(self._shape[3:]):
                raise ValueError("row gradient shape mismatch")
            if grad.device != self.table.device:
                raise ValueError("row gradient device mismatch")
            if not bool(torch.isfinite(grad).all()):
                raise FloatingPointError("nonfinite row gradient")
            validated[key] = grad.detach()
        with torch.no_grad():
            for key in sorted(validated):
                grad = validated[key]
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
        for key, value in state.get("rows", {}).items():
            order, head, row = (int(item) for item in key.strip("()").split(","))
            m = value["m"]
            v = value["v"]
            if tuple(m.shape) != tuple(self._shape[3:]):
                raise ValueError("sparse row shape mismatch")
            loaded[(order, head, row)] = {"m": m.clone(), "v": v.clone(),
                                          "step": int(value["step"])}
        self.state = loaded
        return self
