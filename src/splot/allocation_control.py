"""Actual memory-free allocation-matched control C0 for SPLOT Nano.

C0 adds exactly 1,147,649 trainable physical parameters over I0 using a dense
post-prelude residual adapter.  It has no lookup, table, frozen filler or
inert padding.  The adapter is intentionally capacity-matched, not
compute-matched: its active linear work is reported explicitly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .dense import RMSNorm
from .sparse import SPLOTLM

C0_HIDDEN1 = 543
C0_HIDDEN2 = 1011
C0_PARAMETERS = 1_147_649


class DenseCapacityControl(nn.Module):
    """d -> h1 -> h2 -> d residual with an explicit scalar per-token gate."""

    def __init__(self, config, *, hidden1=C0_HIDDEN1, hidden2=C0_HIDDEN2):
        super().__init__()
        if type(hidden1) is not int or type(hidden2) is not int \
                or hidden1 < 1 or hidden2 < 1:
            raise ValueError("capacity widths must be positive integers")
        self.d = config.width
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.W1 = nn.Linear(self.d, hidden1, bias=False)
        self.W2 = nn.Linear(hidden1, hidden2, bias=False)
        self.W3 = nn.Linear(hidden2, self.d, bias=False)
        self.bias1 = nn.Parameter(torch.zeros(hidden1))
        self.bias2 = nn.Parameter(torch.zeros(hidden2))
        self.norm = RMSNorm(self.d, config.eps)
        self.gate_weight = nn.Parameter(torch.zeros(()))
        self.gate_bias = nn.Parameter(torch.tensor(0.5))
        for module in (self.W1, self.W2, self.W3):
            nn.init.normal_(module.weight, std=config.init_std)
        nn.init.ones_(self.norm.weight)
        self.expected_parameters = (self.d * hidden1 + hidden1 * hidden2
                                    + hidden2 * self.d + hidden1 + hidden2
                                    + self.d + 2)

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def active_linear_macs_per_token(self):
        return self.d * self.hidden1 + self.hidden1 * self.hidden2 \
            + self.hidden2 * self.d

    def forward(self, hidden):
        if hidden.ndim != 3 or hidden.shape[-1] != self.d:
            raise ValueError("capacity control expects [B,T,d]")
        u = F.silu(self.W1(hidden) + self.bias1)
        v = self.W2(u) + self.bias2
        w = self.norm(self.W3(v))
        gate = torch.sigmoid(
            self.gate_weight * w.mean(dim=-1, keepdim=True) + self.gate_bias)
        return gate * w


class SPLOTCapacityLM(SPLOTLM):
    """I0 + meaningful memory-free capacity control C0; opt-in only."""

    def __init__(self, config, *, expert_intermediate=None, pass_routers=1,
                 hidden1=C0_HIDDEN1, hidden2=C0_HIDDEN2):
        super().__init__(config, expert_intermediate=expert_intermediate,
                         pass_routers=pass_routers)
        self.control = DenseCapacityControl(
            config.dense, hidden1=hidden1, hidden2=hidden2)
        if (config.dense.width == 384 and hidden1 == C0_HIDDEN1
                and hidden2 == C0_HIDDEN2
                and self.control.parameter_count() != C0_PARAMETERS):
            raise RuntimeError("C0 parameter identity mismatch")

    def parameter_count(self):
        return super().parameter_count() + self.control.parameter_count()

    def control_parameter_count(self):
        return self.control.parameter_count()

    def control_active_macs_per_token(self):
        return self.control.active_linear_macs_per_token()

    def _prelude_residual(self, x, valid):
        return x + self.control(x) * valid[..., None]
