"""Independent FP64 reference for T0091 pass-specific sparse routing.

This module deliberately does not call ``SparseFFN.forward`` or reuse its
expert modules.  It consumes detached copies of the physical weights and
expresses routing, top-2 normalization and expert aggregation with explicit
matrix operations and Python loops.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def stable_softmax(logits):
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    values = shifted.exp()
    return values / values.sum(dim=-1, keepdim=True)


def route_oracle(hidden, weight, topk):
    """Independent route logits/probabilities/stable-tie top-k/weights."""
    logits = hidden @ weight.transpose(0, 1)
    probabilities = stable_softmax(logits)
    selected = probabilities.argsort(dim=-1, descending=True,
                                     stable=True)[:, :topk]
    weights = probabilities.gather(1, selected)
    weights = weights / weights.sum(-1, keepdim=True)
    return {"logits": logits, "probabilities": probabilities,
            "selected": selected, "weights": weights}


def _expert(hidden, gate, up, down):
    return F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up),
                    down)


@dataclass
class UntiedWeights:
    router: torch.Tensor
    pass_router: torch.Tensor | None
    shared: tuple
    experts: list


def untied_weights(module):
    """Copy physical weights into independent leaf tensors for the oracle."""
    def copy(parameter):
        return parameter.detach().clone().requires_grad_(True)

    experts = [tuple(copy(parameter) for parameter in
                     (expert.gate.weight, expert.up.weight, expert.down.weight))
               for expert in module.experts]
    shared = tuple(copy(parameter) for parameter in
                   (module.shared.gate.weight, module.shared.up.weight,
                    module.shared.down.weight))
    return UntiedWeights(
        router=copy(module.router.weight),
        pass_router=(copy(module.pass_router.weight)
                     if module.pass_router is not None else None),
        shared=shared, experts=experts)


def reference_forward(x, valid, weights: UntiedWeights, *, pass_id=1,
                      topk=2):
    """Explicit FP64 reference output and route record for one logical pass."""
    if x.ndim != 3 or valid.shape != x.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("expected [B,T,d] and bool valid [B,T]")
    if pass_id not in (1, 2):
        raise ValueError("logical pass must be 1 or 2")
    router = weights.router if pass_id == 1 else weights.pass_router
    if router is None:
        raise ValueError("missing pass-router weights")
    flat = x.reshape(-1, x.shape[-1])
    indices = valid.reshape(-1).nonzero().flatten()
    hidden = flat.index_select(0, indices)
    route = route_oracle(hidden, router, topk)
    if not hidden.shape[0]:
        return torch.zeros_like(x), route
    gate, up, down = weights.shared
    y = _expert(hidden, gate, up, down)
    selected = route["selected"]
    route_weights = route["weights"]
    for expert_id, (expert_gate, expert_up, expert_down) in enumerate(
            weights.experts):
        rows, slots = (selected == expert_id).nonzero(as_tuple=True)
        if rows.numel():
            contribution = _expert(hidden.index_select(0, rows), expert_gate,
                                   expert_up, expert_down)
            y = y.index_add(0, rows,
                            contribution * route_weights[rows, slots, None])
    out = torch.zeros_like(flat)
    out.index_copy_(0, indices, y.to(flat.dtype))
    return out.reshape_as(x), route
