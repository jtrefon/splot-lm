"""Opt-in device-resident greedy D0/D2 and joint R2 shared-prefix decode.

The stochastic CPU float64 reference in :mod:`splot.speculative` is unchanged.
This module is greedy-only: it keeps logits and caches on device, transfers only
the selected scalar token, and never materializes a full CPU softmax.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DevicePrefix:
    length: int
    cache: object
    next_logits: torch.Tensor
    logits: torch.Tensor
    next_logits1: torch.Tensor | None = None
    logits1: torch.Tensor | None = None
    next_offset2: torch.Tensor | None = None
    offset2: torch.Tensor | None = None


@dataclass(frozen=True)
class DecodeResult:
    tokens: tuple
    prefix: DevicePrefix
    proposed: int
    accepted: int
    rejected: int
    rounds: int
    target_calls: int
    shallow_calls: int
    correction: int
    bonus: int


def greedy_token(logits: torch.Tensor) -> int:
    """Device argmax with first-index tie-breaking and finite/shape checks."""
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("greedy logits must be a nonempty 1-D tensor")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("greedy logits contain non-finite values")
    maximum = logits.max()
    index = (logits == maximum).nonzero(as_tuple=False)[0, 0]
    return int(index.item())


class DeviceRunner:
    """One logical readout/cache runner; all logits stay on device."""

    def __init__(self, model, *, loops=2, readouts=(2,), offset2_depths=(),
                 device=None):
        if model.training:
            raise ValueError("device runner requires eval model")
        self.model = model
        self.loops = int(loops)
        self.readouts = tuple(readouts)
        self.offset2_depths = tuple(offset2_depths)
        self.device = (next(model.parameters()).device if device is None
                       else torch.device(device))

    @torch.no_grad()
    def advance(self, prefix: DevicePrefix | None, tokens):
        if not tokens:
            raise ValueError("empty advance")
        start = 0 if prefix is None else prefix.length
        x = torch.tensor([tokens], dtype=torch.long, device=self.device)
        doc = torch.zeros_like(x)
        pos = torch.arange(start, start + len(tokens),
                           device=self.device)[None, :]
        out = self.model(
            x, doc, pos, torch.ones_like(x, dtype=torch.bool),
            loops=self.loops, readouts=self.readouts,
            offset2_depths=self.offset2_depths,
            cache=None if prefix is None else prefix.cache, use_cache=True)
        logits = {r: out.logits[r][0] for r in self.readouts}
        aux = {r: out.offset2[r][0] for r in self.offset2_depths}
        target = logits[self.loops]
        return DevicePrefix(
            length=start + len(tokens),
            cache=out.cache,
            next_logits=target[-1],
            logits=target,
            next_logits1=(logits[1][-1] if 1 in logits else None),
            logits1=(logits[1] if 1 in logits else None),
            next_offset2=(aux[1][-1] if 1 in aux else None),
            offset2=(aux[1] if 1 in aux else None),
        )


def decode_d0(runner: DeviceRunner, prompt, max_new_tokens, *, eos=None,
              forced_tokens=None, prefix=None):
    if not prompt or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid prompt/budget")
    state = prefix if prefix is not None else runner.advance(None, list(prompt))
    output = []
    calls = 0 if prefix is not None else 1
    for index in range(max_new_tokens):
        token = (int(forced_tokens[index]) if forced_tokens is not None
                 else greedy_token(state.next_logits))
        output.append(token)
        if eos is not None and token == eos:
            break
        state = runner.advance(state, [token])
        calls += 1
    return DecodeResult(tuple(output), state, 0, 0, 0, 0, calls, 0, 0, 0)


def _greedy_drafts_joint(state: DevicePrefix, count: int, forced, eos):
    if forced is not None:
        drafts = [int(value) for value in forced[:count]]
        if len(drafts) != count:
            raise ValueError("forced draft length mismatch")
        return drafts
    drafts = [greedy_token(state.next_logits1)]
    if count > 1 and (eos is None or drafts[0] != eos):
        drafts.append(greedy_token(state.next_offset2))
    return drafts[:count]


def decode_d2_joint(runner: DeviceRunner, prompt, max_new_tokens, *, eos=None,
                    forced_drafts=None, prefix=None):
    """Joint R2 D2: one prelude/first pass, distinct Q1/Q2 caches, transactional."""
    if not prompt or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid prompt/budget")
    state = prefix if prefix is not None else runner.advance(None, list(prompt))
    target_calls = 0 if prefix is not None else 1
    shallow_calls = 0
    output = []
    proposed = accepted = rejected = rounds = correction = bonus = 0
    forced_round = 0
    while len(output) < max_new_tokens:
        rounds += 1
        remaining = max_new_tokens - len(output)
        count = min(2, remaining)
        forced = None
        if forced_drafts is not None and forced_round < len(forced_drafts):
            forced = forced_drafts[forced_round]
            forced_round += 1
        drafts = _greedy_drafts_joint(state, count, forced, eos)
        count = len(drafts)
        if count < 1:
            raise ValueError("joint draft count mismatch")
        proposed += len(drafts)
        verified = runner.advance(state, drafts)
        target_calls += 1
        emitted = []
        failed = False
        for index, draft in enumerate(drafts):
            target_logits = state.next_logits if index == 0 else verified.logits[index - 1]
            target_token = greedy_token(target_logits)
            if draft == target_token:
                accepted += 1
                emitted.append(draft)
                if eos is not None and draft == eos:
                    state = runner.advance(state, emitted)
                    target_calls += 1
                    output.extend(emitted)
                    return DecodeResult(tuple(output), state, proposed, accepted,
                                        rejected, rounds, target_calls,
                                        shallow_calls, correction, bonus)
            else:
                rejected += 1
                correction += 1
                emitted.append(target_token)
                state = runner.advance(state, emitted)
                target_calls += 1
                failed = True
                break
        if failed:
            output.extend(emitted)
            if eos is not None and emitted[-1] == eos:
                break
            continue
        # All drafts accepted: verified cache is the committed joint state.
        state = verified
        if (eos is None or (emitted and emitted[-1] != eos)) \
                and len(output) + len(emitted) < max_new_tokens:
            token = greedy_token(state.next_logits)
            bonus += 1
            emitted.append(token)
            state = runner.advance(state, [token])
            target_calls += 1
        output.extend(emitted)
        if eos is not None and emitted and emitted[-1] == eos:
            break
    return DecodeResult(tuple(output), state, proposed, accepted, rejected,
                        rounds, target_calls, shallow_calls, correction, bonus)


def _greedy_drafts_separate(shallow: DevicePrefix, count: int, forced, eos):
    if forced is not None:
        drafts = [int(value) for value in forced[:count]]
        if len(drafts) != count:
            raise ValueError("forced draft length mismatch")
        return drafts
    drafts = [greedy_token(shallow.next_logits1)]
    if count > 1 and (eos is None or drafts[0] != eos):
        drafts.append(greedy_token(shallow.next_offset2))
    return drafts[:count]


def decode_d2_device(target: DeviceRunner, shallow: DeviceRunner, prompt,
                     max_new_tokens, *, eos=None, forced_drafts=None,
                     prefix_target=None, prefix_shallow=None):
    """Device-only D2 with separate target/shallow runners (fair non-joint D2)."""
    if not prompt or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid prompt/budget")
    t = (prefix_target if prefix_target is not None
         else target.advance(None, list(prompt)))
    s = (prefix_shallow if prefix_shallow is not None
         else shallow.advance(None, list(prompt)))
    target_calls = 0 if prefix_target is not None else 1
    shallow_calls = 0 if prefix_shallow is not None else 1
    output = []
    proposed = accepted = rejected = rounds = correction = bonus = 0
    forced_round = 0
    while len(output) < max_new_tokens:
        rounds += 1
        remaining = max_new_tokens - len(output)
        count = min(2, remaining)
        forced = None
        if forced_drafts is not None and forced_round < len(forced_drafts):
            forced = forced_drafts[forced_round]
            forced_round += 1
        drafts = _greedy_drafts_separate(s, count, forced, eos)
        count = len(drafts)
        if count < 1:
            raise ValueError("separate draft count mismatch")
        proposed += len(drafts)
        verified = target.advance(t, drafts)
        target_calls += 1
        emitted = []
        failed = False
        for index, draft in enumerate(drafts):
            target_logits = t.next_logits if index == 0 else verified.logits[index - 1]
            target_token = greedy_token(target_logits)
            if draft == target_token:
                accepted += 1
                emitted.append(draft)
                if eos is not None and draft == eos:
                    t = target.advance(t, emitted)
                    s = shallow.advance(s, emitted)
                    target_calls += 1
                    shallow_calls += 1
                    output.extend(emitted)
                    return DecodeResult(tuple(output), t, proposed, accepted,
                                        rejected, rounds, target_calls,
                                        shallow_calls, correction, bonus)
            else:
                rejected += 1
                correction += 1
                emitted.append(target_token)
                t = target.advance(t, emitted)
                s = shallow.advance(s, emitted)
                target_calls += 1
                shallow_calls += 1
                failed = True
                break
        if failed:
            output.extend(emitted)
            if eos is not None and emitted[-1] == eos:
                break
            continue
        t = verified
        s = shallow.advance(s, emitted)
        shallow_calls += 1
        if (eos is None or (emitted and emitted[-1] != eos)) \
                and len(output) + len(emitted) < max_new_tokens:
            token = greedy_token(t.next_logits)
            bonus += 1
            emitted.append(token)
            t = target.advance(t, [token])
            s = shallow.advance(s, [token])
            target_calls += 1
            shallow_calls += 1
        output.extend(emitted)
        if eos is not None and emitted and emitted[-1] == eos:
            break
    return DecodeResult(tuple(output), t, proposed, accepted, rejected,
                        rounds, target_calls, shallow_calls, correction, bonus)
