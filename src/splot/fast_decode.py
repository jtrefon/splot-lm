"""Opt-in device-resident greedy D0/D2 and joint R2 shared-prefix decode.

The stochastic CPU float64 reference in :mod:`splot.speculative` is unchanged.
This module is greedy-only: it keeps logits and caches on device, transfers only
selected scalar tokens, and never materializes a full CPU softmax.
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
    # A prefix is only valid for the exact readout/offset-2 contract that
    # produced it.  Keeping these fields on the prefix prevents a shallow or
    # joint prefix from being silently reused by the anchored runner.
    readouts: tuple = ()
    offset2_depth: int | None = None


@dataclass(frozen=True)
class DecodeResult:
    tokens: tuple
    prefix: DevicePrefix
    shallow_prefix: DevicePrefix | None
    proposed: int
    accepted: int
    rejected: int
    rounds: int
    target_calls: int
    shallow_calls: int
    correction: int
    bonus: int
    rejected_offsets: tuple
    eos_committed: bool
    first_proposed: int = 0
    first_accepted: int = 0
    second_proposed: int = 0
    second_accepted: int = 0
    second_verified: int = 0


def greedy_token(logits: torch.Tensor) -> int:
    """Low-sync device argmax; valid -inf support, reject NaN/+inf/all-masked."""
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("greedy logits must be a nonempty 1-D tensor")
    if bool(torch.isnan(logits).any()) or bool(torch.isposinf(logits).any()):
        raise ValueError("greedy logits contain NaN or +inf")
    if not bool(torch.isfinite(logits).any()):
        raise ValueError("greedy logits are all masked")
    return int(torch.argmax(logits).item())


def require_prefix_compatible(model):
    """Joint R1/R2 sharing requires depth-independent prefix computation."""
    c = model.config
    if (c.depth_embedding or c.injection != "none"
            or c.residual_scale != "unscaled" or c.max_loops < 2):
        raise ValueError("joint R2 sharing requires prefix-compatible recurrence")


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
        if len(self.offset2_depths) > 1:
            raise ValueError("at most one offset-2 depth is supported")
        if self.offset2_depths and self.offset2_depths[0] not in self.readouts:
            raise ValueError("offset-2 depth must be a selected readout")
        if self.loops not in self.readouts:
            raise ValueError("target loop depth must be a selected readout")
        self.offset2_depth = (self.offset2_depths[0]
                              if self.offset2_depths else None)
        parameter_device = next(model.parameters()).device
        if device is None:
            self.device = parameter_device
        else:
            requested = torch.device(device)
            if requested.type != parameter_device.type or (
                    requested.index is not None
                    and requested.index != parameter_device.index):
                raise ValueError("runner device does not match model device")
            self.device = parameter_device
        self.vocab = model.config.dense.vocab_size
        if self.loops == 2 and (
                (self.readouts == (1, 2) and self.offset2_depths == (1,))
                or (self.readouts == (2,) and self.offset2_depths == (2,))):
            require_prefix_compatible(model)

    def _validate_prefix(self, prefix: DevicePrefix) -> None:
        if not isinstance(prefix, DevicePrefix):
            raise TypeError("prefix must be DevicePrefix")
        cache = prefix.cache
        if cache is None:
            raise ValueError("prefix cache is missing")
        if cache.owner is not self.model._cache_owner:
            raise ValueError("prefix cache owner mismatch")
        if (cache.loops != self.loops or cache.readouts != self.readouts
                or cache.algorithm != self.model.config.gdn_algorithm):
            raise ValueError("prefix cache depth/readout/algorithm mismatch")
        if prefix.readouts != self.readouts:
            raise ValueError("prefix readout identity mismatch")
        if prefix.offset2_depth != self.offset2_depth:
            raise ValueError("prefix offset-2 identity mismatch")
        if len(cache.rows) != 1 or cache.rows[0].length != prefix.length:
            raise ValueError("prefix length/row mismatch")
        if prefix.length < 1:
            raise ValueError("prefix must contain at least one token")
        if prefix.next_logits.device != self.device \
                or prefix.logits.device != self.device:
            raise ValueError("prefix device mismatch")
        if prefix.next_logits.shape != (self.vocab,) \
                or prefix.logits.ndim != 2 or prefix.logits.shape[-1] != self.vocab:
            raise ValueError("prefix logits shape mismatch")
        if 1 in self.readouts:
            if prefix.next_logits1 is None or prefix.logits1 is None:
                raise ValueError("prefix is missing R1 logits")
            if prefix.next_logits1.device != self.device:
                raise ValueError("prefix R1 device mismatch")
        else:
            if prefix.next_logits1 is not None or prefix.logits1 is not None:
                raise ValueError("unexpected R1 logits on prefix")
        if self.offset2_depth is not None:
            if prefix.next_offset2 is None or prefix.offset2 is None:
                raise ValueError("prefix is missing offset-2 logits")
            if prefix.next_offset2.device != self.device:
                raise ValueError("prefix offset-2 device mismatch")
            if prefix.next_offset2.shape != (self.vocab,) \
                    or prefix.offset2.ndim != 2 \
                    or prefix.offset2.shape[-1] != self.vocab:
                raise ValueError("prefix offset-2 shape mismatch")
        else:
            if prefix.next_offset2 is not None or prefix.offset2 is not None:
                raise ValueError("unexpected offset-2 logits on prefix")

    @torch.no_grad()
    def advance(self, prefix: DevicePrefix | None, tokens):
        if not tokens:
            raise ValueError("empty advance")
        if prefix is not None:
            self._validate_prefix(prefix)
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
        offset2 = (aux[self.offset2_depth]
                   if self.offset2_depth is not None else None)
        return DevicePrefix(
            length=start + len(tokens),
            cache=out.cache,
            next_logits=target[-1],
            logits=target,
            next_logits1=(logits[1][-1] if 1 in logits else None),
            logits1=(logits[1] if 1 in logits else None),
            next_offset2=(offset2[-1] if offset2 is not None else None),
            offset2=offset2,
            readouts=self.readouts,
            offset2_depth=self.offset2_depth,
        )


def decode_d0(runner: DeviceRunner, prompt, max_new_tokens, *, eos=None,
              forced_tokens=None, prefix=None, commit_observer=None):
    if not prompt or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid prompt/budget")
    state = prefix if prefix is not None else runner.advance(None, list(prompt))
    output = []
    calls = 0 if prefix is not None else 1
    rejected_offsets = ()
    for index in range(max_new_tokens):
        token = (int(forced_tokens[index]) if forced_tokens is not None
                 else greedy_token(state.next_logits))
        output.append(token)
        state = runner.advance(state, [token])
        calls += 1
        if commit_observer is not None:
            commit_observer(round=index + 1, committed=(token,), state=state,
                            shallow_state=None, failed=False,
                            rejected_offsets=())
        if eos is not None and token == eos:
            break
    return DecodeResult(tuple(output), state, None, 0, 0, 0, 0, calls, 0,
                        0, 0, rejected_offsets,
                        bool(eos is not None and output and output[-1] == eos))


def _greedy_drafts_joint(state, count, forced, eos):
    if forced is not None:
        drafts = [int(value) for value in forced[:count]]
        if len(drafts) != count:
            raise ValueError("forced draft length mismatch")
        return drafts
    drafts = [greedy_token(state.next_logits1)]
    if count > 1 and (eos is None or drafts[0] != eos):
        drafts.append(greedy_token(state.next_offset2))
    return drafts[:count]


def require_anchored_runner(runner: DeviceRunner) -> None:
    """Full-depth anchored D2 uses target R2 for both the anchor and offset 2."""
    if (runner.loops != 2 or runner.readouts != (2,)
            or runner.offset2_depths != (2,)):
        raise ValueError(
            "anchored D2 requires loops=2, readouts=(2,), "
            "offset2_depths=(2,)")


def _greedy_drafts_anchored(state, count, forced, eos):
    if forced is not None:
        drafts = [int(value) for value in forced[:count]]
        if len(drafts) != count:
            raise ValueError("forced draft length mismatch")
        return drafts
    drafts = [greedy_token(state.next_logits)]
    if count > 1 and (eos is None or drafts[0] != eos):
        if state.next_offset2 is None:
            raise ValueError("anchored D2 requires target offset-2 logits")
        drafts.append(greedy_token(state.next_offset2))
    return drafts[:count]


def decode_d2_anchored(runner: DeviceRunner, prompt, max_new_tokens, *,
                       eos=None, forced_drafts=None, prefix=None,
                       commit_observer=None):
    """Opt-in full-depth anchored greedy D2.

    The first draft is the target R2 argmax at the committed position, so it
    is a guaranteed anchor under unforced greedy decoding.  The second draft
    is the target R2 offset-2 prediction from the same committed position.
    Verification still uses the target R2 logits at each verified position.
    Both core passes are retained; the shallow coda is never run.
    """
    if not prompt or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid prompt/budget")
    require_anchored_runner(runner)
    state = prefix if prefix is not None else runner.advance(None, list(prompt))
    target_calls = 0 if prefix is not None else 1
    output = []
    proposed = accepted = rejected = rounds = correction = bonus = 0
    first_proposed = first_accepted = second_proposed = second_accepted = 0
    second_verified = 0
    rejected_offsets = []
    forced_round = 0
    eos_committed = False
    while len(output) < max_new_tokens:
        rounds += 1
        remaining = max_new_tokens - len(output)
        count = min(2, remaining)
        forced = None
        if forced_drafts is not None and forced_round < len(forced_drafts):
            forced = forced_drafts[forced_round]
            forced_round += 1
        drafts = _greedy_drafts_anchored(state, count, forced, eos)
        count = len(drafts)
        if count < 1:
            raise ValueError("anchored draft count mismatch")
        proposed += len(drafts)
        if count >= 1:
            first_proposed += 1
        if count == 2:
            second_proposed += 1
        verified = runner.advance(state, drafts)
        target_calls += 1
        emitted = []
        failed = False
        round_offsets = []
        for index, draft in enumerate(drafts):
            if index == 1:
                second_verified += 1
            target_logits = (state.next_logits if index == 0
                             else verified.logits[index - 1])
            target_token = greedy_token(target_logits)
            if draft == target_token:
                accepted += 1
                if index == 0:
                    first_accepted += 1
                else:
                    second_accepted += 1
                emitted.append(draft)
                if eos is not None and draft == eos:
                    state = runner.advance(state, emitted)
                    target_calls += 1
                    output.extend(emitted)
                    eos_committed = True
                    if commit_observer is not None:
                        commit_observer(round=rounds, committed=tuple(emitted),
                                        state=state, shallow_state=None,
                                        failed=False, rejected_offsets=())
                    return DecodeResult(
                        tuple(output), state, None, proposed, accepted,
                        rejected, rounds, target_calls, 0, correction, bonus,
                        tuple(rejected_offsets), True, first_proposed,
                        first_accepted, second_proposed, second_accepted,
                        second_verified)
            else:
                rejected += 1
                correction += 1
                round_offsets.append(index + 1)
                rejected_offsets.append(index + 1)
                emitted.append(target_token)
                state = runner.advance(state, emitted)
                target_calls += 1
                failed = True
                break
        if failed:
            output.extend(emitted)
            if commit_observer is not None:
                commit_observer(round=rounds, committed=tuple(emitted),
                                state=state, shallow_state=None, failed=True,
                                rejected_offsets=tuple(round_offsets))
            if eos is not None and emitted[-1] == eos:
                eos_committed = True
                break
            continue
        state = verified
        if (eos is None or (emitted and emitted[-1] != eos)) \
                and len(output) + len(emitted) < max_new_tokens:
            token = greedy_token(state.next_logits)
            bonus += 1
            emitted.append(token)
            state = runner.advance(state, [token])
            target_calls += 1
        output.extend(emitted)
        if commit_observer is not None:
            commit_observer(round=rounds, committed=tuple(emitted), state=state,
                            shallow_state=None, failed=False,
                            rejected_offsets=tuple(round_offsets))
        if eos is not None and emitted and emitted[-1] == eos:
            eos_committed = True
            break
    return DecodeResult(tuple(output), state, None, proposed, accepted, rejected,
                        rounds, target_calls, 0, correction, bonus,
                        tuple(rejected_offsets), eos_committed, first_proposed,
                        first_accepted, second_proposed, second_accepted,
                        second_verified)


def decode_d2_joint(runner: DeviceRunner, prompt, max_new_tokens, *, eos=None,
                    forced_drafts=None, prefix=None, commit_observer=None):
    """Joint R2 D2: one prelude/first pass, distinct Q1/Q2 caches, transactional."""
    if not prompt or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid prompt/budget")
    state = prefix if prefix is not None else runner.advance(None, list(prompt))
    target_calls = 0 if prefix is not None else 1
    shallow_calls = 0
    output = []
    proposed = accepted = rejected = rounds = correction = bonus = 0
    first_proposed = first_accepted = second_proposed = second_accepted = 0
    second_verified = 0
    rejected_offsets = []
    forced_round = 0
    eos_committed = False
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
        if count >= 1:
            first_proposed += 1
        if count == 2:
            second_proposed += 1
        verified = runner.advance(state, drafts)
        target_calls += 1
        emitted = []
        failed = False
        round_offsets = []
        for index, draft in enumerate(drafts):
            if index == 1:
                second_verified += 1
            target_logits = state.next_logits if index == 0 else verified.logits[index - 1]
            target_token = greedy_token(target_logits)
            if draft == target_token:
                accepted += 1
                if index == 0:
                    first_accepted += 1
                else:
                    second_accepted += 1
                emitted.append(draft)
                if eos is not None and draft == eos:
                    state = runner.advance(state, emitted)
                    target_calls += 1
                    output.extend(emitted)
                    eos_committed = True
                    if commit_observer is not None:
                        commit_observer(round=rounds, committed=tuple(emitted),
                                        state=state, shallow_state=None,
                                        failed=False, rejected_offsets=())
                    return DecodeResult(tuple(output), state, None, proposed,
                                        accepted, rejected, rounds, target_calls,
                                        shallow_calls, correction, bonus,
                                        tuple(rejected_offsets), True,
                                        first_proposed, first_accepted,
                                        second_proposed, second_accepted,
                                        second_verified)
            else:
                rejected += 1
                correction += 1
                round_offsets.append(index + 1)
                rejected_offsets.append(index + 1)
                emitted.append(target_token)
                state = runner.advance(state, emitted)
                target_calls += 1
                failed = True
                break
        if failed:
            output.extend(emitted)
            if commit_observer is not None:
                commit_observer(round=rounds, committed=tuple(emitted), state=state,
                                shallow_state=None, failed=True,
                                rejected_offsets=tuple(round_offsets))
            if eos is not None and emitted[-1] == eos:
                eos_committed = True
                break
            continue
        state = verified
        if (eos is None or (emitted and emitted[-1] != eos)) \
                and len(output) + len(emitted) < max_new_tokens:
            token = greedy_token(state.next_logits)
            bonus += 1
            emitted.append(token)
            state = runner.advance(state, [token])
            target_calls += 1
        output.extend(emitted)
        if commit_observer is not None:
            commit_observer(round=rounds, committed=tuple(emitted), state=state,
                            shallow_state=None, failed=False,
                            rejected_offsets=tuple(round_offsets))
        if eos is not None and emitted and emitted[-1] == eos:
            eos_committed = True
            break
    return DecodeResult(tuple(output), state, None, proposed, accepted, rejected,
                        rounds, target_calls, shallow_calls, correction, bonus,
                        tuple(rejected_offsets), eos_committed, first_proposed,
                        first_accepted, second_proposed, second_accepted,
                        second_verified)


def _greedy_drafts_separate(shallow, count, forced, eos):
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
                     prefix_target=None, prefix_shallow=None,
                     commit_observer=None):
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
    rejected_offsets = []
    forced_round = 0
    eos_committed = False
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
        round_offsets = []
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
                    eos_committed = True
                    if commit_observer is not None:
                        commit_observer(round=rounds, committed=tuple(emitted),
                                        state=t, shallow_state=s, failed=False,
                                        rejected_offsets=())
                    return DecodeResult(tuple(output), t, s, proposed, accepted,
                                        rejected, rounds, target_calls,
                                        shallow_calls, correction, bonus,
                                        tuple(rejected_offsets), True)
            else:
                rejected += 1
                correction += 1
                round_offsets.append(index + 1)
                rejected_offsets.append(index + 1)
                emitted.append(target_token)
                t = target.advance(t, emitted)
                s = shallow.advance(s, emitted)
                target_calls += 1
                shallow_calls += 1
                failed = True
                break
        if failed:
            output.extend(emitted)
            if commit_observer is not None:
                commit_observer(round=rounds, committed=tuple(emitted), state=t,
                                shallow_state=s, failed=True,
                                rejected_offsets=tuple(round_offsets))
            if eos is not None and emitted[-1] == eos:
                eos_committed = True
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
        if commit_observer is not None:
            commit_observer(round=rounds, committed=tuple(emitted), state=t,
                            shallow_state=s, failed=False,
                            rejected_offsets=tuple(round_offsets))
        if eos is not None and emitted and emitted[-1] == eos:
            eos_committed = True
            break
    return DecodeResult(tuple(output), t, s, proposed, accepted, rejected,
                        rounds, target_calls, shallow_calls, correction, bonus,
                        tuple(rejected_offsets), eos_committed)
