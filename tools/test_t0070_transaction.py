"""T0070 transactional CPU oracle: EOS, prefix identity, matched partitions."""
from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.fast_decode import (DeviceRunner, DevicePrefix, decode_d0,
                               decode_d2_device, decode_d2_joint, greedy_token)
from splot.recurrent import RecurrentCache
from splot.speculative import ModelRunner, generate
from speculation_trace import run_d0
from test_t0068_fast_decode import tiny_model, tree_close


def compare(a, b, atol=1e-4, rtol=1e-5):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape:
            return False, None
        return bool(torch.allclose(a, b, atol=atol, rtol=rtol)), float((a - b).abs().max())
    if isinstance(a, (tuple, list)):
        if not isinstance(b, (tuple, list)) or len(a) != len(b):
            return False, None
        values = [compare(x, y, atol, rtol) for x, y in zip(a, b)]
        return all(v[0] for v in values), max((v[1] for v in values if v[1] is not None), default=0.0)
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return False, None
        values = [compare(a[k], b[k], atol, rtol) for k in a]
        return all(v[0] for v in values), max((v[1] for v in values if v[1] is not None), default=0.0)
    if a is None or b is None:
        return a is b, 0.0
    return a == b, 0.0


def target_prefix_from_joint(joint: DevicePrefix) -> DevicePrefix:
    cache = joint.cache
    states = tuple((k, v) for k, v in cache.states
                   if k[0] in ("P", "C") or (k[0] == "Q" and k[1] == 2))
    target_cache = RecurrentCache(cache.owner, cache.rows, 2, (2,), states,
                                  cache.algorithm)
    return DevicePrefix(joint.length, target_cache, joint.next_logits,
                        joint.logits, readouts=(2,), offset2_depth=None)


class Oracle:
    def __init__(self, model, prompt, *, separate=False):
        self.joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                                  offset2_depths=(1,))
        self.target = DeviceRunner(model, loops=2, readouts=(2,))
        self.shallow = DeviceRunner(model, loops=1, readouts=(1,),
                                    offset2_depths=(1,))
        self.separate = separate
        self.joint_state = self.joint.advance(None, list(prompt))
        self.target_state = self.target.advance(None, list(prompt))
        self.shallow_state = self.shallow.advance(None, list(prompt))
        self.max_cache = 0.0
        self.max_logits = 0.0
        self.rounds = 0

    def __call__(self, *, round, committed, state, shallow_state=None,
                 failed=False, rejected_offsets=()):
        self.rounds += 1
        self.joint_state = self.joint.advance(self.joint_state, committed)
        self.target_state = self.target.advance(self.target_state, committed)
        self.shallow_state = self.shallow.advance(self.shallow_state, committed)
        if self.separate:
            ok, value = compare(state.cache.states,
                                   self.target_state.cache.states)
            assert ok, f"round {round} target cache mismatch"
            self.max_cache = max(self.max_cache, value or 0.0)
            ok, value = compare(shallow_state.cache.states,
                                   self.shallow_state.cache.states)
            assert ok, f"round {round} shallow cache mismatch"
            self.max_cache = max(self.max_cache, value or 0.0)
            ok, value = compare(state.next_logits,
                                   self.target_state.next_logits)
            assert ok, f"round {round} target logits mismatch"
            self.max_logits = max(self.max_logits, value or 0.0)
        else:
            ok, value = compare(state.cache.states,
                                   self.joint_state.cache.states)
            assert ok, f"round {round} joint cache mismatch"
            self.max_cache = max(self.max_cache, value or 0.0)
            ok, value = compare(state.next_logits,
                                   self.joint_state.next_logits)
            assert ok, f"round {round} joint target logits mismatch"
            self.max_logits = max(self.max_logits, value or 0.0)
            ok, value = compare(state.next_logits1,
                                   self.joint_state.next_logits1)
            assert ok, f"round {round} joint R1 logits mismatch"
            self.max_logits = max(self.max_logits, value or 0.0)
            ok, value = compare(state.next_offset2,
                                   self.joint_state.next_offset2)
            assert ok, f"round {round} joint offset2 logits mismatch"
            self.max_logits = max(self.max_logits, value or 0.0)


class ScriptedRunner:
    def __init__(self, script):
        self.script = script
        self.calls = 0

    def _logits(self, argmax):
        value = torch.full((64,), -1e4)
        value[argmax] = 0.0
        return value

    def advance(self, prefix, tokens):
        entry = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        length = (prefix.length if prefix is not None else 0) + len(tokens)
        target = self._logits(entry["next"])
        rows = entry.get("logits", [entry["next"]] * len(tokens))
        logits = torch.stack([self._logits(value) for value in rows])
        return DevicePrefix(length, None, target, logits,
                            self._logits(entry.get("r1", entry["next"])),
                            logits,
                            self._logits(entry.get("off2", entry["next"])),
                            logits, readouts=(1, 2), offset2_depth=1)


class TransactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        cls.prompt = [1, 5, 9, 11, 13, 17, 19, 23]
        cls.target = DeviceRunner(cls.model, loops=2, readouts=(2,))
        cls.joint = DeviceRunner(cls.model, loops=2, readouts=(1, 2),
                                 offset2_depths=(1,))
        cls.shallow = DeviceRunner(cls.model, loops=1, readouts=(1,),
                                   offset2_depths=(1,))
        cls.ref_target = ModelRunner(cls.model, 2)
        cls.ref_shallow = ModelRunner(cls.model, 1, offset2=True)

    def test_d0_eos_commits_cache_like_reference(self):
        first = decode_d0(self.target, self.prompt, 5).tokens[0]
        device = decode_d0(self.target, self.prompt, 5, eos=first)
        reference = run_d0(self.ref_target, self.prompt, 5, eos=first, greedy=True)
        self.assertEqual(device.tokens, reference.tokens)
        self.assertEqual(device.prefix.length, reference.target.length)
        self.assertTrue(tree_close(device.prefix.cache.states,
                                   reference.target.cache.states))

    def test_joint_draft_correction_bonus_eos(self):
        d0 = decode_d0(self.target, self.prompt, 4)
        # Draft EOS accepted.
        draft = decode_d2_joint(self.joint, self.prompt, 4, eos=d0.tokens[0])
        self.assertEqual(draft.tokens, (d0.tokens[0],))
        self.assertTrue(draft.eos_committed)
        self.assertEqual(draft.prefix.length, len(self.prompt) + 1)
        # Correction EOS: first draft wrong, correction is target token.
        wrong = (d0.tokens[0] + 1) % 64
        correction = decode_d2_joint(self.joint, self.prompt, 4, eos=d0.tokens[0],
                                     forced_drafts=[[wrong, d0.tokens[1]]])
        self.assertEqual(correction.tokens, (d0.tokens[0],))
        self.assertEqual(correction.rejected_offsets, (1,))

    def test_forced_rejection_offsets(self):
        d0 = decode_d0(self.target, self.prompt, 2)
        state = self.joint.advance(None, self.prompt)
        wrong1 = (d0.tokens[0] + 1) % 64
        first = decode_d2_joint(self.joint, self.prompt, 2,
                                forced_drafts=[[wrong1, d0.tokens[1]]])
        self.assertEqual(first.rejected_offsets, (1,))
        self.assertEqual(first.tokens, d0.tokens)
        wrong2 = (d0.tokens[1] + 1) % 64
        second = decode_d2_joint(self.joint, self.prompt, 2,
                                 forced_drafts=[[d0.tokens[0], wrong2]])
        self.assertEqual(second.rejected_offsets, (2,))
        self.assertEqual(second.tokens, d0.tokens)

    def test_budgets_zero_to_three(self):
        for budget in (0, 1, 2, 3):
            d0 = decode_d0(self.target, self.prompt, budget)
            joint = decode_d2_joint(self.joint, self.prompt, budget)
            separate = decode_d2_device(self.target, self.shallow,
                                        self.prompt, budget)
            self.assertEqual(len(d0.tokens), budget)
            self.assertEqual(d0.tokens, joint.tokens)
            self.assertEqual(d0.tokens, separate.tokens)

    def test_scripted_eos_on_draft_correction_bonus(self):
        # Draft EOS accepted.
        draft = decode_d2_joint(
            ScriptedRunner([{"next": 3, "r1": 3, "off2": 2,
                             "logits": [3]}]), self.prompt, 4, eos=3)
        self.assertEqual(draft.tokens, (3,))
        self.assertTrue(draft.eos_committed)
        # Correction EOS: proposal 1, target argmax 3.
        correction = decode_d2_joint(
            ScriptedRunner([{"next": 3, "r1": 1, "off2": 2,
                             "logits": [3]}]), self.prompt, 4, eos=3)
        self.assertEqual(correction.tokens, (3,))
        self.assertEqual(correction.rejected_offsets, (1,))
        # Bonus EOS: proposals 1,2 accepted; bonus target argmax 3.
        bonus = decode_d2_joint(
            ScriptedRunner([{"next": 1, "r1": 1, "off2": 2, "logits": [2]},
                            {"next": 3, "r1": 1, "off2": 2, "logits": [2, 3]}]),
            self.prompt, 4, eos=3)
        self.assertEqual(bonus.tokens, (1, 2, 3))
        self.assertTrue(bonus.eos_committed)

    def test_prefix_errors(self):
        joint = decode_d2_joint(self.joint, self.prompt, 2)
        target = decode_d0(self.target, self.prompt, 2)
        with self.assertRaises(ValueError):
            self.target.advance(joint.prefix, [1])
        with self.assertRaises(ValueError):
            self.joint.advance(target.prefix, [1])
        bad_length = dataclasses.replace(joint.prefix,
                                         length=joint.prefix.length + 1)
        with self.assertRaises(ValueError):
            self.joint.advance(bad_length, [1])
        other = tiny_model()
        other_joint = DeviceRunner(other, loops=2, readouts=(1, 2),
                                   offset2_depths=(1,))
        other_prefix = other_joint.advance(None, self.prompt)
        with self.assertRaises(ValueError):
            self.joint.advance(other_prefix, [1])

    def test_inf_support(self):
        self.assertEqual(greedy_token(torch.tensor([1., float('-inf'), 0.])), 0)
        for values in ([float('-inf')] * 3,
                       [1., float('nan')],
                       [1., float('inf')]):
            with self.assertRaises(ValueError):
                greedy_token(torch.tensor(values))

    def test_matched_partition_oracle_joint_and_separate(self):
        oracle = Oracle(self.model, self.prompt)
        joint = decode_d2_joint(self.joint, self.prompt, 8,
                                commit_observer=oracle)
        self.assertEqual(oracle.rounds, joint.rounds)
        self.assertLess(oracle.max_cache, 1e-4)
        self.assertLess(oracle.max_logits, 1e-4)
        oracle2 = Oracle(self.model, self.prompt, separate=True)
        separate = decode_d2_device(self.target, self.shallow, self.prompt, 8,
                                    commit_observer=oracle2)
        self.assertEqual(oracle2.rounds, separate.rounds)
        self.assertLess(oracle2.max_cache, 1e-4)
        self.assertLess(oracle2.max_logits, 1e-4)
        self.assertIsNotNone(separate.shallow_prefix)

    def test_continued_generation_from_joint_prefix(self):
        joint = decode_d2_joint(self.joint, self.prompt, 8)
        prefix = target_prefix_from_joint(joint.prefix)
        continued = decode_d0(self.target, self.prompt, 8, prefix=prefix)
        baseline = decode_d0(self.target, self.prompt, 16)
        self.assertEqual(continued.tokens, baseline.tokens[8:])
        fresh = self.target.advance(None, self.prompt + list(joint.tokens) +
                                   list(continued.tokens))
        ok, _ = compare(continued.prefix.cache.states, fresh.cache.states)
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
