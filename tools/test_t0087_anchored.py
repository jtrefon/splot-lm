"""T0087/004 CPU exactness tests for full-depth anchored greedy D2."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.dense import DenseConfig
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_anchored,
                               decode_d2_joint, greedy_token,
                               require_anchored_runner)
from splot.hybrid import HybridLM
from splot.recurrent import RecurrentConfig
from splot.speculative import ModelRunner
from speculation_trace import run_d0


def tiny_model(seed=11):
    torch.manual_seed(seed)
    dense = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                        kv_heads=1, head_dim=4, intermediate=32, eps=1e-5,
                        init_std=.02, rope_theta=10000)
    config = RecurrentConfig(dense=dense, prelude=2, core=4, coda=2,
                             max_loops=4, default_loops=2,
                             gdn_algorithm="scan")
    model = HybridLM(config)
    model.eval()
    return model


def clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, (tuple, list)):
        return tuple(clone_tree(item) for item in value)
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    return value


def tree_close(left, right, atol=1e-5, rtol=1e-5):
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor)
                and left.shape == right.shape
                and torch.allclose(left, right, atol=atol, rtol=rtol))
    if isinstance(left, (tuple, list)):
        return (isinstance(right, (tuple, list)) and len(left) == len(right)
                and all(tree_close(a, b, atol, rtol)
                        for a, b in zip(left, right)))
    if isinstance(left, dict):
        return (isinstance(right, dict) and set(left) == set(right)
                and all(tree_close(left[key], right[key], atol, rtol)
                        for key in left))
    if left is None or right is None:
        return left is right
    return left == right


class AnchoredD2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        cls.prompt = [1, 5, 9, 11, 13, 17, 19, 23]
        cls.target = DeviceRunner(cls.model, loops=2, readouts=(2,))
        cls.anchored = DeviceRunner(cls.model, loops=2, readouts=(2,),
                                    offset2_depths=(2,))
        cls.joint = DeviceRunner(cls.model, loops=2, readouts=(1, 2),
                                 offset2_depths=(1,))
        cls.reference = ModelRunner(cls.model, 2)

    def test_exact_greedy_budgets_and_cache(self):
        for budget in (0, 1, 2, 3, 4, 8):
            anchored = decode_d2_anchored(self.anchored, self.prompt, budget)
            d0 = decode_d0(self.target, self.prompt, budget)
            reference = run_d0(self.reference, self.prompt, budget,
                               greedy=True)
            self.assertEqual(anchored.tokens, d0.tokens)
            self.assertEqual(anchored.tokens, reference.tokens)
            self.assertTrue(tree_close(
                anchored.prefix.next_logits.detach().cpu().double(),
                reference.target.next_logits))
            self.assertTrue(tree_close(
                anchored.prefix.cache.states,
                reference.target.cache.states))
            self.assertEqual(anchored.shallow_calls, 0)
            self.assertEqual(anchored.first_proposed,
                             anchored.first_accepted)
            self.assertGreaterEqual(anchored.second_accepted, 0)
            self.assertLessEqual(anchored.second_accepted,
                                 anchored.second_proposed)

    def test_forced_first_and_second_rejection(self):
        d0 = decode_d0(self.target, self.prompt, 3)
        state = self.anchored.advance(None, self.prompt)
        q1 = greedy_token(state.next_logits)
        q2 = greedy_token(state.next_offset2)
        wrong1 = (q1 + 1) % 64
        first = decode_d2_anchored(
            self.anchored, self.prompt, 2,
            forced_drafts=[[wrong1, q2]])
        self.assertEqual(first.tokens, d0.tokens[:2])
        self.assertEqual(first.correction, 1)
        self.assertEqual(first.rejected_offsets, (1,))
        wrong2 = (q2 + 1) % 64
        second = decode_d2_anchored(
            self.anchored, self.prompt, 2,
            forced_drafts=[[q1, wrong2]])
        self.assertEqual(second.tokens, d0.tokens[:2])
        self.assertEqual(second.correction, 1)
        self.assertEqual(second.rejected_offsets, (2,))

    def test_eos_all_positions(self):
        first = decode_d0(self.target, self.prompt, 5)
        for stop in (first.tokens[0], first.tokens[1], first.tokens[2]):
            d0 = decode_d0(self.target, self.prompt, 6, eos=stop)
            anchored = decode_d2_anchored(
                self.anchored, self.prompt, 6, eos=stop)
            self.assertEqual(anchored.tokens, d0.tokens)
            self.assertEqual(anchored.tokens[-1], stop)
            self.assertTrue(anchored.eos_committed)

    def test_continuation_and_no_mutation(self):
        full = decode_d2_anchored(self.anchored, self.prompt, 6)
        first = decode_d2_anchored(self.anchored, self.prompt, 3)
        rest = decode_d2_anchored(
            self.anchored, self.prompt, 3,
            prefix=first.prefix)
        self.assertEqual(first.tokens + rest.tokens, full.tokens)
        self.assertTrue(tree_close(rest.prefix.cache.states,
                                   full.prefix.cache.states))
        fresh = self.anchored.advance(
            None, self.prompt + list(first.tokens))
        self.assertTrue(tree_close(first.prefix.cache.states, fresh.cache.states))
        before = self.anchored.advance(None, self.prompt)
        saved = clone_tree(before.cache.states)
        decode_d2_anchored(self.anchored, self.prompt, 3)
        self.assertTrue(tree_close(before.cache.states, saved))

    def test_future_perturbation_does_not_change_prefix(self):
        prefix = self.anchored.advance(None, self.prompt)
        logits = prefix.next_logits.detach().clone()
        offset = prefix.next_offset2.detach().clone()
        decode_d2_anchored(self.anchored, self.prompt + [2, 4, 6], 2)
        self.assertTrue(torch.equal(prefix.next_logits, logits))
        self.assertTrue(torch.equal(prefix.next_offset2, offset))

    def test_document_reset_is_fresh(self):
        first = decode_d2_anchored(self.anchored, self.prompt, 4)
        self.anchored.advance(None, [3, 7, 21])
        second = decode_d2_anchored(self.anchored, self.prompt, 4)
        self.assertEqual(first.tokens, second.tokens)

    def test_prefix_and_cache_identity_fail_closed(self):
        anchored_prefix = self.anchored.advance(None, self.prompt)
        joint_prefix = self.joint.advance(None, self.prompt)
        target_prefix = self.target.advance(None, self.prompt)
        self.assertEqual(anchored_prefix.readouts, (2,))
        self.assertEqual(anchored_prefix.offset2_depth, 2)
        with self.assertRaises(ValueError):
            self.anchored.advance(joint_prefix, [1])
        with self.assertRaises(ValueError):
            self.anchored.advance(target_prefix, [1])
        with self.assertRaises(ValueError):
            self.joint.advance(anchored_prefix, [1])
        keys = {key for key, _ in anchored_prefix.cache.states}
        self.assertIn(("C", 1, 0), keys)
        self.assertIn(("C", 2, 0), keys)
        self.assertIn(("Q", 2, 0), keys)
        self.assertNotIn(("Q", 1, 0), keys)
        self.assertEqual(anchored_prefix.cache.readouts, (2,))

    def test_runner_contract(self):
        require_anchored_runner(self.anchored)
        for runner in (self.target, self.joint):
            with self.assertRaises(ValueError):
                require_anchored_runner(runner)
        with self.assertRaises(ValueError):
            DeviceRunner(self.model, loops=2, readouts=(2,),
                         offset2_depths=(1, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
