"""CPU tiny-oracle tests for T0068 device greedy and joint R2 decode."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.dense import DenseConfig
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_device,
                               decode_d2_joint, greedy_token)
from splot.hybrid import HybridLM
from splot.recurrent import RecurrentConfig
from splot.speculative import ModelRunner, generate
from speculation_trace import run_d0


def tiny_model():
    torch.manual_seed(7)
    dense = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                        kv_heads=1, head_dim=4, intermediate=32, eps=1e-5,
                        init_std=.02, rope_theta=10000)
    config = RecurrentConfig(dense=dense, prelude=2, core=4, coda=2,
                             max_loops=4, default_loops=2,
                             gdn_algorithm="scan")
    model = HybridLM(config)
    model.eval()
    return model


def clone_tree(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, (tuple, list)):
        return tuple(clone_tree(v) for v in x)
    if isinstance(x, dict):
        return {k: clone_tree(v) for k, v in x.items()}
    return x


def tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for v in x for t in tensors(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in tensors(v)]
    return []


def tree_close(a, b, atol=1e-5, rtol=1e-5):
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.shape == b.shape
                and torch.allclose(a, b, atol=atol, rtol=rtol))
    if isinstance(a, (tuple, list)):
        return (isinstance(b, (tuple, list)) and len(a) == len(b)
                and all(tree_close(x, y, atol, rtol) for x, y in zip(a, b)))
    if isinstance(a, dict):
        return (isinstance(b, dict) and set(a) == set(b)
                and all(tree_close(a[k], b[k], atol, rtol) for k in a))
    if a is None or b is None:
        return a is b
    return a == b


class FastDecodeTests(unittest.TestCase):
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

    def test_d0_device_matches_reference(self):
        device = decode_d0(self.target, self.prompt, 8)
        reference = run_d0(self.ref_target, self.prompt, 8, greedy=True)
        self.assertEqual(device.tokens, reference.tokens)
        self.assertTrue(tree_close(
            device.prefix.next_logits.detach().cpu().double(),
            reference.target.next_logits))
        self.assertTrue(tree_close(device.prefix.cache.states,
                                   reference.target.cache.states))

    def test_d2_joint_and_separate_match_reference(self):
        reference = generate(self.ref_target, self.ref_shallow, self.prompt, 8,
                             strategy="D2", draft_length=2, greedy=True,
                             rng=torch.Generator().manual_seed(42))
        joint = decode_d2_joint(self.joint, self.prompt, 8)
        separate = decode_d2_device(self.target, self.shallow, self.prompt, 8)
        self.assertEqual(joint.tokens, reference.tokens)
        self.assertEqual(separate.tokens, reference.tokens)
        self.assertTrue(tree_close(
            joint.prefix.next_logits.detach().cpu().double(),
            reference.target.next_logits))

    def test_forced_first_and_second_rejection(self):
        d0 = decode_d0(self.target, self.prompt, 2)
        state = self.joint.advance(None, self.prompt)
        q1 = greedy_token(state.next_logits1)
        q2 = greedy_token(state.next_offset2)
        wrong1 = (q1 + 1) % 64
        first = decode_d2_joint(self.joint, self.prompt, 2,
                                forced_drafts=[[wrong1, q2]])
        self.assertEqual(first.tokens, d0.tokens)
        self.assertEqual(first.correction, 1)
        wrong2 = (q2 + 1) % 64
        second = decode_d2_joint(self.joint, self.prompt, 2,
                                 forced_drafts=[[q1, wrong2]])
        self.assertEqual(second.tokens, d0.tokens)
        self.assertEqual(second.correction, 1)

    def test_budget_and_eos(self):
        for budget in (1, 2, 3):
            d0 = decode_d0(self.target, self.prompt, budget)
            joint = decode_d2_joint(self.joint, self.prompt, budget)
            self.assertEqual(len(d0.tokens), budget)
            self.assertEqual(len(joint.tokens), budget)
            self.assertEqual(d0.tokens, joint.tokens)
        first = decode_d0(self.target, self.prompt, 5).tokens[0]
        d0_eos = decode_d0(self.target, self.prompt, 5, eos=first)
        joint_eos = decode_d2_joint(self.joint, self.prompt, 5, eos=first)
        self.assertEqual(d0_eos.tokens, (first,))
        self.assertEqual(joint_eos.tokens, (first,))

    def test_ties_and_nonfinite(self):
        self.assertEqual(greedy_token(torch.tensor([1., 1., 0.])), 0)
        self.assertEqual(greedy_token(torch.tensor([0., 2., 2.])), 1)
        with self.assertRaises(ValueError):
            greedy_token(torch.tensor([1., float("nan")]))
        with self.assertRaises(ValueError):
            greedy_token(torch.tensor([1., float("inf")]))
        with self.assertRaises(ValueError):
            greedy_token(torch.tensor([]))

    def test_q1_q2_states_distinct_and_no_alias(self):
        result = decode_d2_joint(self.joint, self.prompt, 4)
        cache = result.prefix.cache
        q1 = [v for k, v in cache.states if k[0] == "Q" and k[1] == 1]
        q2 = [v for k, v in cache.states if k[0] == "Q" and k[1] == 2]
        c1 = [v for k, v in cache.states if k[0] == "C" and k[1] == 1]
        c2 = [v for k, v in cache.states if k[0] == "C" and k[1] == 2]
        self.assertEqual(len(q1), len(q2))
        self.assertEqual(len(c1), len(c2))
        for a, b in zip(q1, q2):
            ta, tb = tensors(a), tensors(b)
            self.assertEqual(len(ta), len(tb))
            for x, y in zip(ta, tb):
                self.assertNotEqual(x.data_ptr(), y.data_ptr())
        for a, b in zip(c1, c2):
            ta, tb = tensors(a), tensors(b)
            self.assertEqual(len(ta), len(tb))
            for x, y in zip(ta, tb):
                self.assertNotEqual(x.data_ptr(), y.data_ptr())

    def test_wrong_cache_signature_rejected(self):
        joint = decode_d2_joint(self.joint, self.prompt, 2)
        target = decode_d0(self.target, self.prompt, 2)
        with self.assertRaises(ValueError):
            self.target.advance(joint.prefix, [1])
        with self.assertRaises(ValueError):
            self.joint.advance(target.prefix, [1])

    def test_no_hidden_extra_forward(self):
        d0 = decode_d0(self.target, self.prompt, 3)
        self.assertEqual(d0.target_calls, 4)
        joint = decode_d2_joint(self.joint, self.prompt, 3)
        self.assertEqual(joint.shallow_calls, 0)
        self.assertEqual(joint.target_calls,
                         1 + joint.rounds + joint.correction + joint.bonus)
        separate = decode_d2_device(self.target, self.shallow, self.prompt, 3)
        self.assertGreaterEqual(separate.target_calls, 1)
        self.assertGreaterEqual(separate.shallow_calls, 1)

    def test_cache_not_mutated(self):
        before = self.joint.advance(None, self.prompt)
        saved = clone_tree(before.cache.states)
        decode_d2_joint(self.joint, self.prompt, 3)
        self.assertTrue(tree_close(before.cache.states, saved))


if __name__ == "__main__":
    unittest.main(verbosity=2)
