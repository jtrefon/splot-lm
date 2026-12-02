"""CPU FP64 GQA oracle and T0078 opt-in attachment checks."""
from __future__ import annotations

import math
import sys
import unittest

import torch

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from splot.dense import DenseConfig, DenseLM, GQA, _accum, rope, segments
from splot.attention_backend import (ExactAttentionError,
                                     attach_attention_backend,
                                     detach_attention_backend)


def manual_gqa(module, x, positions, plans, previous):
    c = module.c
    out = torch.zeros_like(x)
    rows = []
    for b, runs in enumerate(plans):
        final = previous[b]
        for indices, continuing in runs:
            ix = torch.tensor(indices)
            u = x[b, ix]
            n = len(indices)
            q = rope(module.q(u).view(n, c.q_heads, c.head_dim).transpose(0, 1),
                     positions[b, ix], c.rope_theta)
            k = rope(module.k(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1),
                     positions[b, ix], c.rope_theta)
            v = module.v(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1)
            if continuing:
                k = torch.cat((final[0], k), dim=1)
                v = torch.cat((final[1], v), dim=1)
            past = k.shape[1] - n
            q = q.reshape(c.kv_heads, c.q_heads // c.kv_heads, n, c.head_dim)
            score = torch.einsum("hgtd,hsd->hgts", q, k) / math.sqrt(c.head_dim)
            allowed = (torch.arange(k.shape[1])[None, :]
                       <= past + torch.arange(n)[:, None])
            prob = score.masked_fill(~allowed, float("-inf")).softmax(-1)
            y = torch.einsum("hgts,hsd->hgtd", prob, v)
            y = y.reshape(c.q_heads, n, c.head_dim).transpose(0, 1).reshape(n, -1)
            if module.output_gate is not None:
                y = y * module.output_gate(u).sigmoid()
            out[b, ix] = module.o(y)
            final = (k, v)
        rows.append(final)
    return out, tuple(rows)


class OracleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.c = DenseConfig(vocab_size=64, width=16, layers=2, q_heads=4,
                            kv_heads=2, head_dim=4, intermediate=32,
                            eps=1e-5, init_std=.02, rope_theta=10000.)

    def run_case(self, gated):
        torch.manual_seed(11)
        module = GQA(self.c, gated=gated).double()
        x = torch.randn(2, 6, self.c.width, dtype=torch.float64)
        docs = torch.tensor([[0, 0, 0, 1, 1, 1], [2, 2, 2, 2, 3, 3]])
        pos = torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 0, 1]])
        valid = torch.ones_like(docs, dtype=torch.bool)
        plans, rows = segments(docs, pos, valid, (None, None))
        got, state = module(x, pos, plans, (None, None))
        want, want_state = manual_gqa(module, x, pos, plans, (None, None))
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
        for a, b in zip(state, want_state):
            for x1, x2 in zip(a or [], b or []):
                torch.testing.assert_close(x1, x2, atol=1e-12, rtol=1e-12)
        # Cached lower-right append, including a multi-document batch.
        cache = (state[0], state[1])
        x2 = torch.randn(2, 2, self.c.width, dtype=torch.float64)
        docs2 = torch.tensor([[1, 1], [3, 3]])
        pos2 = torch.tensor([[3, 4], [2, 3]])
        plans2, rows2 = segments(docs2, pos2, torch.ones_like(docs2, dtype=torch.bool), rows)
        got2, state2 = module(x2, pos2, plans2, cache)
        want2, want2_state = manual_gqa(module, x2, pos2, plans2, want_state)
        torch.testing.assert_close(got2, want2, atol=1e-12, rtol=1e-12)
        return module, x, docs, pos

    def test_gated_oracle(self):
        self.run_case(True)

    def test_ungated_oracle(self):
        self.run_case(False)

    def test_invalid_padding_and_multidoc(self):
        torch.manual_seed(17)
        module = GQA(self.c).double()
        x = torch.randn(2, 6, self.c.width, dtype=torch.float64)
        docs = torch.tensor([[0, 0, -1, 1, 1, 1], [2, 2, 2, -1, -1, -1]])
        pos = torch.tensor([[0, 1, 0, 0, 1, 2], [0, 1, 2, 0, 0, 0]])
        valid = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]],
                             dtype=torch.bool)
        plans, _ = segments(docs, pos, valid, (None, None))
        got, _ = module(x, pos, plans, (None, None))
        want, _ = manual_gqa(module, x, pos, plans, (None, None))
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)

    def test_attachment_preserves_state_dict_and_fails_closed_on_cpu(self):
        model = DenseLM(self.c).eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        attach_attention_backend(model, backend="tiled")
        after = model.state_dict()
        self.assertEqual(set(before), set(after))
        self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))
        x = torch.randn(1, 3, self.c.width)
        docs = torch.zeros(1, 3, dtype=torch.long)
        pos = torch.arange(3)[None, :]
        plans, _ = segments(docs, pos, torch.ones_like(docs, dtype=torch.bool), (None,))
        with self.assertRaises(ExactAttentionError):
            model.blocks[0].attn(x, pos, plans, (None,))
        self.assertTrue(all(torch.equal(before[k], model.state_dict()[k])
                            for k in before))
        detach_attention_backend(model)
        self.assertTrue(all(torch.equal(before[k], model.state_dict()[k])
                            for k in before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
