"""T0090 causal address oracle parity and cache-history semantics."""
from __future__ import annotations

import unittest

import torch

from splot.conditional_memory import (CausalMemoryAddresser, MemoryConfig,
                                      MemoryRowState)
from t0074_ngram import NgramAddresser, NgramConfig


def config(**kw):
    values = dict(d=16, orders=(2, 3), heads=2, rows=32, row_dim=8,
                  vocab_size=64, special_ids=(0, 1, 2, 3, 4, 5, 6, 7),
                  seed=7, strict_handles=True)
    values.update(kw)
    return MemoryConfig(**values)


def oracle_config(cfg):
    return NgramConfig(
        tokenizer_sha256="a" * 64, orders=cfg.orders, heads=cfg.heads,
        rows_per_head=cfg.rows, row_dim=cfg.row_dim, seed=cfg.seed,
        vocab_size=cfg.vocab_size, special_ids=cfg.special_ids,
        bos_id=cfg.bos_id, eos_id=cfg.eos_id,
        allow_bos_sentinel=cfg.allow_bos_sentinel)


def compare_chunk(test, tokens, docs, positions, valid, cfg):
    rows, mask, states, stats = CausalMemoryAddresser(cfg).advance(
        tokens, docs, positions, valid, previous=(None,))
    expected = NgramAddresser(oracle_config(cfg)).process_chunk(
        tokens, docs, positions, valid)
    for time, item in enumerate(expected):
        for order_index, order in enumerate(cfg.orders):
            values = item[str(order)]
            for head in range(cfg.heads):
                want = None if values is None else values[head]
                got = int(rows[0, time, order_index, head]) \
                    if bool(mask[0, time, order_index, head]) else None
                test.assertEqual(got, want, (time, order, head, got, want))
    return rows, mask, states, stats


class AddressTests(unittest.TestCase):
    def test_bos_content_eos_oracle_parity(self):
        cfg = config()
        rows, mask, states, stats = compare_chunk(
            self, [1, 10, 11, 12, 2], [0] * 5, list(range(5)),
            [True] * 5, cfg)
        self.assertTrue(bool(mask[0, 2, 0, 0]))
        self.assertEqual(bool(mask[0, 0, 0, 0]), False)
        self.assertEqual(states[0].ended, True)
        self.assertEqual(stats["lookups"], 10)

    def test_document_reset_and_eos_semantics(self):
        cfg = config()
        tokens = [1, 10, 11, 2, 1, 20, 21, 22, 2]
        docs = [0, 0, 0, 0, 1, 1, 1, 1, 1]
        positions = [0, 1, 2, 3, 0, 1, 2, 3, 4]
        valid = [True] * 9
        compare_chunk(self, tokens, docs, positions, valid, cfg)
        # Content after EOS in the same document is rejected by both paths.
        addresser = CausalMemoryAddresser(cfg)
        with self.assertRaises(ValueError):
            addresser.advance([1, 10, 2, 12], [0, 0, 0, 0],
                              [0, 1, 2, 3], [True] * 4,
                              previous=(None,))
        # A new document starts at position zero.
        rows, mask, states, _ = addresser.advance(
            [1, 20, 21, 2], [1, 1, 1, 1], [0, 1, 2, 3],
            [True] * 4, previous=(None,))
        self.assertTrue(bool(mask[0, 1, 0, 0]))
        self.assertTrue(states[0].ended)

    def test_padding_and_bos_only_at_document_start(self):
        cfg = config()
        tokens = [1, 10, 11, 0, 0]
        docs = [0, 0, 0, -1, -1]
        positions = [0, 1, 2, 0, 0]
        valid = [True, True, True, False, False]
        rows, mask, states, _ = compare_chunk(
            self, tokens, docs, positions, valid, cfg)
        self.assertFalse(bool(mask[0, 3:].any()))
        self.assertIsNone(states[0].document)
        self.assertIsNone(states[0].position)
        # BOS outside position zero breaks history rather than entering it.
        rows, mask, _, _ = compare_chunk(
            self, [1, 1, 10], [0, 0, 0], [0, 1, 2], [True] * 3, cfg)
        self.assertFalse(bool(mask[0, 2].any()))

    def test_chunk_partition_equals_full_sequence(self):
        cfg = config()
        tokens = [1, 10, 11, 12, 13, 14, 2]
        docs = [0] * len(tokens)
        positions = list(range(len(tokens)))
        valid = [True] * len(tokens)
        full = CausalMemoryAddresser(cfg).advance(
            tokens, docs, positions, valid, previous=(None,))
        first_tokens, second_tokens = tokens[:3], tokens[3:]
        head = CausalMemoryAddresser(cfg).advance(
            first_tokens, docs[:3], positions[:3], valid[:3],
            previous=(None,))
        rest = CausalMemoryAddresser(cfg).advance(
            second_tokens, docs[3:], positions[3:], valid[3:],
            previous=head[2])
        self.assertTrue(torch.equal(full[0][:, :3], head[0]))
        self.assertTrue(torch.equal(full[1][:, :3], head[1]))
        self.assertTrue(torch.equal(full[0][:, 3:], rest[0]))
        self.assertTrue(torch.equal(full[1][:, 3:], rest[1]))

    def test_future_perturbation_and_missing_vs_row_zero(self):
        cfg = config()
        tokens = [1, 10, 11, 12, 13, 14]
        docs = [0] * 6
        positions = list(range(6))
        valid = [True] * 6
        left = CausalMemoryAddresser(cfg).advance(
            tokens, docs, positions, valid, previous=(None,))
        changed = list(tokens)
        changed[-1] = 63
        right = CausalMemoryAddresser(cfg).advance(
            changed, docs, positions, valid, previous=(None,))
        self.assertTrue(torch.equal(left[0][:, :5], right[0][:, :5]))
        # The first position has no history and must be explicit missing.
        self.assertFalse(bool(left[1][0, 0].any()))
        self.assertTrue(torch.all(left[0][0, 0] == -1))
        # Row 0 is a valid table row when an address hashes there.
        found = False
        for token in range(8, 64):
            rows, mask, _, _ = CausalMemoryAddresser(cfg).advance(
                [1, token], [0, 0], [0, 1], [True, True],
                previous=(None,))
            if bool(mask[0, 1, 0, 0]) and int(rows[0, 1, 0, 0]) == 0:
                found = True
                break
        self.assertTrue(found)

    def test_invalid_state_and_batch_shape_rejected(self):
        cfg = config()
        addresser = CausalMemoryAddresser(cfg)
        with self.assertRaises(ValueError):
            addresser.advance([10], [0], [1], [True], previous=(None,))
        with self.assertRaises(ValueError):
            addresser.advance([10, 11, 12], [0, 0, 0], [0, 1, 2],
                              [True, True, True], previous=(None, None))
        with self.assertRaises(ValueError):
            addresser.advance([10], [0], [0], [True],
                              previous=(MemoryRowState(), None))
        # A failed advance does not mutate caller-owned previous state.
        state = MemoryRowState(document=0, position=1,
                               history=((1, 0), (10, 1)))
        before = state
        with self.assertRaises(ValueError):
            addresser.advance([12], [0], [3], [True], previous=(state,))
        self.assertIs(state, before)


if __name__ == "__main__":
    unittest.main()
