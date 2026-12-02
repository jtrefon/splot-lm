"""T0074 causal n-gram address tests. Synthetic only; no torch/model."""
import json
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path

from t0074_ngram import (NgramAddresser, NgramConfig, NgramError)


def cfg(**kw):
    values = dict(tokenizer_sha256="a" * 64, orders=(2, 3), heads=2,
                  rows_per_head=64, row_dim=4, seed=7, vocab_size=64,
                  special_ids=(0, 1, 2, 3, 4, 5, 6, 7), bos_id=1, eos_id=2,
                  max_chunk_tokens=64, max_tracked_keys=1000)
    values.update(kw)
    return NgramConfig(**values)


def sequence(tokens, doc=0, start=0):
    return ([doc] * len(tokens), list(range(start, start + len(tokens))),
            [True] * len(tokens))


def expected_row(order, head, tokens, rows, seed):
    h = __import__("hashlib").blake2b(digest_size=8, person=b"splotngram")
    h.update(struct.pack("<B", order)); h.update(struct.pack("<B", head))
    h.update(struct.pack("<Q", seed))
    for token in tokens:
        h.update(struct.pack("<I", token))
    return int.from_bytes(h.digest(), "little") % rows


class AddressTests(unittest.TestCase):
    def test_hand_oracle_bos_eos_and_rows(self):
        a = NgramAddresser(cfg(heads=1, rows_per_head=64))
        tokens = [1, 10, 11, 12, 2]
        docs, pos, valid = sequence(tokens)
        rows = a.process_chunk(tokens, docs, pos, valid)
        self.assertIsNone(rows[0]["2"])  # BOS itself
        self.assertIsNone(rows[0]["3"])
        self.assertIsNone(rows[1]["3"])  # insufficient trigram
        self.assertEqual(rows[1]["2"], [expected_row(2, 0, [1, 10], 64, 7)])
        self.assertEqual(rows[2]["2"], [expected_row(2, 0, [10, 11], 64, 7)])
        self.assertEqual(rows[2]["3"], [expected_row(3, 0, [1, 10, 11], 64, 7)])
        self.assertEqual(rows[3]["3"], [expected_row(3, 0, [10, 11, 12], 64, 7)])
        self.assertIsNone(rows[4]["2"])  # EOS breaks history
        self.assertIsNone(rows[4]["3"])

    def test_document_reset_and_isolation(self):
        full_tokens = [1, 10, 11, 2, 1, 20, 21, 2]
        docs = [0, 0, 0, 0, 1, 1, 1, 1]
        pos = [0, 1, 2, 3, 0, 1, 2, 3]
        valid = [True] * 8
        full = NgramAddresser(cfg()).process_chunk(full_tokens, docs, pos, valid)
        isolated = NgramAddresser(cfg()).process_chunk(
            [1, 20, 21, 2], [0] * 4, [0, 1, 2, 3], [True] * 4)
        self.assertEqual(full[4:], isolated)

    def test_chunked_resume_equivalence(self):
        tokens = [1, 10, 11, 12, 13, 14, 2]
        docs, pos, valid = sequence(tokens)
        full = NgramAddresser(cfg()).process_chunk(tokens, docs, pos, valid)
        first = NgramAddresser(cfg())
        head = first.process_chunk(tokens[:4], docs[:4], pos[:4], valid[:4])
        state = first.export_state()
        tail = NgramAddresser(cfg()).resume_state(state)
        rest = tail.process_chunk(tokens[4:], docs[4:], pos[4:], valid[4:])
        self.assertEqual(head + rest, full)

    def test_chunked_document_boundary_resume(self):
        tokens = [1, 10, 11, 2, 1, 20, 21, 2]
        docs = [0, 0, 0, 0, 1, 1, 1, 1]
        pos = [0, 1, 2, 3, 0, 1, 2, 3]
        valid = [True] * 8
        full = NgramAddresser(cfg()).process_chunk(tokens, docs, pos, valid)
        first = NgramAddresser(cfg())
        head = first.process_chunk(tokens[:4], docs[:4], pos[:4], valid[:4])
        state = first.export_state()
        tail = NgramAddresser(cfg()).resume_state(state)
        rest = tail.process_chunk(tokens[4:], docs[4:], pos[4:], valid[4:])
        self.assertEqual(head + rest, full)

    def test_future_perturbation_does_not_change_prefix(self):
        prefix = [1, 10, 11, 12]
        a = NgramAddresser(cfg())
        before = a.process_chunk(prefix, [0] * 4, [0, 1, 2, 3], [True] * 4)
        changed = prefix + [60, 61, 62]
        b = NgramAddresser(cfg())
        after = b.process_chunk(changed, [0] * 7, list(range(7)), [True] * 7)
        self.assertEqual(before, after[:4])

    def test_padding_and_invalid_reset(self):
        tokens = [1, 10, 11, 2, 0, 1, 20, 21, 2]
        docs = [0, 0, 0, 0, -1, 1, 1, 1, 1]
        pos = [0, 1, 2, 3, 0, 0, 1, 2, 3]
        valid = [True, True, True, True, False, True, True, True, True]
        rows = NgramAddresser(cfg()).process_chunk(tokens, docs, pos, valid)
        self.assertIsNone(rows[4]["2"])
        self.assertIsNone(rows[4]["3"])
        self.assertIsNone(rows[5]["2"])
        self.assertIsNone(rows[5]["3"])

    def test_malformed_inputs_rejected(self):
        a = NgramAddresser(cfg())
        with self.assertRaises(NgramError):
            a.process_chunk([1, 10], [0, 0], [0], [True, True])
        with self.assertRaises(NgramError):
            a.process_chunk([1, 10], [0, 0], [0, 2], [True, True])
        with self.assertRaises(NgramError):
            a.process_chunk([1, 10], [0, 0], [0, 1], [True, False])
        with self.assertRaises(NgramError):
            a.process_chunk([1, 999], [0, 0], [0, 1], [True, True])
        with self.assertRaises(NgramError):
            NgramAddresser(cfg(max_chunk_tokens=2)).process_chunk(
                [1, 10, 11], [0, 0, 0], [0, 1, 2], [True] * 3)

    def test_config_and_resume_identity(self):
        for bad in ({"orders": (2,)}, {"heads": 0}, {"rows_per_head": 0},
                    {"row_dim": 0}, {"vocab_size": 0}, {"tokenizer_sha256": "x"}):
            with self.assertRaises(NgramError):
                cfg(**bad).validate()
        a = NgramAddresser(cfg()); state = a.export_state()
        with self.assertRaises(NgramError):
            NgramAddresser(cfg(tokenizer_sha256="b" * 64)).resume_state(state)
        with self.assertRaises(NgramError):
            NgramAddresser(cfg(heads=3)).resume_state(state)

    def test_collision_and_parameter_accounting(self):
        c = cfg(heads=2, rows_per_head=1, row_dim=3)
        a = NgramAddresser(c)
        rows = a.process_chunk([1, 10, 11, 12, 13],
                               [0] * 5, [0, 1, 2, 3, 4], [True] * 5)
        stats = a.stats()
        self.assertGreater(stats["collisions_total"], 0)
        for order in ("2", "3"):
            self.assertEqual(stats["orders"][order]["rows_used"], 2)
            for head in ("0", "1"):
                self.assertEqual(stats["orders"][order]["heads"][head]["rows_used"], 1)
        self.assertEqual(c.parameter_count, 2 * 2 * 1 * 3)
        self.assertEqual(c.parameter_bytes_fp32, c.parameter_count * 4)
        self.assertEqual(c.parameter_bytes_int8, c.parameter_count)
        self.assertEqual(c.table_rows, {"2": 2, "3": 2})
        self.assertTrue(rows)

    def test_duplicate_ngram_is_duplicate_not_collision(self):
        a = NgramAddresser(cfg(rows_per_head=64))
        tokens = [1, 10, 11, 10, 11]
        a.process_chunk(tokens, [0] * 5, list(range(5)), [True] * 5)
        stats = a.stats()["orders"]["2"]
        self.assertGreater(stats["duplicate_lookups"], 0)
        self.assertEqual(stats["rows_used"], stats["unique_keys"])

    def test_cross_process_hash_determinism(self):
        code = (
            "import json,sys; from t0074_ngram import NgramConfig,NgramAddresser;"
            "c=NgramConfig(tokenizer_sha256='a'*64,heads=2,rows_per_head=64,row_dim=4,seed=7,vocab_size=64);"
            "a=NgramAddresser(c);"
            "print(json.dumps(a.process_chunk([1,10,11,12],[0]*4,[0,1,2,3],[True]*4),sort_keys=True))")
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent),
                   PYTHONHASHSEED="random")
        outputs = []
        for _ in range(2):
            result = subprocess.run([sys.executable, "-c", code], env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs.append(result.stdout)
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
