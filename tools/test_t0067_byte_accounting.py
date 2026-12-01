"""T0067 offset-byte accounting tests. Tiny in-process synthetic fixtures only."""
import math
import random
import subprocess
import unittest

from t0067_byte_accounting import (IGNORE, account_block, account_nll, aggregate,
                                   classify_target, content_bpb, validate_block)

PAD, BOS, EOS = 0, 1, 2


def build(length=12, docs=((10, 11, 12),), byte_lengths=None, eos=True):
    ids, doc, pos, valid, control, sizes, labels1, labels2 = [], [], [], [], [], [], [], []
    cursor = 0
    for ordinal, content in enumerate(docs):
        tokens = [BOS] + list(content) + ([EOS] if eos else [])
        ids.extend(tokens); doc.extend([ordinal] * len(tokens))
        pos.extend(range(len(tokens))); valid.extend([True] * len(tokens))
        control.extend([True] + [False] * len(content) + ([True] if eos else []))
        if byte_lengths is None:
            sizes.extend([0] + [3] * len(content) + ([0] if eos else []))
        elif byte_lengths and isinstance(byte_lengths[0], list):
            sizes.extend(byte_lengths[ordinal])
        else:
            sizes.extend(byte_lengths[cursor:cursor + len(tokens)])
            cursor += len(tokens)
        for p in range(len(tokens)):
            labels1.append(tokens[p + 1] if p + 1 < len(tokens) else IGNORE)
            labels2.append(tokens[p + 2] if p + 2 < len(tokens) else IGNORE)
    pad = length - len(ids)
    ids.extend([PAD] * pad); doc.extend([-1] * pad); pos.extend([0] * pad)
    valid.extend([False] * pad); control.extend([True] * pad); sizes.extend([0] * pad)
    labels1.extend([IGNORE] * pad); labels2.extend([IGNORE] * pad)
    block = {"input_ids": ids, "document_ids": doc, "position_ids": pos,
             "valid": valid, "control_mask": control,
             "token_byte_lengths": sizes, "labels": {1: labels1, 2: labels2}}
    validate_block(block, length)
    return block


class AccountingTests(unittest.TestCase):
    def test_offset1_uses_p_plus_one_and_offset2_p_plus_two(self):
        block = build(byte_lengths=[0, 2, 3, 4, 0])
        a = account_block(block)
        self.assertEqual(a[1]["content_labels"], 3)
        self.assertEqual(a[1]["content_bytes"], 2 + 3 + 4)
        self.assertEqual(a[1]["eos_labels"], 1)
        self.assertEqual(a[2]["content_labels"], 2)
        self.assertEqual(a[2]["content_bytes"], 3 + 4)
        self.assertEqual(a[2]["eos_labels"], 1)
        self.assertNotEqual(a[1]["content_bytes"], a[2]["content_bytes"])

    def test_target_bytes_not_source_bytes(self):
        block = build(byte_lengths=[0, 9, 1, 2, 0])
        a = account_block(block)
        self.assertEqual(a[1]["content_bytes"], 9 + 1 + 2)
        self.assertEqual(a[2]["content_bytes"], 1 + 2)

    def test_pad_and_multiple_documents(self):
        block = build(20, docs=((10, 11, 12), (20, 21, 22, 23)),
                      byte_lengths=[0, 1, 2, 3, 0, 0, 4, 5, 6, 7, 0])
        a = account_block(block)
        self.assertEqual(a[1]["invalid_labels"], 0)
        self.assertEqual(a[2]["invalid_labels"], 0)
        self.assertEqual(a[1]["content_labels"], 7)
        self.assertEqual(a[2]["content_labels"], 5)
        self.assertGreater(a[1]["content_bytes"], a[2]["content_bytes"])

    def test_cross_document_and_token_mismatch_are_invalid(self):
        block = build(12)
        block["labels"][1][2] = 99  # token mismatch
        a = account_block(block)
        self.assertEqual(a[1]["invalid_reasons"].get("token_mismatch"), 1)
        block = build(12)
        block["document_ids"][2] = 1
        a = account_block(block)
        self.assertGreaterEqual(a[1]["invalid_reasons"].get("cross_document", 0), 1)

    def test_truncated_and_zero_byte_content(self):
        block = build(12)
        block["labels"][1][11] = 10
        block["valid"][11] = False
        a = account_block(block)
        self.assertEqual(a[1]["invalid_reasons"].get("truncated"), 1)
        block = build(12)
        block["token_byte_lengths"][2] = 0
        a = account_block(block)
        self.assertEqual(a[1]["invalid_reasons"].get("zero_byte_content"), 1)

    def test_empty_offsets_null_bpb(self):
        block = build(12, docs=((),), eos=False)
        a = account_block(block)
        self.assertEqual(a[1]["labels"], 0)
        self.assertIsNone(content_bpb(0.0, a[1]["content_bytes"]))
        self.assertIsNone(content_bpb(1.0, 0))

    def test_hand_calculated_nll_and_bpb(self):
        block = build(byte_lengths=[0, 2, 3, 4, 0])
        nll = [0.0] * 12
        nll[0] = 1.0; nll[1] = 2.0; nll[2] = 3.0; nll[3] = 4.0
        correct = [True, True, False, True] + [False] * 8
        a = account_nll(block, 1, nll, correct)
        self.assertEqual(a["content_bytes"], 9)
        self.assertAlmostEqual(a["content_nll"], 6 / 3)
        self.assertAlmostEqual(a["content_bpb"], 6 / (math.log(2) * 9))
        self.assertAlmostEqual(a["eos_nll"], 4.0)
        self.assertEqual(a["eos_labels"], 1)
        self.assertAlmostEqual(a["content_accuracy"], 2 / 3)

    def test_independent_bruteforce_oracle(self):
        rng = random.Random(7)
        for _ in range(20):
            block = build(16, docs=((10, 11, 12, 13), (20, 21, 22)),
                          byte_lengths=[0, rng.randint(1, 5), rng.randint(1, 5),
                                        rng.randint(1, 5), rng.randint(1, 5), 0,
                                        0, rng.randint(1, 5), rng.randint(1, 5),
                                        rng.randint(1, 5), 0])
            a = account_block(block)
            for offset in (1, 2):
                expected_bytes = expected_labels = 0
                for p, label in enumerate(block["labels"][offset]):
                    if label == IGNORE:
                        continue
                    expected_labels += 1
                    t = p + offset
                    if (t < 16 and block["valid"][t]
                            and block["document_ids"][t] == block["document_ids"][p]
                            and block["position_ids"][t] == block["position_ids"][p] + offset
                            and block["input_ids"][t] == label
                            and not block["control_mask"][t]
                            and block["token_byte_lengths"][t] > 0):
                        expected_bytes += block["token_byte_lengths"][t]
                self.assertEqual(a[offset]["labels"], expected_labels)
                self.assertEqual(a[offset]["content_bytes"], expected_bytes)

    def test_aggregate_zero_denominators(self):
        block = build(12, docs=((),), eos=False)
        a = account_block(block)
        rows = [{1: account_nll(block, 1, [0.0] * 12), 2: account_nll(block, 2, [0.0] * 12)}]
        out = aggregate(rows)
        self.assertIsNone(out[1]["content_bpb"])
        self.assertIsNone(out[1]["content_nll"])
        self.assertIsNone(out[1]["content_accuracy"])


if __name__ == "__main__":
    unittest.main()
