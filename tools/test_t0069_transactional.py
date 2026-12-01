"""T0069 strict accounting and transactional v4 reader tests.

Hosted CPU CI only while the live Mac gate is blocked. The fixture is an actual
tiny v4 dataset built with the existing bridge/test tools, not a fake block list.
"""
import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import corpus_bridge_v4 as bridge
from t0069_byte_accounting import (AccountingError, account_block, account_nll,
                                   aggregate, content_bpb)
from t0069_panel_adapter import panel_summary
from t0069_stream import (BoundedBatchReader, StreamError, StreamIdentity,
                          StreamOrder, TransactionError, open_v4_reader)
from test_corpus_bridge_v4 import (REGISTRY, ByteTokenizer, canonical,
                                   make_record, token_table)
from test_t0067_byte_accounting import build as synthetic_block

SPECIAL = set(range(8))


def make_dataset(root, *, records=None):
    root = Path(root)
    registry = root / "registry.json"
    registry.write_bytes(canonical(REGISTRY))
    table = token_table(8192)
    table_path = root / "table.json"
    table_path.write_bytes(canonical({
        "schema": bridge.TOKEN_TABLE_SCHEMA, "version": 1,
        "vocab_size": 8192,
        "special_ids": {name: index for index, name in bridge.SPECIAL_IDS.items()},
        "token_bytes": [value.hex() for value in table]}))
    if records is None:
        records = [
            make_record(f"alpha beta gamma delta {index} " * 20, index,
                        split="train", group=f"train-{index}")
            for index in range(4)
        ]
        records += [make_record("validation text 90 " * 20, 90,
                                split="validation", group="validation-a"),
                    make_record("sealed test text 91 " * 20, 91,
                                split="test", group="test-a")]
    input_path = root / "input.jsonl"
    input_path.write_bytes(b"".join(canonical(row) + b"\n" for row in records))
    result = bridge.build_bridge(
        input_path, registry, table_path, ByteTokenizer(), root / "stream",
        corpus_id="fixture", vocab_size=8192,
        tokenizer_artifact_sha256="c" * 64,
        tokenizer_sha256="d" * 64,
        block_page_size=2, document_page_size=2)
    dataset = bridge.V4Dataset.open(root / "stream", result["manifest_sha256"])
    return dataset, result["manifest_sha256"]


class AccountingTests(unittest.TestCase):
    def test_hand_calculated_offsets_and_strict_source_checks(self):
        block = synthetic_block(16, byte_lengths=[0, 2, 3, 4, 0])
        a = account_block(block, special_ids=SPECIAL)
        self.assertEqual(a[1]["content_bytes"], 2 + 3 + 4)
        self.assertEqual(a[2]["content_bytes"], 3 + 4)
        self.assertEqual(a[1]["ordinary_labels"], 4)
        self.assertEqual(a[2]["ordinary_labels"], 3)
        self.assertEqual(a[1]["invalid_labels"], 0)
        self.assertEqual(a[1]["unexpected_ignored"], 0)

    def test_invalid_source_mask_and_ignored_fail_closed(self):
        block = synthetic_block(16)
        block["valid"][1] = False
        with self.assertRaises(AccountingError):
            account_block(block, special_ids=SPECIAL)
        block = synthetic_block(16)
        block["control_mask"][4] = False
        with self.assertRaises(AccountingError):
            account_block(block, special_ids=SPECIAL)
        block = synthetic_block(16)
        block["labels"][2][0] = -100
        with self.assertRaises(AccountingError):
            account_block(block, special_ids=SPECIAL)

    def test_negative_nll_and_missing_correctness(self):
        block = synthetic_block(16)
        nll = [0.0] * 16
        nll[1] = -1.0
        with self.assertRaises(AccountingError):
            account_nll(block, 1, nll, special_ids=SPECIAL)
        nll[1] = 1.0
        out = account_nll(block, 1, nll, special_ids=SPECIAL)
        self.assertIsNone(out["ordinary_accuracy"])
        self.assertIsNone(out["content_accuracy"])
        self.assertIsNotNone(out["content_bpb"])

    def test_aggregate_depth_and_null_denominators(self):
        block = synthetic_block(16)
        rows = []
        for depth in (1, 2):
            one = account_nll(block, 1, [1.0] * 16, [True] * 16,
                              special_ids=SPECIAL)
            two = account_nll(block, 2, [1.0] * 16, [True] * 16,
                              special_ids=SPECIAL)
            one["depth"] = depth
            two["depth"] = depth
            rows.append({1: one, 2: two})
        out = aggregate(rows)
        self.assertIn((1, 1), out)
        self.assertIn((1, 2), out)
        self.assertEqual(out[(1, 1)]["ordinary_labels"],
                         out[(1, 2)]["ordinary_labels"])
        empty = synthetic_block(16, docs=((),), eos=False)
        zero = account_nll(empty, 1, [0.0] * 16, special_ids=SPECIAL)
        self.assertIsNone(zero["content_bpb"])


class V4FixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="splot-t0069-"))
        self.dataset, self.manifest = make_dataset(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_actual_v4_identity_and_arrays(self):
        reader = open_v4_reader(self.tmp / "stream", self.manifest,
                                batch_size=2, seed=42, epoch=0)
        self.assertGreater(len(reader.order.block_ids), 1)
        batch = reader.reserve_next()
        self.assertIsNotNone(batch)
        self.assertEqual(set(batch["arrays"]), {
            "input_ids", "document_ids", "position_ids", "valid",
            "labels_1", "labels_2"})
        self.assertEqual(len(batch["arrays"]["input_ids"]), len(batch["block_ids"]))
        state = reader.state()
        self.assertEqual(state["next_batch_index"], 0)
        self.assertEqual(state["consumed_batches"], 0)
        self.assertGreater(reader.memory_accounting()["order_bytes_estimate"], 0)
        self.assertEqual(reader.memory_accounting()["block_lru_entries"], 0)
        reader.close()

    def test_commit_only_after_success_and_resume_exact(self):
        reader = open_v4_reader(self.tmp / "stream", self.manifest,
                                batch_size=2, seed=42, epoch=0)
        first = reader.reserve_next()
        with self.assertRaises(TransactionError):
            reader.commit(first, update_success=False)
        self.assertEqual(reader.state()["next_batch_index"], 0)
        same = reader.reserve_next()
        self.assertEqual(first["batch_sha256"], same["batch_sha256"])
        reader.commit(same)
        state = reader.state()
        self.assertEqual(state["next_batch_index"], 1)
        resumed = open_v4_reader(self.tmp / "stream", self.manifest,
                                 batch_size=2, seed=42, epoch=0).resume(state)
        second = resumed.reserve_next()
        self.assertNotEqual(first["batch_sha256"], second["batch_sha256"])
        resumed.commit(second)
        self.assertEqual(resumed.state()["consumed_batches"], 2)
        reader.close(); resumed.close()

    def test_identity_tamper_and_stale_cursor_rejected(self):
        reader = open_v4_reader(self.tmp / "stream", self.manifest,
                                batch_size=2, seed=42, epoch=0)
        state = reader.state()
        bad = dict(state); bad["order_sha256"] = "0" * 64
        with self.assertRaises(StreamError):
            reader.resume(bad)
        bad = dict(state); bad["next_batch_index"] = 1
        with self.assertRaises(StreamError):
            reader.resume(bad)
        bad = dict(state); bad["committed_hashes"] = ["0" * 64]
        with self.assertRaises(StreamError):
            reader.resume(bad)
        bad = dict(state); bad["identity"] = dict(state["identity"])
        bad["identity"]["manifest_sha256"] = "0" * 64
        with self.assertRaises(StreamError):
            reader.resume(bad)

    def test_actual_v4_label_accounting_and_panel_adapter(self):
        blocks = list(self.dataset.iter_blocks("train"))
        self.assertTrue(blocks)
        rows = []
        for block in blocks:
            nll = [0.0] * len(block["input_ids"])
            correct = [False] * len(block["input_ids"])
            a = account_nll(block, 1, nll, correct, special_ids=SPECIAL)
            b = account_nll(block, 2, nll, correct, special_ids=SPECIAL)
            self.assertEqual(a["invalid_labels"], 0)
            self.assertEqual(b["invalid_labels"], 0)
            self.assertIsNotNone(a["content_bpb"])
            self.assertEqual(a["content_accuracy"], 0.0)
            rows.append({1: a, 2: b})
        summary = aggregate(rows)
        self.assertEqual(summary[(1, 1)]["invalid_labels"], 0)
        panel = panel_summary([{"block": block, "nll_1": [0.0] * 512,
                                "nll_2": [0.0] * 512}
                               for block in blocks], special_ids=SPECIAL)
        self.assertIn("offset1_depth1", panel)
        self.assertIn("offset2_depth1", panel)

    def test_wrong_block_and_corrupt_metadata_fail(self):
        reader = open_v4_reader(self.tmp / "stream", self.manifest,
                                batch_size=2, seed=42, epoch=0)
        original = reader.source.read_block
        def wrong(block_id):
            block = original(block_id)
            block["block_id"] = block_id + 10000
            return block
        reader.source.read_block = wrong
        with self.assertRaises(StreamError):
            reader.reserve_next()
        reader.close()


if __name__ == "__main__":
    unittest.main()
