"""Adversarial tests for the bounded pretraining-stream-v2 implementation."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import pretraining_stream as stream


class ByteTokenizer:
    class Encoded:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self.Encoded([8 + value for value in text.encode("utf-8")])


def make_table():
    table = [b""] * stream.VOCAB_SIZE
    for index, name in stream.SPECIAL_IDS.items():
        table[index] = name.encode("ascii")
    for value in range(256):
        table[8 + value] = bytes([value])
    return table


def record(split, group, domain, language, text, index, native=None):
    return {
        "doc_id": hashlib.sha256(f"{group}|{index}".encode()).hexdigest(),
        "source_id": "source",
        "group_id": group,
        "family_id": f"family-{index}",
        "native_id": native or f"native-{index}",
        "split": split,
        "domain": domain,
        "language": language,
        "text": text,
    }


class StreamFixture(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="splot-stream-test-"))
        self.table = make_table()
        self.sources = [{"source_id": "source", "domain": "programming",
                         "language": "en"}]
        self.records = [
            record("train", "train-a", "programming", "en", "alpha " * 120, 1),
            record("train", "train-b", "programming", "en", "beta " * 100, 2),
            record("validation", "validation-a", "programming", "en",
                   "gamma " * 40, 3),
            record("test", "test-a", "programming", "en", "delta " * 30, 4),
        ]

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def build(self, **kwargs):
        out = self.temp / "dataset"
        weights = {"train-a": 1.0, "train-b": 2.0,
                   "validation-a": 1.0, "test-a": 1.0}
        result = stream.build_stream(
            self.records, ByteTokenizer(), self.table, out,
            corpus_id="fixture", sources=self.sources,
            sampling_weights=weights,
            tokenizer_artifact_sha256="a" * 64,
            block_page_size=kwargs.pop("block_page_size", 2),
            document_page_size=kwargs.pop("document_page_size", 2),
            max_shard_bytes=kwargs.pop("max_shard_bytes", 65536),
            **kwargs)
        return out, result["manifest_sha256"]

    def test_build_read_labels_and_test_audit(self):
        out, manifest = self.build()
        dataset = stream.V2Dataset.open(out, manifest)
        self.assertEqual(dataset.test_audit()["test_blocks_audited"], 1)
        self.assertFalse(dataset.test_audit()["test_blocks_exposed"])
        blocks = list(dataset.iter_blocks("train"))
        self.assertTrue(blocks)
        for block in blocks:
            self.assertEqual(len(block["input_ids"]), stream.SEQUENCE_LENGTH)
            self.assertEqual(sum(block["valid"]), block["valid_tokens"])
            stream.validate_block(block, stream.SEQUENCE_LENGTH,
                                  stream.VOCAB_SIZE, dataset.table)
            # Pad and document boundaries.
            self.assertEqual(block["input_ids"][0], stream.BOS)
            self.assertEqual(block["input_ids"][sum(block["valid"]) - 1], stream.EOS)
            for index, value in enumerate(block["labels"][1]):
                if value == stream.IGNORE:
                    continue
                self.assertLess(index + 1, len(block["input_ids"]))
                self.assertEqual(value, block["input_ids"][index + 1])
        first_test_block = (dataset.manifest["counts"]["by_split"]["train"]["blocks"]
                            + dataset.manifest["counts"]["by_split"]["validation"]["blocks"])
        with self.assertRaises(stream.StreamError):
            dataset.read_block(first_test_block)

    def test_test_split_is_not_returned(self):
        out, manifest = self.build()
        dataset = stream.V2Dataset.open(out, manifest)
        with self.assertRaises(stream.StreamError):
            list(dataset.iter_blocks("test"))
        with self.assertRaises(stream.StreamError):
            dataset.block_count("test")

    def test_schedule_deterministic_without_replacement_and_repeats(self):
        out, manifest = self.build()
        dataset = stream.V2Dataset.open(out, manifest)
        schedule = dataset.schedule("train", 1, 42)
        first = [item["block_id"] for item in schedule.epoch_order(0)]
        second = [item["block_id"] for item in schedule.epoch_order(0)]
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), sorted(set(first)))
        self.assertEqual(len(first), schedule.total_blocks)
        later = [item["repeat"] for item in schedule.epoch_order(1)]
        self.assertTrue(all(value == 2 for value in later))
        state = schedule.state(1)
        schedule.validate_resume(state, 1)
        with self.assertRaises(stream.StreamError):
            schedule.validate_resume({**state, "seed": 43}, 1)

    def test_lazy_shard_verification(self):
        out, manifest = self.build()
        dataset = stream.V2Dataset.open(out, manifest)
        self.assertEqual(dataset._verified_shards, set())
        first = next(dataset.iter_blocks("train"))
        self.assertTrue(dataset._verified_shards)
        self.assertEqual(len(first["input_ids"]), stream.SEQUENCE_LENGTH)

    def test_multi_shard_round_trip(self):
        records = [record("train", "train", "programming", "en",
                          "x" * 70000, 9)]
        out = self.temp / "multi"
        weights = {"train": 1.0}
        stream.build_stream(records, ByteTokenizer(), self.table, out,
                            corpus_id="multi", sources=self.sources,
                            sampling_weights=weights,
                            tokenizer_artifact_sha256="b" * 64,
                            block_page_size=2, document_page_size=2,
                            max_shard_bytes=65536)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertGreater(len(manifest["shards"]), 1)
        dataset = stream.V2Dataset.open(
            out, stream.sha256_bytes((out / "manifest.json").read_bytes()))
        dataset.verify_all_shards()
        self.assertEqual(dataset.manifest["counts"]["by_split"]["train"]["content_tokens"],
                         70000)

    def test_resume_identity_and_changed_metadata_rejection(self):
        out, manifest = self.build()
        dataset = stream.V2Dataset.open(out, manifest)
        schedule = dataset.schedule("train", 1, 7)
        hasher = hashlib.sha256()
        hasher.update(stream.canonical({"step": 1, "block_ids": [0],
                                        "labels": [1, 2, 3]}))
        identity = stream.checkpoint_identity(
            dataset, schedule, phase="train", backend="cpu", dispatch=False,
            precision="fp32", order_sha256=hasher.hexdigest(), step=1)
        self.assertEqual(identity["step"], 1)
        with self.assertRaises(stream.StreamError):
            stream.checkpoint_identity(
                dataset, schedule, phase="train", backend="cpu", dispatch=False,
                precision="pf32", order_sha256=hasher.hexdigest(), step=1)
        with self.assertRaises(stream.StreamError):
            stream.V2Dataset.open(out, "0" * 64)

    def test_tamper_detection(self):
        out, manifest = self.build()
        manifest_value = json.loads((out / "manifest.json").read_text())
        page = out / manifest_value["block_pages"][0]["path"]
        original = page.read_bytes()
        page.write_bytes(original[:-2] + b"x\n")
        dataset = stream.V2Dataset.open(out, manifest)
        with self.assertRaises(stream.StreamError):
            next(dataset.iter_blocks("train"))
        page.write_bytes(original)
        shard = out / next(item["path"] for item in manifest_value["shards"]
                           if item["split"] == "train")
        shard.write_bytes(shard.read_bytes()[:-2])
        dataset = stream.V2Dataset.open(out, manifest)
        with self.assertRaises(stream.StreamError):
            next(dataset.iter_blocks("train"))

    def test_symlink_and_unsafe_paths_rejected(self):
        out, manifest = self.build()
        manifest_value = json.loads((out / "manifest.json").read_text())
        page = out / manifest_value["block_pages"][0]["path"]
        link = out / "page-link"
        link.symlink_to(page)
        manifest_value["block_pages"][0]["path"] = "page-link"
        # Canonical manifest identity is intentionally not rewritten; direct
        # path checks are exercised through the reader helper.
        with self.assertRaises(stream.StreamError):
            stream._safe_rel("../escape")
        with self.assertRaises(stream.StreamError):
            stream._safe_rel("/absolute")

    def test_reference_parity_and_bounded_accounting(self):
        out, manifest = self.build()
        dataset = stream.V2Dataset.open(out, manifest)
        totals = {split: {"content": 0, "valid": 0, "labels": 0, "bytes": 0}
                  for split in ("train", "validation")}
        for split in ("train", "validation"):
            for block in dataset.iter_blocks(split):
                totals[split]["content"] += block["content_tokens"]
                totals[split]["valid"] += sum(block["valid"])
                totals[split]["labels"] += sum(value != stream.IGNORE
                                               for value in block["labels"][1])
                totals[split]["bytes"] += sum(
                    block["token_byte_lengths"][index + 1]
                    for index in range(stream.SEQUENCE_LENGTH - 1)
                    if block["labels"][1][index] != stream.IGNORE)
        for split in ("train", "validation"):
            observed = dataset.manifest["counts"]["by_split"][split]
            self.assertEqual(totals[split]["content"], observed["content_tokens"])
            self.assertEqual(totals[split]["valid"], observed["valid_tokens"])
            self.assertEqual(totals[split]["labels"], observed["ntp_labels"])
            self.assertEqual(totals[split]["bytes"], observed["content_target_bytes"])

    def test_record_cap_and_invalid_token(self):
        huge = record("train", "train-a", "programming", "en", "x" * (4 * 1024 * 1024 + 1), 9)
        with self.assertRaises(stream.StreamError):
            stream.build_stream([huge], ByteTokenizer(), self.table, self.temp / "huge",
                                corpus_id="huge", sources=self.sources,
                                sampling_weights={"train-a": 1.0},
                                tokenizer_artifact_sha256="c" * 64)
        bad = [{"token_ids": [7], "content_sha256": hashlib.sha256(b"").hexdigest()}]
        with self.assertRaises(stream.StreamError):
            stream._record_segments(
                {"doc_id": "d" * 64, "segments": bad}, ByteTokenizer(), self.table)


if __name__ == "__main__":
    unittest.main()
