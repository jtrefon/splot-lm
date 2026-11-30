"""Adversarial tests for the hardened pretraining-stream-v3 implementation."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import pretraining_stream_v3 as stream


def make_table():
    table = [b""] * stream.VOCAB_SIZE
    for index, name in stream.SPECIAL_IDS.items():
        table[index] = name.encode("ascii")
    for value in range(256):
        table[8 + value] = bytes([value])
    return table


def token_ids(text):
    return [8 + value for value in text.encode("utf-8")]


def item(text, index, *, domain="programming", language="en", segment_id=None):
    raw = text.encode("utf-8")
    return {"segment_id": segment_id or f"seg-{index}",
            "native_id": f"native-{index}", "domain": domain,
            "language": language, "token_ids": token_ids(text),
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "text_bytes": len(raw)}


def record(index, text, *, split="train", group="train-a",
           source="source", domain="programming", language="en",
           doc_id=None, items=None):
    return {"schema": stream.DOC_SCHEMA,
            "doc_id": doc_id or f"{index:064x}",
            "family_id": f"family-{index}", "source_id": source,
            "group_id": group, "split": split,
            "items": items if items is not None else [
                item(text, index, domain=domain, language=language)]}


class StreamFixture(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="splot-v3-test-"))
        self.table = make_table()
        self.sources = [{"source_id": "source", "attribution": "fixture",
                         "license_id": "test", "revision": "r1",
                         "source_url": "https://example.invalid/source",
                         "license_evidence_sha256": "a" * 64,
                         "allowed_domains": ["programming", "systems"],
                         "allowed_languages": ["en", "pl", "code"]}]
        self.records = [
            record(1, "alpha " * 80),
            record(2, "beta " * 60, group="train-b", domain="systems"),
            record(3, "gamma " * 40, split="validation", group="validation-a"),
            record(4, "delta " * 30, split="test", group="test-a"),
        ]
        self.weights = {"train-a": 1.0, "train-b": 2.0,
                        "validation-a": 1.0, "test-a": 1.0}

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def build(self, records=None, name="dataset", **kwargs):
        out = self.temp / name
        chosen = records if records is not None else self.records
        used_groups = {row["group_id"] for row in chosen}
        weights = {key: value for key, value in self.weights.items()
                   if key in used_groups}
        result = stream.build_stream(
            chosen, out,
            corpus_id="fixture", sources=self.sources,
            sampling_weights=weights, token_table=self.table,
            tokenizer_artifact_sha256="b" * 64,
            block_page_size=kwargs.pop("block_page_size", 2),
            document_page_size=kwargs.pop("document_page_size", 2),
            max_shard_bytes=kwargs.pop("max_shard_bytes", 65536),
            **kwargs)
        return out, result["manifest_sha256"]

    def open(self, out, manifest):
        return stream.V3Dataset.open(out, manifest)

    def test_build_read_labels_test_audit_and_mixed_items(self):
        mixed = record(9, "", group="train-a", items=[
            item("mixed " * 40, 91, domain="programming", language="en"),
            item(" razem " * 20, 92, domain="systems", language="pl")])
        records = [self.records[0], mixed, self.records[1],
                   self.records[2], self.records[3]]
        out, manifest = self.build(records)
        dataset = self.open(out, manifest)
        self.assertEqual(dataset.test_audit()["test_blocks_audited"], 1)
        self.assertFalse(dataset.test_audit()["test_blocks_exposed"])
        blocks = list(dataset.iter_blocks("train"))
        self.assertTrue(blocks)
        self.assertTrue(any(block["language"] == "mixed" for block in blocks))
        for block in blocks:
            stream.validate_block(block, stream.SEQUENCE_LENGTH,
                                  stream.VOCAB_SIZE, dataset.table)
            self.assertEqual(sum(block["valid"]), block["valid_tokens"])
            self.assertEqual(block["input_ids"][0], stream.BOS)
            self.assertEqual(block["input_ids"][sum(block["valid"]) - 1],
                             stream.EOS)
        dataset.close()

    def test_test_split_is_not_exposed(self):
        out, manifest = self.build()
        dataset = self.open(out, manifest)
        with self.assertRaises(stream.StreamError):
            list(dataset.iter_blocks("test"))
        with self.assertRaises(stream.StreamError):
            dataset.block_count("test")
        with self.assertRaises(stream.StreamError):
            list(dataset.iter_segments("test"))
        dataset.close()

    def test_schedule_deterministic_cursor_and_replay(self):
        out, manifest = self.build()
        dataset = self.open(out, manifest)
        schedule = dataset.schedule("train", 1, 42)
        first = [entry["block_id"] for entry in schedule.epoch_order(0)]
        second = [entry["block_id"] for entry in schedule.epoch_order(0)]
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), sorted(set(first)))
        state = schedule.state(1)
        schedule.validate_resume(state, 1)
        self.assertEqual(state["cursor"]["blocks_consumed"], 1)
        with self.assertRaises(stream.StreamError):
            schedule.validate_resume({**state, "seed": 43}, 1)
        dataset.close()

    def test_checkpoint_identity_changed_metadata_rejected(self):
        out, manifest = self.build()
        dataset = self.open(out, manifest)
        schedule = dataset.schedule("train", 1, 7)
        digest = "c" * 64
        identity = stream.checkpoint_identity(
            dataset, schedule, phase="train", backend="cpu",
            dispatch="reference", precision="fp32", config_sha256=digest,
            objective="splot-ntp", optimizer={"name": "muon"},
            order_sha256=digest, order_count=1, history_sha256=digest,
            history_count=1, rng_sha256=digest, step=1)
        self.assertEqual(identity["schedule_cursor"]["blocks_consumed"], 1)
        with self.assertRaises(stream.StreamError):
            stream.checkpoint_identity(
                dataset, schedule, phase="train", backend="cpu",
                dispatch="pf32", precision="fp32", config_sha256=digest,
                objective="splot-ntp", optimizer={"name": "muon"},
                order_sha256=digest, order_count=1, history_sha256=digest,
                history_count=1, rng_sha256=digest, step=1)
        dataset.close()

    def test_bounded_page_cache_evicts(self):
        records = [record(100 + index, f"doc{index} " * 40, group="train-a")
                   for index in range(24)]
        out, manifest = self.build(records, name="cache",
                                   block_page_size=1, document_page_size=1)
        dataset = self.open(out, manifest)
        seen = 0
        for _ in dataset.iter_blocks("train"):
            seen += 1
            stats = dataset.memory_accounting(1)["page_cache"]["block"]
            self.assertLessEqual(stats["pages"], stream.PAGE_CACHE_PAGES)
            self.assertLessEqual(stats["bytes"], stream.PAGE_CACHE_BYTES)
        self.assertGreater(seen, 10)
        self.assertGreater(dataset.memory_accounting(1)["page_cache"]["block"]["evictions"], 0)
        dataset.close()

    def test_post_open_page_path_swap_rejected(self):
        out, manifest = self.build(name="swap-page")
        dataset = self.open(out, manifest)
        pages = sorted((out / "blocks").glob("*.jsonl"))
        self.assertGreaterEqual(len(pages), 2)
        original = pages[0].read_bytes()
        replacement = pages[1].read_bytes()
        os.replace(pages[1], pages[0])
        try:
            with self.assertRaises(stream.StreamError):
                next(dataset.iter_blocks("train"))
        finally:
            pages[0].write_bytes(original)
            dataset.close()

    def test_post_open_shard_path_swap_and_mutation_rejected(self):
        records = [record(200 + index, f"shard{index:03d} " * 50, group="train-a")
                   for index in range(120)]
        out, manifest = self.build(records, name="swap-shard",
                                   max_shard_bytes=65536,
                                   block_page_size=8, document_page_size=8)
        dataset = self.open(out, manifest)
        shards = sorted((out).glob("tokens-train-*.bin"))
        self.assertGreaterEqual(len(shards), 2)
        original = [path.read_bytes() for path in shards]
        os.replace(shards[1], shards[0])
        try:
            with self.assertRaises(stream.StreamError):
                next(dataset.iter_blocks("train"))
        finally:
            shards[0].write_bytes(original[0])
            shards[1].write_bytes(original[1])
            dataset.close()
        dataset = self.open(out, manifest)
        target = sorted((out).glob("tokens-train-*.bin"))[0]
        data = bytearray(target.read_bytes())
        data[-1] ^= 1
        target.write_bytes(bytes(data))
        time.sleep(0.01)
        try:
            with self.assertRaises(stream.StreamError):
                next(dataset.iter_blocks("train"))
        finally:
            target.write_bytes(original[0])
            dataset.close()

    def test_page_mutation_same_inode_rejected(self):
        out, manifest = self.build(name="mutate-page")
        dataset = self.open(out, manifest)
        page = sorted((out / "blocks").glob("*.jsonl"))[0]
        data = bytearray(page.read_bytes())
        data[0] = ord("{")
        page.write_bytes(bytes(data))
        time.sleep(0.01)
        try:
            with self.assertRaises(stream.StreamError):
                next(dataset.iter_blocks("train"))
        finally:
            dataset.close()

    def test_duplicate_and_unverified_admission_rejected(self):
        duplicate = record(1, "alpha " * 80)
        with self.assertRaises(stream.StreamError):
            self.build(self.records + [duplicate], name="duplicate-doc")
        near = [record(5, "alpha " * 80, doc_id="d" * 64),
                record(6, "alpha " * 80 + "x", doc_id="e" * 64)]
        with self.assertRaises(stream.StreamError):
            self.build(near, name="duplicate-exact")
        missing = record(7, "unique " * 30)
        del missing["items"][0]["native_id"]
        with self.assertRaises(stream.StreamError):
            self.build([missing], name="missing-native")
        bad_domain = record(8, "unique " * 30,
                            items=[item("x", 8, domain="math")])
        with self.assertRaises(stream.StreamError):
            self.build([bad_domain], name="bad-domain")
        duplicate_segment = [record(10, "first " * 20, doc_id="f" * 64,
                                    items=[item("first " * 20, 10,
                                                segment_id="same")]),
                             record(11, "second " * 20, group="train-b",
                                    doc_id="1" * 64,
                                    items=[item("second " * 20, 11,
                                                segment_id="same")])]
        with self.assertRaises(stream.StreamError):
            self.build(duplicate_segment, name="duplicate-segment")
        unsorted = [record(12, "later " * 20, group="train-b"),
                    record(13, "earlier " * 20, group="train-a")]
        with self.assertRaises(stream.StreamError):
            self.build(unsorted, name="unsorted")

    def test_streaming_integrity_and_privacy_flags(self):
        out, manifest = self.build()
        dataset = self.open(out, manifest)
        report = dataset.integrity()
        self.assertFalse(report["test_blocks_exposed"])
        self.assertGreaterEqual(report["files"], 6)
        self.assertEqual(len(report["aggregate_sha256"]), 64)
        self.assertLessEqual(report["page_cache"]["block"]["bytes"],
                             stream.PAGE_CACHE_BYTES)
        dataset.close()

    def test_source_registry_fails_closed(self):
        bad = [{"source_id": "source", "attribution": "fixture",
                "license_id": "test", "revision": "r1",
                "source_url": "https://example.invalid/source",
                "license_evidence_sha256": "a" * 64,
                "allowed_domains": ["unknown"], "allowed_languages": ["en"]}]
        with self.assertRaises(stream.StreamError):
            stream.build_stream([self.records[0]], self.temp / "bad-source",
                                corpus_id="bad", sources=bad,
                                sampling_weights={"train-a": 1.0},
                                token_table=self.table,
                                tokenizer_artifact_sha256="b" * 64)


if __name__ == "__main__":
    unittest.main()
