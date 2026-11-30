"""Synthetic adversarial tests for the T0054 v4 corpus bridge."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import pretraining_stream_v3 as v3

REGISTRY = {
    "schema": bridge.REGISTRY_SCHEMA, "version": 1,
    "sources": [{
        "source_id": "fixture", "source_family": "fixture-family",
        "revision": "git:" + "a" * 40,
        "license_id": "CC-BY-4.0", "license_version": "4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_evidence_sha256": "b" * 64,
        "attribution": "synthetic fixture",
        "source_url": "https://example.invalid/source",
        "item_url_prefix": "https://example.invalid/items/",
        "allowed_domains": ["systems", "programming", "social_science",
                           "general"],
        "allowed_languages": ["en", "pl", "code"],
        "allowed_derivations": ["original", "derived"],
    }],
}


def token_table(vocab):
    values = [b""] * vocab
    for index, name in bridge.SPECIAL_IDS.items():
        values[index] = name.encode("ascii")
    for value in range(256):
        values[8 + value] = bytes([value])
    return values


class ByteTokenizer:
    class Encoded:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self.Encoded([8 + value for value in text.encode("utf-8")])


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def make_record(text, index, *, split="train", group="train-a",
                domain="systems", language="en", family=None,
                source_id="fixture", item_url=None, **overrides):
    raw = text.encode("utf-8")
    identity = {"source_id": source_id, "source_family": "fixture-family",
                "source_revision": "git:" + "a" * 40,
                "record_id": f"record-{index}",
                "parent_record_id": "", "derivation": "original"}
    record = {
        "schema": bridge.DOC_SCHEMA,
        "doc_id": hashlib.sha256(canonical(identity)).hexdigest(),
        "source_id": source_id, "group_id": group,
        "source_url": "https://example.invalid/source",
        "revision": "git:" + "a" * 40,
        "license_id": "CC-BY-4.0",
        "license_evidence_sha256": "b" * 64,
        "attribution": "synthetic fixture",
        "language": language, "domain": domain,
        "subdomain": "unit", "genre": "test", "split": split,
        "content_sha256": hashlib.sha256(raw).hexdigest(),
        "text": text,
        "provenance": {
            "source_family": "fixture-family",
            "source_revision": "git:" + "a" * 40,
            "record_id": f"record-{index}",
            "item_sha256": hashlib.sha256(raw).hexdigest(),
            "item_url": item_url or f"https://example.invalid/items/{index}",
            "license_id": "CC-BY-4.0", "license_version": "4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "license_evidence_sha256": "b" * 64,
            "license_basis": "synthetic test licence",
            "attribution": "synthetic fixture",
            "derivation": "original", "parent_record_id": "",
            "family_keys": family or [group],
            "retrieved_utc": "2026-11-30T00:00:00Z",
        },
    }
    record.update(overrides)
    return record


class BridgeFixture(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="splot-bridge-test-"))
        self.registry_path = self.temp / "registry.json"
        self.registry_path.write_bytes(canonical(REGISTRY))

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def write_input(self, records, name="input.jsonl"):
        path = self.temp / name
        path.write_bytes(b"".join(canonical(row) + b"\n" for row in records))
        return path

    def build(self, records, *, vocab=8192, name="stream", **kwargs):
        table = token_table(vocab)
        table_path = self.temp / f"table-{vocab}.json"
        table_path.write_bytes(canonical({
            "schema": bridge.TOKEN_TABLE_SCHEMA, "version": 1,
            "vocab_size": vocab,
            "special_ids": {name: index for index, name in
                            bridge.SPECIAL_IDS.items()},
            "token_bytes": [value.hex() for value in table]}))
        input_path = self.write_input(records, name + ".jsonl")
        result = bridge.build_bridge(
            input_path, self.registry_path, table_path, ByteTokenizer(),
            self.temp / name, corpus_id="fixture", vocab_size=vocab,
            tokenizer_artifact_sha256="c" * 64,
            block_page_size=4, document_page_size=4)
        return result["dataset"], result

    def standard_records(self):
        return [
            make_record("alpha beta gamma " * 30, 1, split="train",
                        group="train-a", domain="systems", language="en"),
            make_record("zażółć gęślą jaźń " * 25, 2, split="train",
                        group="train-b", domain="social_science",
                        language="pl"),
            make_record("def function(x): return x + 1\n" * 20, 3,
                        split="train", group="train-c", domain="programming",
                        language="code"),
            make_record("mixed text " * 20, 4, split="validation",
                        group="validation-a", domain="general", language="en"),
            make_record("test only " * 20, 5, split="test",
                        group="test-a", domain="general", language="en"),
        ]

    def test_variable_vocab_blocks_labels_and_sealed_test(self):
        for vocab in bridge.SUPPORTED_VOCABS:
            dataset, result = self.build(self.standard_records(), vocab=vocab,
                                         name=f"v{vocab}")
            self.assertEqual(dataset.manifest["vocab_size"], vocab)
            blocks = list(dataset.iter_blocks("train"))
            self.assertTrue(blocks)
            for block in blocks:
                bridge.validate_block(block, vocab, dataset.table)
                self.assertEqual(block["input_ids"][0], bridge.BOS)
                self.assertEqual(block["input_ids"][sum(block["valid"]) - 1],
                                 bridge.EOS)
                for index, value in enumerate(block["labels"][1]):
                    if value != bridge.IGNORE:
                        self.assertLess(index + 1, len(block["input_ids"]))
                        self.assertEqual(value, block["input_ids"][index + 1])
            audit = dataset.test_audit()
            self.assertFalse(audit["test_blocks_exposed"])
            self.assertEqual(audit["test_blocks_audited"], 1)
            with self.assertRaises(bridge.BridgeError):
                list(dataset.iter_blocks("test"))
            with self.assertRaises(bridge.BridgeError):
                list(dataset.iter_segments("test"))
            dataset.integrity()

    def test_optional_item_segments_are_preserved(self):
        record = make_record("alpha beta gamma delta " * 20, 50)
        record["items"] = [
            {"text": "alpha beta ", "item_sha256":
             hashlib.sha256(b"alpha beta ").hexdigest()},
            {"text": "gamma delta " * 20, "item_sha256":
             hashlib.sha256(("gamma delta " * 20).encode()).hexdigest()},
        ]
        record["text"] = "".join(item["text"] for item in record["items"])
        record["content_sha256"] = hashlib.sha256(
            record["text"].encode()).hexdigest()
        record["provenance"]["item_sha256"] = record["content_sha256"]
        dataset, _ = self.build([record], name="items")
        blocks = list(dataset.iter_blocks("train"))
        self.assertTrue(blocks)
        self.assertEqual(sum(block["content_tokens"] for block in blocks),
                         len(record["text"].encode("utf-8")))
        for block in blocks:
            bridge.validate_block(block, 8192, dataset.table)

    def test_content_target_bytes_and_order(self):
        dataset, _ = self.build(self.standard_records(), vocab=16384)
        totals = {"content": 0, "labels": 0, "bytes": 0}
        for block in dataset.iter_blocks("train"):
            totals["content"] += block["content_tokens"]
            totals["labels"] += sum(value != bridge.IGNORE
                                    for value in block["labels"][1])
            totals["bytes"] += sum(
                block["token_byte_lengths"][index + 1]
                for index in range(bridge.SEQUENCE_LENGTH - 1)
                if block["labels"][1][index] != bridge.IGNORE)
        observed = dataset.manifest["counts"]["by_split"]["train"]
        self.assertEqual(totals["content"], observed["content_tokens"])
        self.assertEqual(totals["labels"], observed["ntp_labels"])
        self.assertEqual(totals["bytes"], observed["content_target_bytes"])

    def test_strict_metadata_rejection(self):
        records = self.standard_records()
        cases = []
        bad = make_record("unique metadata " * 20, 10)
        bad["revision"] = "git:" + "d" * 40
        cases.append((bad, "revision"))
        bad = make_record("unique metadata " * 20, 11)
        bad["provenance"]["license_evidence_sha256"] = "d" * 64
        cases.append((bad, "licence"))
        bad = make_record("unique metadata " * 20, 12)
        bad["provenance"]["attribution"] = "other"
        cases.append((bad, "attribution"))
        bad = make_record("unique metadata " * 20, 13)
        bad["domain"] = "math"
        cases.append((bad, "domain"))
        for index, (record, label) in enumerate(cases):
            with self.subTest(label=label):
                with self.assertRaises(bridge.BridgeError):
                    self.build([record], name=f"bad-{index}")

    def test_duplicate_exact_normalized_near_and_segment(self):
        base = make_record("duplicate " * 40, 20)
        exact = make_record("duplicate " * 40, 21, group="train-b")
        with self.assertRaises(bridge.BridgeError):
            self.build([base, exact], name="exact")
        left = make_record("Hello, world! " * 30, 22, group="train-a")
        right = make_record("hello world " * 30, 23, group="train-b")
        with self.assertRaises(bridge.BridgeError):
            self.build([left, right], name="normalized")
        near_left = make_record("alpha beta gamma delta " * 40, 24,
                                group="train-a", family=["near"])
        near_right = make_record("alpha beta gamma delta " * 40 + "x", 25,
                                 group="train-b", family=["near"])
        with self.assertRaises(bridge.BridgeError):
            self.build([near_left, near_right], name="near")

    def test_transitive_family_cross_split_rejected(self):
        left = make_record("family one " * 30, 30, split="train",
                           group="train-a", family=["shared-family", "train-a"])
        right = make_record("family two " * 30, 31, split="validation",
                            group="validation-a",
                            family=["shared-family", "validation-a"])
        with self.assertRaises(bridge.BridgeError):
            self.build([left, right], name="family")

    def test_corruption_and_page_tamper_rejected(self):
        dataset, result = self.build(self.standard_records(), name="tamper")
        root = Path(dataset.root)
        page = root / dataset.manifest["block_pages"][0]["path"]
        original = page.read_bytes()
        page.write_bytes(original[:-2] + b"x\n")
        with self.assertRaises(bridge.BridgeError):
            list(dataset.iter_blocks("train"))
        page.write_bytes(original)
        shard = root / dataset.manifest["shards"][0]["path"]
        original_shard = shard.read_bytes()
        shard.write_bytes(original_shard[:-2])
        with self.assertRaises(bridge.BridgeError):
            bridge.V4Dataset.open(root, result["manifest_sha256"]).verify_all_shards()
        shard.write_bytes(original_shard)
        with self.assertRaises(bridge.BridgeError):
            bridge.V4Dataset.open(root, "0" * 64)

    def test_test_seal_tamper_rejected(self):
        dataset, result = self.build(self.standard_records(), name="seal")
        root = Path(dataset.root)
        seal = root / dataset.manifest["test_seal"]["path"]
        seal.write_bytes(seal.read_bytes() + b"\n")
        with self.assertRaises(bridge.BridgeError):
            bridge.V4Dataset.open(root, result["manifest_sha256"])

    def test_bounded_cache_evicts(self):
        records = [make_record(
            f"document {index} " + " ".join(f"w{index}x{part}" for part in range(30)),
            100 + index, group="train-a") for index in range(24)]
        dataset, _ = self.build(records, name="cache")
        seen = 0
        for _ in dataset.iter_blocks("train"):
            seen += 1
            stats = dataset.memory_accounting(1)["page_cache"]["block"]
            self.assertLessEqual(stats["pages"], bridge.PAGE_CACHE_PAGES)
            self.assertLessEqual(stats["bytes"], bridge.PAGE_CACHE_BYTES)
        self.assertGreater(seen, 10)
        dataset.integrity()

    def test_checkpoint_identity_and_schedule_cursor(self):
        dataset, _ = self.build(self.standard_records(), name="identity")
        schedule = dataset.schedule("train", 1, 42)
        state = schedule.state(1)
        schedule.validate_resume(state, 1)
        identity = v3.checkpoint_identity(
            dataset, schedule, phase="train", backend="cpu",
            dispatch="reference", precision="fp32", config_sha256="d" * 64,
            objective="splot-ntp", optimizer={"name": "muon"},
            order_sha256="e" * 64, order_count=1, history_sha256="f" * 64,
            history_count=1, rng_sha256="1" * 64, step=1)
        self.assertEqual(identity["schedule_cursor"]["blocks_consumed"], 1)
        with self.assertRaises((bridge.BridgeError, v3.StreamError)):
            v3.checkpoint_identity(
                dataset, schedule, phase="train", backend="cpu",
                dispatch="bad", precision="fp32", config_sha256="d" * 64,
                objective="splot-ntp", optimizer={"name": "muon"},
                order_sha256="e" * 64, order_count=1, history_sha256="f" * 64,
                history_count=1, rng_sha256="1" * 64, step=1)

    def test_unsafe_paths_and_missing_fields(self):
        records = self.standard_records()
        record = make_record("unique " * 20, 40)
        del record["provenance"]["family_keys"]
        with self.assertRaises(bridge.BridgeError):
            self.build([record], name="missing-family")
        with self.assertRaises(bridge.BridgeError):
            bridge._safe_rel("../escape")


if __name__ == "__main__":
    unittest.main()
