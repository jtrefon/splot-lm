"""Stdlib tests for the standalone stream-v1 training adapter."""
import copy
import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import pilot_stream as stream
import pilot_stream_corpus as corpus
import pilot_stream_producer as producer
import pilot_stream_training as adapter_mod
from test_pilot_stream import make_spec


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build_artifact(root, table):
    forward, _ = corpus.byte_level_mapping()
    vocab = {}
    added = []
    for token_id, name in enumerate(corpus.SPECIAL_TOKENS):
        added.append({"id": token_id, "content": name, "special": True})
    for token_id, raw in enumerate(table):
        if token_id < 8:
            continue
        token = "".join(forward[byte] for byte in raw)
        if token in vocab:
            raise AssertionError("duplicate artifact token")
        vocab[token] = token_id
    path = Path(root) / "tokenizer.json"
    path.write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab},
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": added}), encoding="utf-8")
    return path


def oracle_labels(block, sequence):
    input_ids = block["input_ids"]
    document_ids = block["document_ids"]
    valid = block["valid"]
    control = block["control_mask"]
    valid_n = sum(valid)
    labels = {1: [stream.IGNORE] * sequence, 2: [stream.IGNORE] * sequence}
    start = 0
    while start < valid_n:
        end = start + 1
        while end < valid_n and document_ids[end] == document_ids[start]:
            end += 1
        for offset in (1, 2):
            for index in range(start, end):
                if index + offset < end:
                    labels[offset][index] = input_ids[index + offset]
        start = end
    expected_control = [True] * sequence
    start = 0
    while start < valid_n:
        end = start + 1
        while end < valid_n and document_ids[end] == document_ids[start]:
            end += 1
        for index in range(start, end):
            expected_control[index] = index in (start, end - 1)
        start = end
    return labels, expected_control


class StreamTrainingAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="splot-t0038-")
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "dataset"
        self.summary = producer.write_dataset(make_spec(), self.dataset)
        self.manifest = self.summary["manifest_sha256"]
        self.adapter = adapter_mod.StreamTrainingAdapter.open(
            self.dataset, self.manifest)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identity_and_bounded_materialization(self):
        identity = self.adapter.identity
        self.assertEqual(identity.dataset_manifest_sha256, self.manifest)
        self.assertEqual(identity.train_blocks, 2)
        self.assertEqual(identity.validation_blocks, 1)
        self.assertEqual(identity.test_blocks, 1)
        self.assertEqual(identity.sequence_length, 12)
        self.assertEqual(identity.vocab_size, 264)
        self.assertTrue(identity.counts_json)
        self.assertEqual(self.adapter.split_summary("train")["valid_tokens"], 15)
        self.assertEqual(self.adapter.block_count("validation"), 1)
        memory = self.adapter.memory_accounting(batch_size=2)
        self.assertFalse(memory["full_block_materialization"])
        self.assertEqual(memory["index_entries"], 3)
        self.assertEqual(memory["resident_blocks"], 2)
        seen = [(index, block["input_ids"][:2])
                for index, block in self.adapter.iter_blocks("train", shuffle=False)]
        self.assertEqual([index for index, _ in seen], [0, 1])

    def test_artifact_binding_and_invalid_artifact(self):
        table = tuple([b""] * 8 + [bytes([value]) for value in range(256)])
        artifact = build_artifact(self.root, table)
        artifact_sha = sha(artifact.read_bytes())
        binding = adapter_mod.bind_tokenizer_artifact(
            artifact, self.dataset,
            {"vocab_size": 264,
             "tokenizer_sha256": self.adapter.identity.tokenizer_sha256},
            expected_artifact_sha256=artifact_sha, require_expected_hash=True,
            require_bytelevel=True)
        self.assertTrue(binding.matches_dataset)
        self.assertEqual(binding.vocab_size, 264)
        opened = adapter_mod.StreamTrainingAdapter.open(
            self.dataset, self.manifest, tokenizer_artifact=artifact,
            expected_vocab=264, expected_artifact_sha256=artifact_sha,
            require_artifact_hash=True, require_bytelevel=True)
        self.assertTrue(opened.identity.tokenizer_binding.matches_dataset)
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.StreamTrainingAdapter.open(
                self.dataset, self.manifest, expected_vocab=999)
        bad = json.loads(artifact.read_text(encoding="utf-8"))
        bad["model"]["vocab"].pop(next(iter(bad["model"]["vocab"])))
        artifact.write_text(json.dumps(bad), encoding="utf-8")
        bad_sha = sha(artifact.read_bytes())
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.StreamTrainingAdapter.open(
                self.dataset, self.manifest, tokenizer_artifact=artifact,
                expected_artifact_sha256=bad_sha, require_artifact_hash=True,
                require_bytelevel=True)

    def test_labels_masks_and_document_isolation(self):
        checked = 0
        for split in ("train", "validation"):
            for _, block in self.adapter.iter_blocks(split, shuffle=False):
                labels, control = oracle_labels(block, self.adapter.identity.sequence_length)
                self.assertEqual(block["control_mask"], control)
                for offset in (1, 2):
                    self.assertEqual(block["labels"][offset], labels[offset])
                checked += 1
        self.assertEqual(checked, 3)

    def test_epoch_order_batches_and_resume(self):
        order0 = self.adapter.block_order("train", epoch=0, seed=42)
        self.assertEqual(order0, self.adapter.block_order("train", epoch=0, seed=42))
        self.assertEqual(set(order0), set(range(2)))
        self.adapter.refs["train"] = tuple(self.adapter.refs["train"][0:1] * 4)
        self.adapter.refs["train"] = tuple(
            adapter_mod.BlockRef(ref.shard, ref.offset, ref.length, ref.sha256)
            for ref in self.adapter.refs["train"])
        order_a = self.adapter.block_order("train", epoch=0, seed=0)
        order_b = self.adapter.block_order("train", epoch=0, seed=1)
        self.assertEqual(set(order_a), set(range(4)))
        self.assertNotEqual(order_a, order_b)
        first = self.adapter.batch_indices("train", 2, 0, 7)
        second = self.adapter.batch_indices("train", 2, 1, 7)
        self.assertEqual(set(first) | set(second), set(range(4)))
        state = self.adapter.resume_state("train", 2, 0, 7)
        self.adapter.validate_resume(state, "train", 2, 7)
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.validate_resume(state, "train", 2, 8)
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.resume_state("train", 2, -1, 7)
        self.assertEqual(len(list(self.adapter.iter_steps("train", 2, start_step=1, seed=7))), 1)

    def test_hardening_artifact_size_hash_special_and_bytelevel(self):
        table = tuple([b""] * 8 + [bytes([value]) for value in range(256)])
        artifact = build_artifact(self.root, table)
        artifact_sha = sha(artifact.read_bytes())
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.StreamTrainingAdapter.open(
                self.dataset, self.manifest, tokenizer_artifact=artifact,
                require_artifact_hash=True, require_bytelevel=True)
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.StreamTrainingAdapter.open(
                self.dataset, self.manifest, tokenizer_artifact=artifact,
                expected_artifact_sha256="0" * 64, require_artifact_hash=True,
                require_bytelevel=True)
        no_bytelevel = json.loads(artifact.read_text(encoding="utf-8"))
        no_bytelevel.pop("pre_tokenizer")
        artifact.write_text(json.dumps(no_bytelevel), encoding="utf-8")
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.StreamTrainingAdapter.open(
                self.dataset, self.manifest, tokenizer_artifact=artifact,
                expected_artifact_sha256=sha(artifact.read_bytes()),
                require_artifact_hash=True, require_bytelevel=True)
        oversized = self.root / "oversized.json"
        oversized.write_bytes(b" " * (adapter_mod.MAX_ARTIFACT_BYTES + 1))
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.bind_tokenizer_artifact(
                oversized, self.dataset,
                {"vocab_size": 264,
                 "tokenizer_sha256": self.adapter.identity.tokenizer_sha256})
        wrong_special = self.root / "wrong-special.json"
        # Build a fresh artifact and corrupt the <bos> ID/content mapping.
        fresh = build_artifact(self.root, table)
        payload = json.loads(fresh.read_text(encoding="utf-8"))
        for item in payload["added_tokens"]:
            if item["content"] == "<bos>":
                item["content"] = "<not-bos>"
        wrong_special.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.bind_tokenizer_artifact(
                wrong_special, self.dataset,
                {"vocab_size": 264,
                 "tokenizer_sha256": self.adapter.identity.tokenizer_sha256},
                expected_artifact_sha256=sha(wrong_special.read_bytes()),
                require_expected_hash=True, require_bytelevel=True)
    def test_block_digest_detects_canonical_valid_replacement(self):
        path = self.dataset / "train-000.jsonl"
        second = (self.dataset / "train-001.jsonl").read_bytes()
        first = path.read_bytes()
        ref = adapter_mod.BlockRef("train-000.jsonl", 0, len(second), sha(first))
        path.write_bytes(second + first[len(second):])
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod._read_block(self.dataset, ref, 12, 264)

    def test_missing_artifact_and_shard_hash_pin(self):
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod.StreamTrainingAdapter.open(
                self.dataset, self.manifest, require_artifact_hash=True)
        shard = json.loads((self.dataset / "manifest.json").read_text())["shards"][0]
        bad = dict(shard, sha256="0" * 64)
        with self.assertRaises(adapter_mod.AdapterError):
            adapter_mod._index_blocks(self.dataset, [bad], "train")

    def test_cross_epoch_order(self):
        base = self.adapter.refs["train"][0]
        self.adapter.refs["train"] = tuple(
            adapter_mod.BlockRef(base.shard, base.offset, base.length, base.sha256)
            for _ in range(4))
        first = self.adapter.block_order("train", epoch=0, seed=11)
        second = self.adapter.block_order("train", epoch=1, seed=11)
        self.assertEqual(set(first), set(range(4)))
        self.assertEqual(set(second), set(range(4)))
        self.assertNotEqual(first, second)

    def test_batch_resume_types_and_caps(self):
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.batch_indices("train", 65, 0, 7)
        with self.assertRaises(adapter_mod.AdapterError):
            list(self.adapter.iter_batches("train", 0))
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.memory_accounting(65)
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.resume_state("train", 1, 0, "seed")
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.validate_resume(None, "train", 1, 7)
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.resume_state("test", 1, 0, 7)

    def test_targets_lockstep_bpb_and_test_exclusion(self):
        targets = list(self.adapter.iter_targets("validation"))
        self.assertEqual(len(targets), 4)
        summary = self.adapter.verify_targets("validation", iter(targets))
        self.assertEqual(summary["verified_targets"], 4)
        self.assertEqual(summary["content"], 3)
        self.assertEqual(summary["eos"], 1)
        for target in targets:
            target["nll"] = 0.5
        result = self.adapter.aggregate_bpb("validation", iter(targets))
        self.assertEqual(result["content_labels"], 3)
        self.assertEqual(result["content_bytes"], 3)
        self.assertEqual(result["eos_labels"], 1)
        self.assertAlmostEqual(result["content_bpb"],
                               1.5 / (math.log(2) * 3))
        byte_summary = self.adapter.target_summary("validation")
        json.dumps(byte_summary)
        self.assertEqual(byte_summary["totals"]["content_bytes"], 3)
        self.assertEqual(byte_summary["totals"]["eos_labels"], 1)
        with self.assertRaises(adapter_mod.AdapterError):
            list(self.adapter.iter_targets("test"))
        with self.assertRaises(adapter_mod.AdapterError):
            list(self.adapter.iter_blocks("test"))
        audit = self.adapter.test_audit()
        self.assertEqual(audit["test_blocks_audited"], 1)
        self.assertFalse(audit["test_blocks_exposed"])

    def test_target_tamper_and_invalid_nll(self):
        targets = list(self.adapter.iter_targets("validation"))
        forged = copy.deepcopy(targets)
        forged[0]["byte_length"] = 9
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.verify_targets("validation", forged)
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.verify_targets("validation", targets[:-1])
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.verify_targets("validation", targets + [targets[-1]])
        for target in targets:
            target["nll"] = 0.5
        for nll in (-0.1, float("nan"), float("inf"), True):
            bad = copy.deepcopy(targets)
            bad[0]["nll"] = nll
            with self.assertRaises(adapter_mod.AdapterError):
                self.adapter.aggregate_bpb("validation", bad)
        bad_kind = copy.deepcopy(targets)
        bad_kind[0]["kind"] = "bogus"
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.aggregate_bpb("validation", bad_kind)

    def test_truncation_tamper_and_unknown_split(self):
        truncated = self.root / "truncated"
        shutil.copytree(self.dataset, truncated)
        shard = truncated / "train-000.jsonl"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaises((stream.StreamError, adapter_mod.AdapterError)):
            adapter_mod.StreamTrainingAdapter.open(truncated, self.manifest)
        tampered = self.root / "tampered"
        shutil.copytree(self.dataset, tampered)
        manifest = json.loads((tampered / "manifest.json").read_text())
        manifest["logical_sha256"] = "0" * 64
        raw = stream._canonical(manifest)
        (tampered / "manifest.json").write_bytes(raw)
        with self.assertRaises((stream.StreamError, adapter_mod.AdapterError)):
            adapter_mod.StreamTrainingAdapter.open(tampered, sha(raw))
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.block_order("dev")
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.split_summary("test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
