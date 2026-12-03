"""Synthetic v4 fixture test for the independent T0089 stream reader."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0089_common as common


def canonical(value):
    return common.canonical(value)


def write_json(path, value):
    path.write_bytes(canonical(value))


def build_fixture(root):
    vocab = 8192
    table = []
    for index in range(vocab):
        if index < 8:
            table.append(b"")
        elif index == 8:
            table.append(b"A")
        elif index == 9:
            table.append("\u0105".encode("utf-8"))
        elif index == 10:
            table.append(b"B")
        elif index == 11:
            table.append(b"\n")
        elif index == 12:
            table.append(b" ")
        else:
            table.append(b"x")
    token_doc = {
        "schema": "splot-token-bytes-v1",
        "version": 1,
        "vocab_size": vocab,
        "special_ids": {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3},
        "token_bytes": [value.hex() for value in table],
    }
    token_raw = canonical(token_doc)
    (root / "token-bytes.json").write_bytes(token_raw)
    shard_tokens = [8, 9, 10, 11, 12]
    shard_raw = struct.pack("<" + "H" * len(shard_tokens), *shard_tokens)
    (root / "tokens-train.bin").write_bytes(shard_raw)

    def segment(offset, count, ordinal):
        ids = shard_tokens[offset:offset + count]
        content = b"".join(table[token] for token in ids)
        return {
            "segment_id": "seg-%d" % offset,
            "ordinal": ordinal,
            "shard": "tokens-train.bin",
            "offset": offset,
            "count": count,
            "content_sha256": hashlib.sha256(content).hexdigest(),
            "text_bytes": len(content),
            "native_id": "fixture-%d" % offset,
            "domain": "general",
            "language": "en",
        }

    block0 = {
        "block_id": 0,
        "split": "train",
        "content_tokens": 3,
        "valid_tokens": 5,
        "ntp_labels": 4,
        "group_id": "fixture:train",
        "source_id": "fixture",
        "domain": "general",
        "language": "en",
        "domains": ["general"],
        "languages": ["en"],
        "documents": [segment(0, 3, 0)],
    }
    block1 = {
        "block_id": 1,
        "split": "validation",
        "content_tokens": 3,
        "valid_tokens": 7,
        "ntp_labels": 5,
        "group_id": "fixture:validation",
        "source_id": "fixture",
        "domain": "general",
        "language": "en",
        "domains": ["general"],
        "languages": ["en"],
        "documents": [segment(0, 1, 0), segment(1, 2, 1)],
    }
    (root / "blocks").mkdir()
    page0 = root / "blocks" / "blocks-00000.jsonl"
    page1 = root / "blocks" / "blocks-00001.jsonl"
    page0.write_bytes(canonical(block0) + b"\n")
    page1.write_bytes(canonical(block1) + b"\n")

    seal = {
        "schema": "splot-test-seal-v1",
        "version": 1,
        "shards": [],
        "block_pages": [],
        "document_pages": [],
        "shard_bytes_sha256": hashlib.sha256(b"[]").hexdigest(),
        "block_pages_sha256": hashlib.sha256(b"[]").hexdigest(),
        "document_pages_sha256": hashlib.sha256(b"[]").hexdigest(),
        "test_blocks": 0,
        "test_content_tokens": 0,
        "test_valid_tokens": 0,
        "test_ntp_labels": 0,
        "test_content_target_bytes": 0,
    }
    (root / "sealed").mkdir()
    seal_raw = canonical(seal)
    (root / "sealed" / "test-seal.json").write_bytes(seal_raw)

    registry = {
        "schema": "splot-bridge-registry-v1",
        "version": 1,
        "sources": [{
            "source_id": "fixture",
            "source_family": "fixture",
            "source_url": "https://example.invalid/fixture",
            "allowed_languages": ["en"],
            "allowed_domains": ["general"],
            "pins": [{
                "license_id": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_version": "4.0",
                "license_evidence_sha256": "0" * 64,
                "attribution": "authored synthetic fixture",
                "item_url_prefix": "https://",
                "revision": "sha256:" + "0" * 64,
                "allowed_derivations": ["original"],
            }],
        }],
    }
    registry_raw = canonical(registry)
    (root / "registry.json").write_bytes(registry_raw)

    groups = [
        {"group_id": "fixture:train", "split": "train", "source_id": "fixture",
         "weight": 3.0, "first_block_id": 0, "block_count": 1,
         "content_tokens": 3, "ntp_labels": 4, "documents": 1},
        {"group_id": "fixture:validation", "split": "validation",
         "source_id": "fixture", "weight": 3.0, "first_block_id": 1,
         "block_count": 1, "content_tokens": 3, "ntp_labels": 5,
         "documents": 2},
    ]
    counts = {
        "blocks": 2, "content_tokens": 6, "valid_tokens": 12,
        "ntp_labels": 9, "documents": 3, "content_target_bytes": 8,
        "by_split": {
            "train": {"blocks": 1, "content_tokens": 3, "valid_tokens": 5,
                      "ntp_labels": 4, "content_target_bytes": 4},
            "validation": {"blocks": 1, "content_tokens": 3, "valid_tokens": 7,
                           "ntp_labels": 5, "content_target_bytes": 4},
            "test": {"blocks": 0, "content_tokens": 0, "valid_tokens": 0,
                     "ntp_labels": 0, "content_target_bytes": 0},
        },
        "by_domain": {"general": {"blocks": 2, "content_tokens": 6,
                                  "ntp_labels": 9, "content_target_bytes": 8}},
        "by_language": {"en": {"blocks": 2, "content_tokens": 6,
                               "ntp_labels": 9, "content_target_bytes": 8}},
        "by_source": {"fixture": {"blocks": 2, "content_tokens": 6,
                                  "ntp_labels": 9, "content_target_bytes": 8}},
    }
    manifest = {
        "format": common.FORMAT,
        "version": common.VERSION,
        "corpus_id": "fixture-v1",
        "sequence_length": common.SEQUENCE_LENGTH,
        "vocab_size": vocab,
        "token_dtype": "uint16",
        "tokenizer_artifact_sha256": hashlib.sha256(b"tokenizer").hexdigest(),
        "tokenizer_sha256": hashlib.sha256(b"tokenizer").hexdigest(),
        "token_bytes_sha256": hashlib.sha256(token_raw).hexdigest(),
        "token_bytes_bytes": len(token_raw),
        "registry_sha256": hashlib.sha256(registry_raw).hexdigest(),
        "registry_bytes": len(registry_raw),
        "sources_sha256": "0" * 64,
        "shards": [{"split": "train", "path": "tokens-train.bin",
                    "bytes": len(shard_raw), "tokens": len(shard_tokens),
                    "sha256": hashlib.sha256(shard_raw).hexdigest()}],
        "block_pages": [
            {"path": "blocks/blocks-00000.jsonl", "sha256":
             hashlib.sha256(page0.read_bytes()).hexdigest(),
             "bytes": page0.stat().st_size, "count": 1, "first": 0,
             "last": 0, "split": "train"},
            {"path": "blocks/blocks-00001.jsonl", "sha256":
             hashlib.sha256(page1.read_bytes()).hexdigest(),
             "bytes": page1.stat().st_size, "count": 1, "first": 1,
             "last": 1, "split": "validation"},
        ],
        "document_pages": [],
        "groups": groups,
        "sampling_weights": {"fixture:train": 3.0,
                             "fixture:validation": 3.0},
        "counts": counts,
        "admission": {},
        "test_seal": {"path": "sealed/test-seal.json", "bytes": len(seal_raw),
                      "sha256": hashlib.sha256(seal_raw).hexdigest(),
                      "blocks": 0, "content_tokens": 0, "valid_tokens": 0,
                      "ntp_labels": 0, "content_target_bytes": 0},
        "test_blocks_exposed": False,
        "test_targets_exposed": False,
        "label_semantics": common.LABEL_SEMANTICS,
        "schedule_version": 2,
    }
    manifest_raw = canonical(manifest)
    (root / "manifest.json").write_bytes(manifest_raw)
    return hashlib.sha256(manifest_raw).hexdigest()


class StreamTests(unittest.TestCase):
    def test_independent_labels_masks_bytes_and_shift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_sha = build_fixture(root)
            stream = common.IndependentStream.open(root, manifest_sha)
            self.assertEqual(stream.block_ids("train"), [0])
            self.assertEqual(stream.block_ids("validation"), [1])
            self.assertTrue(all(row["match"]
                                for row in stream.verify_shard_hashes().values()))
            block = stream.read_block(1)
            self.assertEqual(block["input_ids"][:7], [1, 8, 2, 1, 9, 10, 2])
            self.assertEqual(block["labels"][1][:7], [8, 2, -100, 9, 10, 2, -100])
            self.assertEqual(block["content_mask"][1][:7],
                             [True, False, False, True, True, False, False])
            self.assertEqual(block["eos_mask"][1][:7],
                             [False, True, False, False, False, True, False])
            self.assertEqual(block["target_bytes"][1][:7], [1, 0, 0, 2, 1, 0, 0])
            self.assertEqual(sum(block["target_bytes"][1][index]
                                 for index, selected in
                                 enumerate(block["content_mask"][1]) if selected), 4)
            self.assertEqual(block["target_bytes"][2][:7], [0, 0, 2, 1, 0, 0, 0])
            self.assertEqual(block["meta"]["content_tokens"], 3)
            self.assertEqual(block["meta"]["ntp_labels"], 5)
            self.assertEqual(block["meta"]["valid_tokens"], 7)
            self.assertEqual(block["documents"], 2)
            self.assertFalse(stream.manifest["test_blocks_exposed"])


if __name__ == "__main__":
    unittest.main()
