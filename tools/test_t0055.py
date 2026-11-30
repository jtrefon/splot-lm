"""Contract tests for T0055 verified data, masks and shared initialization."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from splot import DenseConfig, RecurrentConfig, SPLOTLM
from t0055_data import (BOS, EOS, PAD, SEQUENCE, Window, _license_ok,
                        build_windows, encode_window, utf8_slice)
from t0055_runner import shared_digest


def record(**overrides):
    values = {
        "doc_id": "d1", "source_id": "wolne-lektury", "component_id": "comp:1",
        "group_id": "wl:author:prus", "license_id": "PD",
        "split": "train", "language": "pl", "domain": "literature",
        "attribution": "Bolesław Prus", "content_sha256": "a" * 64,
        "provenance": {
            "source_revision": "sha256:" + "b" * 64, "record_id": "lalka",
            "item_sha256": "c" * 64, "license_url": "https://example.org",
            "license_evidence_sha256": "d" * 64,
            "license_basis": "author death 1912; life+70",
            "territorial_basis": "Poland life+70", "author_death_year": 1912,
            "derivation": "original", "author": "Bolesław Prus",
        },
    }
    values.update(overrides)
    return values


class Utf8BoundaryTests(unittest.TestCase):
    def test_slice_never_splits_multibyte_character(self):
        data = "Zażółć gęślą jaźń. " * 100
        encoded = data.encode("utf-8")
        for start in (0, 1, 2, 3, 17):
            span = utf8_slice(encoded, start, 512)
            self.assertIsNotNone(span)
            begin, end = span
            encoded[begin:end].decode("utf-8")

    def test_window_size_is_common_and_repeatable(self):
        rows = [record(doc_id=f"d{i}", text=("Zażółć gęślą jaźń. " * 200))
                for i in range(20)]
        class Fake:
            def encode(self, text, add_special_tokens=False):
                return type("Enc", (), {"ids": [1] * min(100, len(text))})()
        first, first_report = build_windows(rows, {"fake": Fake()},
                                            train_windows=4, validation_windows=0)
        second, second_report = build_windows(rows, {"fake": Fake()},
                                              train_windows=4, validation_windows=0)
        self.assertEqual(first_report["window_sha256"] if "window_sha256" in first_report else
                         [(w.doc_id, w.offset) for w in first["train"]],
                         [(w.doc_id, w.offset) for w in second["train"]])
        self.assertTrue(all(w.raw_bytes <= 512 for w in first["train"]))


class MaskTests(unittest.TestCase):
    def test_bos_eos_padding_and_no_cross_document_carry(self):
        window = Window("d1", "pl|literature", "train", 0, 20,
                        "a" * 64, "Zażółć gęślą jaźń.")
        class Fake:
            def encode(self, text, add_special_tokens=False):
                return type("Enc", (), {"ids": [10, 11, 12]})()
        block = encode_window(window, Fake(), 7)
        self.assertEqual(block["input_ids"][:5], [BOS, 10, 11, 12, EOS])
        self.assertEqual(block["input_ids"][5:], [PAD] * (SEQUENCE - 5))
        self.assertEqual(block["document_ids"][:5], [7] * 5)
        self.assertEqual(block["document_ids"][5:], [-1] * (SEQUENCE - 5))
        self.assertEqual(block["position_ids"][5:], [0] * (SEQUENCE - 5))
        self.assertEqual(block["valid"][:5], [True] * 5)
        self.assertEqual(block["valid"][5:], [False] * (SEQUENCE - 5))
        labels = block["labels"][1]
        self.assertEqual(labels[:4], [10, 11, 12, EOS])
        self.assertEqual(labels[4:], [-100] * (SEQUENCE - 4))
        self.assertEqual(block["labels"][2], [-100] * SEQUENCE)


class EligibilityTests(unittest.TestCase):
    def test_pd_death_and_translation_are_fail_closed(self):
        self.assertEqual(_license_ok(record())[0], True)
        bad = record()
        bad["provenance"] = {**bad["provenance"], "author_death_year": 1960}
        self.assertFalse(_license_ok(bad)[0])
        bad = record()
        bad["provenance"] = {**bad["provenance"], "derivation": "translation"}
        self.assertFalse(_license_ok(bad)[0])

    def test_ambiguous_licence_is_rejected(self):
        for licence in ("Various open data", "CC-By", "CC-BY-SA-4.0",
                        "CC-BY-NC-4.0", "GFDL"):
            self.assertFalse(_license_ok(record(license_id=licence))[0], licence)


class SharedInitializationTests(unittest.TestCase):
    def test_embedding_does_not_change_shared_digest(self):
        dense = DenseConfig(vocab_size=64, width=32, layers=8, q_heads=2,
                            kv_heads=1, head_dim=8, intermediate=16)
        recurrence = RecurrentConfig(dense=dense, prelude=2, core=4, coda=2,
                                     max_loops=1, default_loops=1,
                                     gdn_algorithm="chunk64")
        model = SPLOTLM(recurrence, expert_intermediate=8)
        first = shared_digest(model)
        with torch.no_grad():
            model.embedding.weight.add_(1.0)
        self.assertEqual(first, shared_digest(model))
        with torch.no_grad():
            dict(model.named_parameters())["prelude.0.n1.weight"].add_(1.0)
        self.assertNotEqual(first, shared_digest(model))


if __name__ == "__main__":
    unittest.main(verbosity=2)
