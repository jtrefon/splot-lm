"""T0099 byte-BPE16k tokenizer training, validation and roundtrip tests."""
import json
import tempfile
import unittest
from pathlib import Path

import t0099_tokenizer as tk


TEXTS = [
    "Zażółć gęślą jaźń. SPLOT uczy się na prawdziwym korpusie.",
    "The quick brown fox jumps over the lazy dog.\n\nSecond paragraph.",
    "Matematyka: 2 + 2 = 4; π ≈ 3.14159; ∑ x_i = 42.",
    "def f(x):\n    return x ** 2\n\nprint(f(3))",
    "Emoji and UTF-8: 😀 café naïve — 日本語.",
    "   leading and trailing whitespace\twith tabs\n",
    "a" * 400,
]


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = tk.train_bpe(TEXTS, max_merges=64)
        cls.bpe = tk.ByteBPE(cls.artifact)

    def test_pretokenize_lossless(self):
        for text in TEXTS:
            self.assertEqual("".join(tk.pretokenize(text)), text)

    def test_roundtrip_and_byte_lengths(self):
        report = tk.qualify(self.artifact, TEXTS)
        self.assertTrue(report["roundtrip"])
        self.assertTrue(report["no_control_tokens"])
        self.assertTrue(report["deterministic"])
        for text in TEXTS:
            ids, lengths = self.bpe.encode_with_lengths(text)
            self.assertEqual(sum(lengths), len(text.encode("utf-8")))
            self.assertTrue(all(token >= tk.BYTE_OFFSET for token in ids))
            self.assertEqual(self.bpe.decode(ids), text)

    def test_artifact_schema_and_rejection(self):
        tk.validate_artifact(self.artifact)
        broken = json.loads(json.dumps(self.artifact))
        broken["merges"].append([999999, 999999])
        broken["merge_count"] = len(broken["merges"])
        with self.assertRaises(tk.TokenizerError):
            tk.validate_artifact(broken)
        broken = json.loads(json.dumps(self.artifact))
        broken["vocab_size"] = 32768
        with self.assertRaises(tk.TokenizerError):
            tk.validate_artifact(broken)
        broken = json.loads(json.dumps(self.artifact))
        broken["special_tokens"]["8"] = "bad"
        with self.assertRaises(tk.TokenizerError):
            tk.validate_artifact(broken)

    def test_training_digest_is_order_independent(self):
        first = tk.train_bpe(TEXTS, max_merges=32)
        second = tk.train_bpe(list(reversed(TEXTS)), max_merges=32)
        self.assertEqual(first["training_digest"], second["training_digest"])
        self.assertEqual(first["merges"], second["merges"])

    def test_training_digest_changes_with_data(self):
        first = tk.train_bpe(TEXTS, max_merges=32)
        second = tk.train_bpe(TEXTS + ["a new document"], max_merges=32)
        self.assertNotEqual(first["training_digest"],
                            second["training_digest"])

    def test_save_and_load_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bpe.json"
            sha = tk.save_artifact(path, self.artifact)
            loaded, loaded_sha = tk.load_artifact(path)
            self.assertEqual(sha, loaded_sha)
            self.assertEqual(loaded["merges"], self.artifact["merges"])

    def test_long_chunk_is_bounded_and_lossless(self):
        text = "b" * 1000
        ids, lengths = self.bpe.encode_with_lengths(text)
        self.assertEqual(self.bpe.decode(ids), text)
        self.assertEqual(sum(lengths), len(text.encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
