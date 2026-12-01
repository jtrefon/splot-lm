"""T0065 CPU-only MTP CLI tests. No torch, model, tokenizer or text."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from t0063_mtp import synthetic_run
from t0065_mtp_cli import (MTPInputError, run, token_digest, validate_input,
                           validate_pinned_observation)


def sample_input(**kw):
    expected = token_digest(synthetic_run("D0", [1, 2, 3], 12)["tokens"])
    data = {
        "schema": "splot.mtp.benchmark-input.v1",
        "task_id": "T0065", "checkpoint_sha256": "a" * 64,
        "tokenizer_sha256": "b" * 64, "manifest_sha256": "c" * 64,
        "stream_id": "heldout-stream-1", "backend": "mock",
        "checkpoint_state": "untrained_A0", "panel_domains": 9,
        "systems": ["D0", "D1", "D2"], "contexts": [128],
        "repetitions": 3, "warmup": 1, "committed_tokens": 12,
        "prompts": [{"prompt_sha256": "d" * 64, "prompt_bytes": 64,
                     "context": 128, "expected_output_sha256": expected}],
    }
    data.update(kw)
    return data


class InputTests(unittest.TestCase):
    def test_valid_input_and_mock_run(self):
        data = sample_input()
        validate_input(data)
        result = run(data)
        self.assertEqual(len(result["observations"]), 9)
        self.assertEqual(result["checkpoint_state"], "untrained_A0")
        self.assertEqual(result["claim_scope"], "synthetic_untrained")
        for obs in result["observations"]:
            validate_pinned_observation(obs, data)

    def test_rejects_raw_text_panel_and_backend_mismatch(self):
        for bad in ({"prompt": "secret text"}, {"panel_domains": 7},
                    {"checkpoint_state": "trained_A2"},
                    {"backend": "other"}, {"contexts": [256]},
                    {"repetitions": 2}):
            with self.assertRaises(Exception):
                validate_input(sample_input(**bad))

    def test_rejects_output_digest_mismatch(self):
        data = sample_input()
        result = run(data)
        bad = dict(result["observations"][0])
        bad["output_token_sha256"] = "0" * 64
        with self.assertRaises(Exception):
            validate_pinned_observation(bad, data)

    def test_rejects_wrong_claim_scope(self):
        data = sample_input()
        obs = run(data)["observations"][0]
        bad = dict(obs)
        bad["claim_scope"] = "trained_checkpoint"
        with self.assertRaises(Exception):
            validate_pinned_observation(bad, data)

    def test_cli_roundtrip(self):
        import t0065_mtp_cli
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "in.json"
            out = Path(tmp) / "out.json"
            inp.write_text(json.dumps(sample_input()))
            rc = t0065_mtp_cli.main(["--input", str(inp), "--out", str(out)])
            self.assertEqual(rc, 0)
            result = json.loads(out.read_text())
            self.assertEqual(result["schema"], "splot.mtp.benchmark-observations.v1")
            self.assertEqual(len(result["observations"]), 9)


if __name__ == "__main__":
    unittest.main()
