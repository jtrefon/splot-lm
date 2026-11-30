"""CPU regression tests for T0052 hardened training/checkpoint semantics."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import pretraining_stream_v3 as stream
import t0052_pretraining as train


def make_table():
    table = [b""] * stream.VOCAB_SIZE
    for index, name in stream.SPECIAL_IDS.items():
        table[index] = name.encode("ascii")
    for value in range(256):
        table[8 + value] = bytes([value])
    return table


def item(text, index):
    raw = text.encode("utf-8")
    return {"segment_id": f"seg-{index}", "native_id": f"native-{index}",
            "domain": "systems", "language": "en",
            "token_ids": [8 + value for value in raw],
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "text_bytes": len(raw)}


def record(index, text, split, group):
    return {"schema": stream.DOC_SCHEMA, "doc_id": f"{index:064x}",
            "family_id": f"family-{index}", "source_id": "source",
            "group_id": group, "split": split, "items": [item(text, index)]}


def config():
    return {
        "model_family": "splot",
        "dense": {"width": 32, "layers": 8, "q_heads": 2, "kv_heads": 1,
                  "head_dim": 8, "intermediate": 32, "vocab_size": 16384,
                  "eps": 1e-5, "init_std": 0.02, "rope_theta": 1_000_000},
        "expert_intermediate": 16,
        "recurrence": {"prelude": 2, "core": 4, "coda": 2,
                       "default_loops": 2, "max_loops": 4,
                       "depth_embedding": False, "gdn_algorithm": "chunk64",
                       "injection": "none", "injection_strength": 0.1,
                       "residual_scale": "unscaled"},
        "training": {"mode": "A0", "loops": 2, "depth_weight": 0.0,
                     "offset_weight": 0.0, "balance_weight": 0.01,
                     "batch_size": 1, "checkpoint_interval": 1,
                     "data": "pretraining-stream-v3", "lr": 0.003,
                     "precision": "fp32", "seed": 42,
                     "sequence_length": 512, "weight_decay": 0.0,
                     "optimizer": {"name": "muon",
                                   "muon": {"lr": 0.003, "momentum": 0.95,
                                            "nesterov": True, "ns_steps": 5,
                                            "ns_coefficients": [3.4445, -4.775,
                                                                2.0315],
                                            "eps": 1e-7,
                                            "adjust_lr_fn": "match_rms_adamw",
                                            "weight_decay": 0.0},
                                   "adamw": {"lr": 0.003, "betas": [0.9, 0.999],
                                             "eps": 1e-8, "weight_decay": 0.0}}},
    }


class TrainingFixture(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="splot-t0052-test-"))
        table = make_table()
        records = []
        for index in range(10):
            split = "train" if index < 8 else "validation"
            group = "train-a" if split == "train" else "validation-a"
            records.append(record(index, f"document {index} " + "alpha beta " * 40,
                                  split, group))
        records.append(record(99, "test document " + "delta " * 20,
                              "test", "test-a"))
        sources = [{"source_id": "source", "attribution": "fixture",
                    "license_id": "test", "revision": "r1",
                    "source_url": "https://example.invalid/source",
                    "license_evidence_sha256": "a" * 64,
                    "allowed_domains": ["systems"],
                    "allowed_languages": ["en"]}]
        weights = {"train-a": 1.0, "validation-a": 1.0, "test-a": 1.0}
        self.root = self.temp / "stream"
        result = stream.build_stream(
            records, self.root, corpus_id="fixture", sources=sources,
            sampling_weights=weights, token_table=table,
            tokenizer_artifact_sha256="b" * 64,
            block_page_size=4, document_page_size=4)
        self.manifest = result["manifest_sha256"]
        self.dataset = stream.V3Dataset.open(self.root, self.manifest)

    def tearDown(self):
        self.dataset.close()
        shutil.rmtree(self.temp, ignore_errors=True)

    def train(self, out, steps, *, resume=False, cfg=None):
        return train.train_run(cfg or config(), self.dataset, out=out,
                               batch_size=1, steps=steps, device="cpu",
                               checkpoint_interval=1, dispatch="grouped",
                               resume=resume, validation_limit=2)

    def test_exact_checkpoint_resume_and_atomic_file(self):
        base = self.temp / "runs"
        self.train(base / "resume", 2)
        resumed = self.train(base / "resume", 4, resume=True)
        full = self.train(base / "full", 4)
        self.assertEqual(resumed["final_model_digest"],
                         full["final_model_digest"])
        self.assertEqual(resumed["final_optimizer_digest"],
                         full["final_optimizer_digest"])
        self.assertEqual(resumed["order_sha256"], full["order_sha256"])
        self.assertEqual(resumed["cumulative_totals"],
                         full["cumulative_totals"])
        self.assertTrue((base / "resume" / "checkpoint.pt").is_file())
        self.assertFalse((base / "resume" / "checkpoint.pt.tmp").exists())

    def test_changed_config_resume_rejected(self):
        out = self.temp / "changed"
        self.train(out, 2)
        changed = config()
        changed["training"]["lr"] = 0.002
        with self.assertRaises(train.QualificationError):
            self.train(out, 3, resume=True, cfg=changed)

    def test_mutated_history_resume_rejected(self):
        out = self.temp / "history"
        self.train(out, 2)
        path = out / "history.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["ntp_labels"] += 1
        path.write_text("".join(json.dumps(row, sort_keys=True,
                                           separators=(",", ":")) + "\n"
                                for row in rows))
        with self.assertRaises(train.QualificationError):
            self.train(out, 3, resume=True)

    def test_mutated_order_resume_rejected(self):
        out = self.temp / "order"
        self.train(out, 2)
        path = out / "order.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["block_ids"] = [0]
        path.write_text("".join(json.dumps(row, sort_keys=True,
                                           separators=(",", ":")) + "\n"
                                for row in rows))
        with self.assertRaises(train.QualificationError):
            self.train(out, 3, resume=True)

    def test_dispatch_modes_fail_closed(self):
        import os
        os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "1"
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
        try:
            with self.assertRaises(train.QualificationError):
                train.dispatch_mode()
        finally:
            os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)
            os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)


if __name__ == "__main__":
    unittest.main()
