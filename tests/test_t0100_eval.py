"""T0100 pairing, label, causality, resource and blocked-report tests."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import t0100_eval as ev
import t0100_study as study

VOCAB = 16384


class FakeStore:
    def __init__(self, documents):
        self.documents = documents

    def doc_tokens(self, doc_id):
        return self.documents[doc_id]["tokens"]

    def doc_bytes(self, doc_id):
        return self.documents[doc_id]["bytes"]


def make_document(seed, length=2048, language="en", family=None,
                  domain="prose", split="dev"):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(3, VOCAB, length, dtype=np.uint16)
    byte_lengths = rng.integers(1, 5, length, dtype=np.uint8)
    return {
        "doc_id": f"fake:{seed}:{language}:{family}",
        "family": family or f"family-{seed}",
        "split": split,
        "language": language,
        "domain": domain,
        "source": "fake",
        "tokens": tokens,
        "bytes": byte_lengths,
        "length": length,
    }


class DeadlineAndResourceTests(unittest.TestCase):
    def test_deadline_guard(self):
        with self.assertRaises(ev.StopWork):
            ev.check_deadline(100, now=101)
        self.assertGreater(ev.check_deadline(100, now=90), 0)

    def test_resource_gate_reasons(self):
        good = {"memory_level": 50, "child_rss_bytes": 1,
                "mps_driver_bytes": 1, "disk_free_bytes": 30 * 10**9,
                "swap_used_bytes": 1, "swap_baseline_bytes": 0}
        self.assertIsNone(ev.resource_failure(good))
        self.assertEqual(ev.resource_failure({**good, "memory_level": None}),
                         "missing_telemetry")
        self.assertEqual(ev.resource_failure({**good, "memory_level": 10}),
                         "memory_headroom")
        self.assertEqual(ev.resource_failure(
            {**good, "child_rss_bytes": 6 * 1024**3}), "rss_cap")
        self.assertEqual(ev.resource_failure(
            {**good, "mps_driver_bytes": 4 * 1024**3}), "mps_cap")
        self.assertEqual(ev.resource_failure(
            {**good, "disk_free_bytes": 10**9}), "disk")
        self.assertEqual(ev.resource_failure(
            {**good, "swap_used_bytes": 2 * 10**9,
             "swap_baseline_bytes": 0}), "swap_growth")

    def test_wrong_checkpoint_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "fake.pt"
            checkpoint.write_bytes(b"not a checkpoint")
            with self.assertRaises(ev.EvalError):
                ev.load_inputs(Path(directory) / "missing.json")
            pair = ev._checkpoint_pair(
                {"checkpoint_100m": checkpoint,
                 "checkpoint_147m": checkpoint},
                {"milestone_100m": {"sha256": "0" * 64, "bytes": 1},
                 "final_checkpoint": {"sha256": "0" * 64, "bytes": 1}})
            self.assertFalse(pair["100m"]["match"])


class PanelAndLabelTests(unittest.TestCase):
    def setUp(self):
        self.docs = {}
        for index in range(6):
            language = "en" if index < 3 else "pl"
            document = make_document(index, language=language,
                                     family=f"fam-{index}")
            self.docs[document["doc_id"]] = document
        self.store = FakeStore(self.docs)
        self.index = {"entries": [
            {key: value for key, value in document.items()
             if key not in ("tokens", "bytes")}
            | {"tokens": document["length"]}
            for document in self.docs.values()]}

    def test_panel_is_frozen_one_per_family_and_donor_is_next(self):
        panel, _ = ev.freeze_panel(self.index, self.store, max_families=3)
        self.assertEqual(panel["families"], {"en": 3, "pl": 3})
        self.assertEqual(panel["panel_count"], 6)
        records = panel["records"]
        en = [item for item in records if item["language"] == "en"]
        pl = [item for item in records if item["language"] == "pl"]
        self.assertEqual(len({item["family_digest"] for item in en}), 3)
        self.assertEqual(len({item["family_digest"] for item in pl}), 3)
        for group in (en, pl):
            for position, record in enumerate(group):
                self.assertEqual(
                    record["donor_family_digest"],
                    group[(position + 1) % len(group)]["family_digest"])
        self.assertEqual(len(panel["execution_order"]), 6 * 4 * 2)
        self.assertTrue(panel["descriptive_only"])

    def test_short_document_and_short_donor_are_rejected(self):
        entry = next(iter(self.docs.values()))
        short = make_document(99, length=2047)
        self.docs[short["doc_id"]] = short
        with self.assertRaises(ev.EvalError):
            ev.build_example(self.store, short, "A", entry)
        donor = make_document(100, length=1407)
        self.docs[donor["doc_id"]] = donor
        with self.assertRaises(ev.EvalError):
            ev.build_example(self.store, entry, "D", donor)

    def test_example_lengths_labels_and_bytes(self):
        entry = make_document(1)
        donor = make_document(2)
        self.docs[entry["doc_id"]] = entry
        self.docs[donor["doc_id"]] = donor
        for shape, length in (("A", 512), ("B", 640), ("C", 2048),
                              ("D", 2048)):
            example = ev.build_example(self.store, entry, shape, donor)
            self.assertEqual(len(example["input_ids"]), length)
            self.assertEqual(int(example["input_ids"][0]), ev.BOS)
            self.assertTrue(np.array_equal(
                example["target"],
                entry["tokens"][1920:2048]))
            self.assertEqual(int(example["target_bytes"].sum()),
                             int(entry["bytes"][1920:2048].sum()))
            self.assertTrue(np.array_equal(
                example["input_ids"][-127:], example["target"][:127]))
        # A label shift must break the frozen hash.
        original = ev.build_example(self.store, entry, "A", donor)
        shifted = make_document(1)
        shifted["tokens"] = shifted["tokens"].copy()
        shifted["tokens"][1920] = (int(shifted["tokens"][1920]) + 1) % VOCAB
        self.docs[shifted["doc_id"]] = shifted
        shifted_example = ev.build_example(self.store, shifted, "A", donor)
        self.assertNotEqual(shifted_example["label_sha256"],
                            original["label_sha256"])

    def test_shape_input_count_matches_reviewed_spec(self):
        self.assertEqual(ev.SHAPE_INPUTS, {"A": 512, "B": 640,
                                           "C": 2048, "D": 2048})


class StubOutput:
    def __init__(self, logits):
        self.logits = logits


class CausalModel:
    """Logits at position t depend only on inputs at positions <= t."""

    def __call__(self, ids, docs, positions, valid, *, loops=2,
                 readouts=(1, 2), offset2_depths=()):
        features = torch.cumsum(ids.float(), dim=1)
        logits = torch.zeros(1, ids.shape[1], VOCAB, device=ids.device)
        logits[0, :, 0] = features[0]
        return StubOutput({lane: logits for lane in readouts})


class LeakyModel(CausalModel):
    """Every position includes the final token: future leakage."""

    def __call__(self, ids, *args, **kwargs):
        output = super().__call__(ids, *args, **kwargs)
        for lane in output.logits:
            output.logits[lane] = output.logits[lane] + ids[0, -1].float()
        return output


class CheckTests(unittest.TestCase):
    def setUp(self):
        entry = make_document(1)
        donor = make_document(2)
        self.store = FakeStore({entry["doc_id"]: entry,
                                donor["doc_id"]: donor})
        self.example = ev.build_example(self.store, entry, "A", donor)

    def test_causality_passes_for_causal_model(self):
        report = ev.causality_check(CausalModel(), self.example, "cpu")
        self.assertTrue(report["pass"])
        self.assertEqual(report["max_abs_logit_diff"]["1"], 0.0)

    def test_causality_fails_for_leaky_model(self):
        report = ev.causality_check(LeakyModel(), self.example, "cpu")
        self.assertFalse(report["pass"])

    def test_depth_parity_and_nll_oracle(self):
        class ParityModel(CausalModel):
            def __call__(self, ids, docs, positions, valid, *, loops=2,
                         readouts=(1, 2), offset2_depths=()):
                logits = torch.zeros(1, ids.shape[1], VOCAB)
                logits[0, :, 0] = torch.cumsum(ids.float(), dim=1)[0]
                return StubOutput({1: logits,
                                   2: logits * 2})

            def standalone(self, ids, loops):
                logits = torch.zeros(1, ids.shape[1], VOCAB)
                logits[0, :, 0] = torch.cumsum(ids.float(), dim=1)[0]
                return StubOutput({loops: logits * loops})

        model = ParityModel()
        original = ev.standalone_forward

        def fake_standalone(model, tensors, loops):
            return model.standalone(tensors[0], loops)

        ev.standalone_forward = fake_standalone
        try:
            parity = ev.parity_check(model, self.example, "cpu")
            oracle = ev.nll_oracle_check(model, self.example, "cpu")
        finally:
            ev.standalone_forward = original
        self.assertTrue(parity["pass"])
        self.assertTrue(oracle["pass"])
        self.assertLessEqual(oracle["max_abs_nll_delta"], 1e-5)


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_uses_whole_families(self):
        families = [{"delta": [float(index)], "bytes": 100 + index}
                    for index in range(8)]
        first = ev.bootstrap_paired(families, reps=500, seed=42)
        second = ev.bootstrap_paired(families, reps=500, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(first["seed"], 42)
        self.assertLessEqual(first["low"], first["high"])
        self.assertAlmostEqual(
            first["point"],
            sum(item["delta"][0] for item in families)
            / (math.log(2) * sum(item["bytes"] for item in families)))

    def test_pooled_bootstrap_resamples_languages_independently(self):
        per_language = {
            "en": [{"delta": [-0.1], "bytes": 100},
                   {"delta": [-0.2], "bytes": 100}],
            "pl": [{"delta": [-0.3], "bytes": 100},
                   {"delta": [-0.4], "bytes": 100}],
        }
        report = ev.bootstrap_pooled(per_language, reps=200, seed=42)
        self.assertEqual(report["families"], 4)
        self.assertLess(report["high"], 0)


class BlockedAssemblyTests(unittest.TestCase):
    def test_missing_worker_output_is_truthfully_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / "work"
            work.mkdir()
            (work / "run.json").write_text(json.dumps({
                "started_utc": "2026-01-01T00:00:00Z",
                "deadline_utc": "2026-01-01T01:00:00Z",
                "source_commit": "a" * 40, "task_commit": "a" * 40}))
            (work / "stop.json").write_text(json.dumps({
                "status": "blocked", "reason": "deadline"}))
            out = Path(directory) / "evidence"
            report = study.assemble(
                work, out, source_commit="a" * 40, task_commit="a" * 40,
                run_tests=False)
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["checks"]["identity"]["status"],
                             "blocked")
            self.assertEqual(result["checks"]["paired_quality"]["status"],
                             "blocked")
            self.assertNotEqual(result["checks"]["resource_safety"]["status"],
                                "passed")


if __name__ == "__main__":
    unittest.main()
