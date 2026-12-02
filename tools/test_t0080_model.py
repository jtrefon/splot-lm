"""T0080 actual SPLOT candidate tests: packed masks, cache, A2 and resume."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from splot.mtp import training_objective
from splot.speculative import ModelRunner, generate
from splot.stable_delta_lm import StableDeltaLM, StableDeltaMixer
from t0080_common import (TINY_CONFIG, build_stable, make_batch,
                          train_step)


def _make_inputs(batch=2, length=12, vocab=64):
    generator = torch.Generator().manual_seed(19)
    input_ids = torch.randint(8, vocab, (batch, length),
                              generator=generator)
    document_ids = torch.zeros((batch, length), dtype=torch.long)
    split = length // 2
    document_ids[:, split:] = 1
    position_ids = torch.cat((torch.arange(split),
                              torch.arange(length - split))).unsqueeze(0)
    position_ids = position_ids.repeat(batch, 1)
    valid = torch.ones((batch, length), dtype=torch.bool)
    labels = {
        1: torch.roll(input_ids, -1, dims=1),
        2: torch.roll(input_ids, -2, dims=1),
    }
    labels[1][:, -1] = -100
    labels[2][:, -1:] = -100
    return input_ids, document_ids, position_ids, valid, labels


class StableModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_stable(seed=3, algorithm="scan")
        cls.model.eval()
        (cls.inputs) = _make_inputs()

    def test_packed_documents_match_isolated_rows(self):
        input_ids, document_ids, positions, valid, _ = self.inputs
        with torch.no_grad():
            packed = self.model(input_ids, document_ids, positions, valid,
                                loops=2, readouts=(2,), offset2_depths=(2,))
            for row in range(input_ids.shape[0]):
                isolated = self.model(
                    input_ids[row:row + 1], document_ids[row:row + 1],
                    positions[row:row + 1], valid[row:row + 1],
                    loops=2, readouts=(2,), offset2_depths=(2,))
                self.assertTrue(torch.allclose(
                    packed.logits[2][row], isolated.logits[2][0],
                    atol=1e-6, rtol=1e-5))
                self.assertTrue(torch.allclose(
                    packed.offset2[2][row], isolated.offset2[2][0],
                    atol=1e-6, rtol=1e-5))

    def test_future_token_does_not_change_prefix_logits(self):
        model = build_stable(seed=13, algorithm="scan")
        model.eval()
        input_ids, document_ids, positions, valid, _ = self.inputs
        mutated = input_ids.clone()
        mutated[:, -1] = (mutated[:, -1] + 1) % 64
        mutated[:, -1] = torch.clamp(mutated[:, -1], min=8)
        with torch.no_grad():
            left = model(input_ids, document_ids, positions, valid, loops=2,
                         readouts=(2,))
            right = model(mutated, document_ids, positions, valid, loops=2,
                          readouts=(2,))
        self.assertTrue(torch.allclose(left.logits[2][:, :-1],
                                       right.logits[2][:, :-1],
                                       atol=1e-6, rtol=1e-5))

    def test_cache_continuation_and_no_mutation(self):
        input_ids, document_ids, positions, valid, _ = self.inputs
        with torch.no_grad():
            full = self.model(input_ids[:1], document_ids[:1],
                              positions[:1], valid[:1], loops=2,
                              readouts=(2,), offset2_depths=(2,))
            prefix = self.model(input_ids[:1, :-1], document_ids[:1, :-1],
                                positions[:1, :-1], valid[:1, :-1], loops=2,
                                readouts=(2,), offset2_depths=(2,),
                                use_cache=True)
            cache = prefix.cache
            snapshot = []
            for key, states in cache.states:
                row = []
                for state in states:
                    if state is None:
                        row.append(None)
                    else:
                        row.append((state[0].clone(), state[1].clone()))
                snapshot.append((key, tuple(row)))
            final = self.model(
                input_ids[:1, -1:], document_ids[:1, -1:],
                positions[:1, -1:], valid[:1, -1:], loops=2,
                readouts=(2,), offset2_depths=(2,), cache=cache,
                use_cache=True)
        self.assertTrue(torch.allclose(full.logits[2][:, -1],
                                       final.logits[2][:, 0],
                                       atol=1e-5, rtol=1e-4))
        for (key, before), (key2, after) in zip(snapshot, cache.states):
            self.assertEqual(key, key2)
            for left, right in zip(before, after):
                if left is not None:
                    self.assertTrue(torch.equal(left[0], right[0]))
                    self.assertTrue(torch.equal(left[1], right[1]))

    def test_chunk64_matches_scan_for_actual_model(self):
        scan = build_stable(seed=4, algorithm="scan")
        chunk = build_stable(seed=4, algorithm="chunk64")
        chunk.load_state_dict(scan.state_dict())
        scan.eval()
        chunk.eval()
        input_ids, document_ids, positions, valid, _ = self.inputs
        with torch.no_grad():
            left = scan(input_ids, document_ids, positions, valid, loops=2,
                        readouts=(2,), offset2_depths=(2,))
            right = chunk(input_ids, document_ids, positions, valid, loops=2,
                          readouts=(2,), offset2_depths=(2,))
        self.assertTrue(torch.allclose(left.logits[2], right.logits[2],
                                       atol=2e-4, rtol=2e-4))
        self.assertTrue(torch.allclose(left.offset2[2], right.offset2[2],
                                       atol=2e-4, rtol=2e-4))

    def test_chunk64_actual_model_crosses_multiple_chunks(self):
        scan = build_stable(seed=12, algorithm="scan")
        chunk = build_stable(seed=12, algorithm="chunk64")
        chunk.load_state_dict(scan.state_dict())
        scan.eval()
        chunk.eval()
        input_ids, document_ids, positions, valid, _ = _make_inputs(
            batch=1, length=80)
        with torch.no_grad():
            left = scan(input_ids, document_ids, positions, valid, loops=2,
                        readouts=(2,), offset2_depths=(2,))
            right = chunk(input_ids, document_ids, positions, valid, loops=2,
                          readouts=(2,), offset2_depths=(2,))
        self.assertTrue(torch.allclose(left.logits[2], right.logits[2],
                                       atol=3e-4, rtol=3e-4))
        self.assertTrue(torch.allclose(left.offset2[2], right.offset2[2],
                                       atol=3e-4, rtol=3e-4))

    def test_a2_backward_route_and_finite_gradients(self):
        model = build_stable(seed=5, algorithm="scan")
        model.train()
        input_ids, document_ids, positions, valid, labels = self.inputs
        out = model(input_ids, document_ids, positions, valid, loops=2,
                    readouts=(1, 2), offset2_depths=(1, 2))
        self.assertTrue(out.routing)
        self.assertTrue(torch.isfinite(out.balance_loss))
        objective = training_objective(
            model, (input_ids, document_ids, positions, valid), labels,
            mode="A2", loops=2)
        self.assertTrue(torch.isfinite(objective.total))
        objective.total.backward()
        mixer = model.core[0].attn
        for name in ("q", "k", "v", "f", "b_gate", "w_gate", "o"):
            gradient = getattr(mixer, name).weight.grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(torch.isfinite(gradient).all().item(), name)
        self.assertIsNotNone(mixer.conv.grad)
        self.assertIsNotNone(mixer.dt_bias.grad)

    def test_speculative_continuation_and_eos_path(self):
        model = build_stable(seed=6, algorithm="scan")
        model.eval()
        target = ModelRunner(model, 2)
        shallow = ModelRunner(model, 2)
        result = generate(target, shallow, [8, 9, 10], 2, strategy="D1",
                          draft_length=1, greedy=True, eos=None)
        self.assertEqual(len(result.tokens), 2)
        self.assertEqual(result.target.length, 5)
        self.assertEqual(result.shallow.length, 5)
        # A terminated EOS path remains a valid result.
        eos_result = generate(target, shallow, [8, 9], 2, strategy="D1",
                              draft_length=1, greedy=True, eos=9)
        self.assertLessEqual(len(eos_result.tokens), 2)

    def test_forced_speculative_rejection_path(self):
        target = build_stable(seed=6, algorithm="scan")
        shallow = build_stable(seed=9, algorithm="scan")
        target.eval()
        shallow.eval()
        result = generate(ModelRunner(target, 2), ModelRunner(shallow, 2),
                          [8, 9, 10], 3, strategy="D1", draft_length=2,
                          greedy=True, eos=None)
        self.assertGreaterEqual(result.rejected, 1)
        self.assertEqual(len(result.tokens), 3)
        self.assertEqual(result.target.length, 6)
        self.assertEqual(result.shallow.length, 6)

    def test_invalid_cache_ownership_and_state_shape(self):
        model = build_stable(seed=7, algorithm="scan")
        other = build_stable(seed=8, algorithm="scan")
        model.eval()
        other.eval()
        input_ids, document_ids, positions, valid, _ = self.inputs
        with torch.no_grad():
            prefix = model(input_ids[:1, :-1], document_ids[:1, :-1],
                           positions[:1, :-1], valid[:1, :-1], loops=2,
                           readouts=(2,), use_cache=True)
            with self.assertRaises(ValueError):
                other(input_ids[:1, -1:], document_ids[:1, -1:],
                      positions[:1, -1:], valid[:1, -1:], loops=2,
                      readouts=(2,), cache=prefix.cache, use_cache=True)
        mixer = model.core[0].attn
        with self.assertRaises(ValueError):
            mixer.run(torch.zeros((2, 16)), (torch.zeros((2, 4, 4)),
                                             torch.zeros((3, 48))))


class ResumeQualificationTests(unittest.TestCase):
    def test_fresh_process_2_plus_2_matches_4(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            root = Path(__file__).resolve().parents[1]
            commands = [
                ["--mode", "first"],
                ["--mode", "second"],
                ["--mode", "direct"],
                ["--mode", "compare"],
            ]
            for command in commands:
                result = subprocess.run(
                    [sys.executable, str(root / "tools" / "t0080_train.py"),
                     "--out", str(out), *command, "--steps", "4",
                     "--seed", "0", "--algorithm", "scan"],
                    capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0,
                                 result.stdout + result.stderr)
            comparison = json.loads((out / "comparison.json").read_text())
            self.assertEqual(comparison["status"], "passed")
            self.assertTrue(all(comparison["checks"].values()))


if __name__ == "__main__":
    unittest.main()
