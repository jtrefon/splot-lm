"""Static/fairness tests for the T0087 benchmark harness."""
from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t0087_benchmark4 as benchmark


class DummyRunner:
    def __init__(self, name):
        self.name = name
        self.calls = 0

    def advance(self, prefix, tokens):
        self.calls += 1
        return SimpleNamespace(
            length=(prefix.length if prefix else 0) + len(tokens),
            cache=SimpleNamespace(states=(("C", 1, 0), (torch.zeros(2),))),
            next_logits=torch.zeros(4), logits=torch.zeros(1, 4),
            next_offset2=torch.zeros(4), offset2=torch.zeros(1, 4),
            next_logits1=torch.zeros(4), logits1=torch.zeros(1, 4),
            readouts=(1, 2), offset2_depth=1,
        )


class DummyResult:
    tokens = (8, 9)
    target_calls = 1
    shallow_calls = 1
    proposed = 2
    accepted = 1
    rejected = 1
    correction = 1
    bonus = 0
    first_accepted = 1
    first_proposed = 1
    second_accepted = 0
    second_proposed = 1
    second_verified = 1
    prefix = SimpleNamespace(cache=SimpleNamespace(states=(
        ("C", 1, 0), (torch.zeros(2),))))


class BenchmarkFairnessTests(unittest.TestCase):
    def test_nested_cache_bytes(self):
        value = {"a": torch.zeros(3), "b": [torch.zeros(2, 2)]}
        self.assertEqual(benchmark.tensor_bytes(value), 3 * 4 + 4 * 4)

    def test_shallow_prefill_is_single_joint_call(self):
        target = DummyRunner("target")
        joint = DummyRunner("joint")
        anchored = DummyRunner("anchored")
        old = benchmark.decode_d2_joint
        benchmark.decode_d2_joint = lambda *args, **kwargs: DummyResult()
        try:
            model = SimpleNamespace(parameter_count=lambda: 10)
            prompt = [8, 9, 10]
            result = benchmark._run_system(
                "D2-shallow", prompt, SimpleNamespace(generate=2), "cpu",
                target, joint, anchored, model)
        finally:
            benchmark.decode_d2_joint = old
        self.assertEqual(joint.calls, 1)
        self.assertEqual(target.calls, 0)
        self.assertEqual(result["prefill_seconds"] >= 0, True)
        self.assertEqual(result["second_verified"], 1)
        self.assertEqual(result["conditional_offset2_acceptance"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
