"""T0106 A/B harness unit tests."""
import unittest
import numpy as np
import torch

import t0106_a as a
import t0106_b as b


class T0106Tests(unittest.TestCase):
    def test_operator_oracle_tiny(self):
        from splot.fast_decode import DeviceRunner
        model = a.t5.t2.tiny_model(42)
        runner = DeviceRunner(model, loops=2, readouts=(2,),
                              offset2_depths=(2,))
        before = runner.advance(None, [1, 3, 4, 5])
        report = a.operator_divergence(model, before, [6, 7])
        self.assertTrue(report["pass"])
        self.assertIsNotNone(report["first_operator"])

    def test_bpb_and_retrieval_shapes(self):
        logits = torch.zeros(1, 4, 10)
        ids = [3, 4, 5, 6]
        bytes_ = [1, 1, 1, 1]
        value = b._bpb(logits, ids, bytes_, target=4)
        self.assertIsNotNone(value)
        self.assertGreater(value, 0)
        ids = list(range(512))
        correct, wrong, target = b._retrieval_sequences(ids, 512)
        self.assertEqual(len(correct), 512)
        self.assertEqual(len(wrong), 512)
        self.assertEqual(len(target), 8)

    def test_full_map(self):
        fake = {"caches": {"('P', 0, 0)": {"memory_bytes": 123}}}
        self.assertEqual(b._full_map(fake), {"P/0/0": 123})


if __name__ == "__main__":
    unittest.main()
