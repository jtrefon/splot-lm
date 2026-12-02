"""T0081 immutable replay-bank transaction tests (hosted CPU)."""
import unittest
import torch
from splot.replay_lm import ReplayBank


class BankTests(unittest.TestCase):
    def test_append_rollback_identity(self):
        owner = object()
        bank = ReplayBank(owner, "cfg", "cpu", "torch.float32")
        k = torch.randn(1, 3, 4); v = torch.randn(1, 3, 4)
        bank = bank.append(0, 0, (0, 1, 2), k, v)
        self.assertEqual(bank.rows[0][1], (0, 1, 2))
        k2 = torch.randn(1, 2, 4); v2 = torch.randn(1, 2, 4)
        bank2 = bank.append(0, 0, (3, 4), k2, v2)
        self.assertEqual(bank2.rows[0][1], tuple(range(5)))
        self.assertEqual(bank2.rows[0][2].shape[1], 5)
        rolled = bank2.rollback(0, 3)
        self.assertEqual(rolled.rows[0][1], (0, 1, 2))
        self.assertTrue(torch.equal(rolled.rows[0][2], k))
        self.assertTrue(torch.equal(bank.rows[0][2], k))  # immutable snapshot
        self.assertIs(bank.owner, owner)

    def test_invalid_append_and_identity(self):
        bank = ReplayBank(object(), "cfg", "cpu", "torch.float32")
        k = torch.randn(1, 2, 4); v = torch.randn(1, 2, 4)
        bank = bank.append(0, 0, (0, 1), k, v)
        with self.assertRaises(ValueError):
            bank.append(0, 1, (0, 1), k, v)
        with self.assertRaises(ValueError):
            bank.append(0, 0, (3, 4), k, v)
        with self.assertRaises(ValueError):
            bank.rollback(0, 5)
        with self.assertRaises(ValueError):
            ReplayBank(object(), "cfg", "cpu", "torch.float32").append(
                0, 0, (0,), torch.full((1, 1, 4), float("nan")), v[:, :1])


if __name__ == "__main__":
    unittest.main()
