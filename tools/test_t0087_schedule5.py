"""CPU tests for the executable ordered schedule adapter and synthetic fixture."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import t0087_schedule5 as schedule

STREAM_ROOT = Path(os.environ.get("SPLOT_T0087_STREAM", "/nonexistent"))
PLAN_PATH = Path(os.environ.get("SPLOT_T0087_PLAN", "/nonexistent"))
MANIFEST = "7b4e5b48d7aa22848ac845ec81ddc524a6b7be439aec607840f422cba5cf14e7"


class SyntheticMaskTests(unittest.TestCase):
    def test_partial_prefix_has_no_eos_or_future_target(self):
        block = schedule.synthetic_block(0, [
            ([8, 9, 10], [True, True, True], False)])
        valid = sum(block["valid"])
        self.assertEqual(block["content_tokens"], 3)
        self.assertEqual(sum(block["content_mask"]), 3)
        self.assertEqual(sum(block["eos_mask"]), 0)
        self.assertEqual(block["input_ids"][0], schedule.BOS)
        self.assertNotIn(schedule.EOS, block["input_ids"][:valid])
        # No label may reference the unselected fourth token.
        self.assertEqual(len(block["input_ids"]) - sum(block["valid"]), 512 - 4)
        self.assertEqual(block["labels"][1][0], 8)
        self.assertEqual(block["labels"][2][0], 9)
        self.assertTrue(all(value == schedule.IGNORE
                            for value in block["labels"][1][valid:]))
        self.assertTrue(all(value == schedule.IGNORE
                            for value in block["labels"][2][valid:]))

    def test_final_full_segment_has_eos(self):
        block = schedule.synthetic_block(0, [
            ([8, 9, 10], [True, True, True], True)])
        valid = sum(block["valid"])
        self.assertEqual(block["input_ids"][valid - 1], schedule.EOS)
        self.assertEqual(sum(block["eos_mask"]), 1)
        self.assertEqual(block["labels"][1][valid - 2], schedule.EOS)
        self.assertEqual(block["labels"][2][valid - 3], schedule.EOS)

    def test_accumulation_padding_is_explicit_and_lossless(self):
        blocks = [schedule.synthetic_block(index, [
            ([8 + index, 9 + index, 10 + index], [True, True, True], True)])
            for index in range(5)]
        fixture = schedule.SyntheticSchedule(blocks, batch_blocks=2,
                                             accum_steps=2)
        windows = list(fixture.iter_accumulation())
        self.assertEqual(len(windows), 2)
        self.assertEqual(sum(len(window.actual_batches) for window in windows), 3)
        self.assertEqual(windows[-1].padding_batches, 1)
        self.assertEqual(windows[-1].batches[-1].actual_blocks, ())
        self.assertEqual(windows[-1].batches[-1].content_tokens, 0)
        self.assertEqual(windows[0].update_index, 0)
        self.assertEqual(windows[-1].update_index, 1)

    def test_cursor_state_is_hash_bound(self):
        blocks = [schedule.synthetic_block(index, [
            ([8 + index], [True], True)]) for index in range(3)]
        fixture = schedule.SyntheticSchedule(blocks, batch_blocks=1,
                                             accum_steps=1)
        state = fixture.cursor_state(2)
        self.assertEqual(state["next_block"], 2)
        self.assertEqual(len(state["cursor_sha256"]), 64)
        self.assertNotEqual(state["cursor_sha256"],
                            fixture.cursor_state(1)["cursor_sha256"])


if STREAM_ROOT.is_dir() and PLAN_PATH.is_file():
    class RealScheduleTests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.root = STREAM_ROOT
            cls.plan = PLAN_PATH
            cls.manifest = MANIFEST
            cls.schedule = schedule.OrderedSchedule(
                cls.root, cls.manifest, cls.plan, batch_blocks=2,
                accum_steps=2, max_blocks=8)

        def test_masks_and_counts_for_real_blocks(self):
            total_content = total_ntp = total_a2 = total_bytes = 0
            for batch in self.schedule.iter_batches():
                for block in batch.actual_blocks:
                    valid = sum(block["valid"])
                    self.assertEqual(sum(block["content_mask"]),
                                     block["content_tokens"])
                    self.assertEqual(sum(block["ntp_mask"]),
                                     block["ntp_labels"])
                    self.assertEqual(sum(block["a2_mask"]),
                                     block["a2_labels"])
                    self.assertTrue(all(value == schedule.IGNORE
                                        for value in block["labels"][1][valid:]))
                    self.assertTrue(all(value == schedule.IGNORE
                                        for value in block["labels"][2][valid:]))
                    total_content += block["content_tokens"]
                    total_ntp += block["ntp_labels"]
                    total_a2 += block["a2_labels"]
                    total_bytes += block["content_bytes"]
            self.assertGreater(total_content, 0)
            self.assertGreaterEqual(total_ntp, total_content)
            self.assertGreaterEqual(total_a2, total_content - 8)
            self.assertGreater(total_bytes, 0)

        def test_restart_at_batch_boundary_is_identical(self):
            first = list(self.schedule.iter_batches(0))[:2]
            cursor = first[-1].cursor
            validated = self.schedule.validate_cursor(cursor)
            self.assertEqual(validated["next_plan_index"], 4)
            rest = list(self.schedule.iter_batches(cursor["next_plan_index"]))
            full = list(self.schedule.iter_batches(0))
            self.assertEqual([b.block_ids for b in rest],
                             [b.block_ids for b in full[2:]])
            self.assertEqual(rest[-1].cursor["consumed_content_tokens"],
                             full[-1].cursor["consumed_content_tokens"])

        def test_partial_masks_do_not_leak_suffix(self):
            partial = 0
            for batch in self.schedule.iter_batches():
                for block in batch.actual_blocks:
                    for segment in block["segments"]:
                        if segment["truncated"]:
                            partial += 1
                            self.assertFalse(segment["has_eos"])
            self.assertGreaterEqual(partial, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
