"""T0067 bounded reader tests. In-process synthetic fixtures only; no torch."""
import copy
import unittest

from t0067_stream import (MAX_CACHE_BYTES, BoundedBatchReader, StreamError,
                          StreamIdentity, SyntheticBlockSource)
from test_t0067_byte_accounting import build


def source(count=4, length=16, cache_identity=True):
    blocks = []
    for index in range(count):
        block = build(length, docs=((10 + index, 11 + index, 12 + index),),
                      byte_lengths=[0, 1 + index, 2 + index, 3 + index, 0])
        block["block_id"] = index
        blocks.append(block)
    return SyntheticBlockSource(blocks)


class ReaderTests(unittest.TestCase):
    def test_exact_six_arrays_and_order(self):
        src = source()
        reader = BoundedBatchReader(src, src.block_ids, batch_size=2, length=16,
                                    cache_bytes=4096, max_queue=1)
        batches = list(reader)
        self.assertEqual([b["block_ids"] for b in batches], [[0, 1], [2, 3]])
        for batch in batches:
            self.assertEqual(set(batch["arrays"]), {
                "input_ids", "document_ids", "position_ids", "valid",
                "labels_1", "labels_2"})
            self.assertEqual(len(batch["arrays"]["input_ids"]), 2)
        self.assertEqual(src.reads, [0, 1, 2, 3])

    def test_two_plus_two_resume_is_exact(self):
        src = source(count=8)
        full = list(BoundedBatchReader(src, src.block_ids, batch_size=2, length=16,
                                       cache_bytes=4096, max_queue=1))
        first = BoundedBatchReader(src, src.block_ids, batch_size=2, length=16,
                                   cache_bytes=4096, max_queue=1)
        head = [first.read_next(), first.read_next()]
        state = first.state()
        self.assertEqual(state["next_batch_index"], 2)
        second = BoundedBatchReader(src, src.block_ids, batch_size=2, length=16,
                                    cache_bytes=4096, max_queue=1).resume(state)
        tail = list(second)
        self.assertEqual([b["batch_sha256"] for b in head + tail],
                         [b["batch_sha256"] for b in full])
        self.assertEqual([b["block_ids"] for b in head + tail],
                         [b["block_ids"] for b in full])

    def test_prefetch_does_not_change_resume_count(self):
        src = source(count=4)
        reader = BoundedBatchReader(src, src.block_ids, batch_size=2, length=16,
                                    cache_bytes=4096, max_queue=1)
        reader.prefetch()
        self.assertEqual(reader.state()["next_batch_index"], 0)
        first = reader.read_next()
        self.assertEqual(first["batch_index"], 0)
        self.assertEqual(reader.state()["next_batch_index"], 1)

    def test_cache_is_byte_bounded_and_blocks_read_once(self):
        src = source(count=4)
        reader = BoundedBatchReader(src, src.block_ids, batch_size=2, length=16,
                                    cache_bytes=8192, max_queue=1)
        list(reader)
        stats = reader.stats()
        self.assertLessEqual(stats["cache_bytes_used"], 8192)
        self.assertEqual(stats["cache_limit"], 8192)
        self.assertEqual(stats["blocks_read"], 4)
        self.assertEqual(len(set(src.reads)), 4)

    def test_corrupt_and_unbounded_inputs_rejected(self):
        src = source()
        for kwargs in ({"batch_size": 0}, {"batch_size": 65}, {"max_queue": 3},
                       {"cache_bytes": 0},
                       {"cache_bytes": MAX_CACHE_BYTES + 1}):
            with self.assertRaises(Exception):
                BoundedBatchReader(src, src.block_ids, **kwargs)
        with self.assertRaises(Exception):
            BoundedBatchReader(src, [0, 0], batch_size=1, length=16)
        with self.assertRaises(Exception):
            BoundedBatchReader(src, [0, 99], batch_size=1, length=16).read_next()
        bad = source()
        bad.blocks[0] = {"block_id": 0}
        with self.assertRaises(Exception):
            BoundedBatchReader(bad, [0], batch_size=1, length=16).read_next()

    def test_resume_rejects_wrong_order_and_size(self):
        src = source()
        reader = BoundedBatchReader(src, src.block_ids, batch_size=2, length=16)
        state = reader.state()
        bad = dict(state); bad["order_sha256"] = "0" * 64
        with self.assertRaises(Exception):
            reader.resume(bad)
        bad = dict(state); bad["batch_size"] = 4
        with self.assertRaises(Exception):
            reader.resume(bad)
        bad = dict(state); bad["next_batch_index"] = -1
        with self.assertRaises(Exception):
            reader.resume(bad)

    def test_cache_rejects_block_larger_than_budget(self):
        src = source()
        with self.assertRaises(Exception):
            BoundedBatchReader(src, [0], batch_size=1, length=16,
                               cache_bytes=1).read_next()


if __name__ == "__main__":
    unittest.main()
