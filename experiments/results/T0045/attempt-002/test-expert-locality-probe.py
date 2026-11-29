"""CPU tests for T0045 cache replay and independent packed decoding."""
import json
import unittest

import torch

import expert_locality_probe as probe
from splot import qat_codec


class CacheReplayTests(unittest.TestCase):
    def test_oracle_invariants_and_logical_repeat(self):
        selftest = probe.cache_selftest()
        for budget in ('fp32_equal_units', 'w4_equal_units', 'w4_byte_budget'):
            row = selftest['oracle_capacity_3'][budget]
            self.assertLessEqual(row['belady']['misses'], row['lru']['misses'])
            self.assertLessEqual(row['lru']['misses'], row['no_cache']['misses'])
        self.assertGreaterEqual(selftest['logical_repeat_hits'], 1)

    def test_byte_budget_and_no_cache_accounting(self):
        groups = [{'block': 0, 'pass': 1, 'experts': [1, 2]},
                  {'block': 0, 'pass': 2, 'experts': [1, 3]},
                  {'block': 1, 'pass': 1, 'experts': [2, 3]}]
        result = probe.replay_trace(groups, 1, fp32_item_bytes=100,
                                    w4_item_bytes=25)
        self.assertEqual(result['w4_byte_budget']['capacity_experts'], 4)
        self.assertEqual(result['fp32_equal_units']['no_cache']['misses'], 6)
        self.assertEqual(result['fp32_equal_units']['no_cache']['peak_residency'], 0)
        self.assertEqual(result['fp32_equal_units']['lru']['peak_residency'], 1)
        self.assertEqual(result['w4_equal_units']['lru']['miss_bytes'],
                         result['w4_equal_units']['lru']['misses'] * 25)

    def test_artifact_item_bytes_accepts_records_mapping(self):
        records = {'core.0.moe.experts.0.gate': {'code_nbytes': 4,
                                                'scale_nbytes': 8}}
        self.assertEqual(probe._artifact_item_bytes(records, 0, 0, 'gate'), 12)

    def test_device_decode_matches_strict_cpu(self):
        tail_codes = [((index % 15) - 7) for index in range(2 * 2 * 64)]
        for row in range(2):
            base = (row * 2 + 1) * 64
            tail_codes[base + 1:base + 64] = [0] * 63
        entries = [
            ('a.tensor', [2, 65], tail_codes, [0.5, 1.25, 2.0, 3.0]),
            ('b.tensor', [1, 64], [((index % 15) - 7) for index in range(64)], [2.0]),
        ]
        payload, metadata = qat_codec.encode_packed(entries)
        _, records = probe._parse_packed(payload)
        # The full expert-name helper is exercised in the 12-expert hardware path;
        # here ensure records are a mapping, not the (metadata, records) tuple.
        self.assertIsInstance(records, dict)
        self.assertIn('a.tensor', records)
        for name in ('a.tensor', 'b.tensor'):
            cpu = probe.decode_cpu(records[name])
            device = probe.decode_device(records[name], 'cpu')
            self.assertEqual(tuple(device.shape), tuple(cpu.shape))
            self.assertLessEqual(float((device - cpu).abs().max()), 1e-6)
        self.assertEqual(metadata['tensor_count'], 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
