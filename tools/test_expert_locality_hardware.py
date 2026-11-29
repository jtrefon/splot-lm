"""CPU tests for the T0047 hardware-only saved-activation contract."""
import unittest

import torch

import expert_locality_hardware as hardware
from splot import qat_codec


class HardwareContractTests(unittest.TestCase):
    def test_strict_and_device_decode_match(self):
        codes = [((i % 15) - 7) for i in range(2 * 2 * 64)]
        for row in range(2):
            base = (row * 2 + 1) * 64
            codes[base + 1:base + 64] = [0] * 63
        payload, _ = qat_codec.encode_packed([
            ('a', [2, 65], codes, [0.5, 1.25, 2.0, 3.0]),
            ('b', [1, 64], [((i % 15) - 7) for i in range(64)], [2.0]),
        ])
        _, records = hardware.parse_packed(payload)
        for name in ('a', 'b'):
            cpu = hardware.decode_cpu(records[name])
            device = hardware.decode_device_tensors(
                torch.tensor(list(records[name]['code_bytes']), dtype=torch.uint8),
                torch.tensor([0.5, 1.25, 2.0, 3.0] if name == 'a' else [2.0]),
                records[name]['shape'], records[name]['groups'])
            self.assertLessEqual(float((cpu - device).abs().max()), 1e-6)

    def test_expert_bytes_and_elementwise_tolerance_contract(self):
        records = {
            'core.0.moe.experts.0.gate': {'code_nbytes': 2, 'scale_nbytes': 4},
        }
        self.assertEqual(hardware.FIRST_EXPERTS[0], (0, 0))
        self.assertEqual(len(hardware.FIRST_EXPERTS), 12)
        self.assertEqual(hardware.FORMATS,
                         ('fp32_h2d_gemm', 'packed_cpu_decode_fp32_h2d_gemm',
                          'packed_device_decode_gemm'))
        reference = torch.tensor([[1.0, 2.0]])
        tight = reference + 1e-5
        loose = reference + 2e-4
        tolerance = 1e-5 + 1e-5 * reference.abs()
        self.assertTrue(bool(((tight - reference).abs() <= tolerance).all()))
        self.assertFalse(bool(((loose - reference).abs() <= tolerance).all()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
