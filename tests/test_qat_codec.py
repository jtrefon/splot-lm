"""Strict stdlib W4A32 codec and T0037 byte-compatibility tests (no PyTorch)."""
import base64
import hashlib
import importlib.util
import json
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / 'tests/fixtures/w4a32_t0037_valid.json').read_text())


def load_codec():
    path = ROOT / 'src/splot/qat_codec.py'
    spec = importlib.util.spec_from_file_location('qat_codec_standalone', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


codec = load_codec()
PAYLOAD = base64.b64decode(FIXTURE['payload_base64'])
PREFIX = len(codec.MAGIC) + 4


def split(payload):
    header_len = struct.unpack('<I', payload[len(codec.MAGIC):PREFIX])[0]
    header_raw = payload[PREFIX:PREFIX + header_len]
    header = json.loads(header_raw)
    code_total = sum(item['code_bytes'] for item in header['tensors'])
    code_data = payload[PREFIX + header_len:PREFIX + header_len + code_total]
    scale_data = payload[PREFIX + header_len + code_total:]
    return header, code_data, scale_data


def rebuild(header, code_data, scale_data):
    raw = json.dumps(header, sort_keys=True, separators=(',', ':'),
                     ensure_ascii=True).encode('utf-8')
    return codec.MAGIC + struct.pack('<I', len(raw)) + raw + code_data + scale_data


def mutated(header=None, code_data=None, scale_data=None):
    base_header, base_codes, base_scales = split(PAYLOAD)
    return rebuild(base_header if header is None else header,
                   base_codes if code_data is None else code_data,
                   base_scales if scale_data is None else scale_data)


class StandaloneTests(unittest.TestCase):
    def test_import_without_torch(self):
        self.assertNotIn('torch', sys.modules)
        self.assertFalse(any(name == 'torch' or name.startswith('torch.')
                             for name in sys.modules))
        spec = importlib.util.spec_from_file_location(
            'qat_codec_standalone_again', ROOT / 'src/splot/qat_codec.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(module.MAGIC, b'SPW4A32\x01')


class ValidFixtureTests(unittest.TestCase):
    def test_t0037_fixture_decodes_and_reencodes_byte_exactly(self):
        self.assertEqual(hashlib.sha256(PAYLOAD).hexdigest(), FIXTURE['sha256'])
        metadata = codec.validate_packed(PAYLOAD)
        self.assertEqual(metadata['sha256'], FIXTURE['sha256'])
        self.assertEqual(metadata['tensor_names'], FIXTURE['tensor_names'])
        decoded = codec.unpack_packed(PAYLOAD)
        for name, expected in FIXTURE['tensors'].items():
            row = decoded['tensors'][name]
            self.assertEqual(row['shape'], expected['shape'])
            self.assertEqual(row['groups'], expected['groups'])
            self.assertEqual(row['tail'], expected['tail'])
            self.assertEqual(row['codes'][:8], expected['first_codes'])
            self.assertEqual(row['codes'][-8:], expected['last_codes'])
            self.assertEqual(row['scales'][:4], expected['first_scales'])
            self.assertEqual(row['dequant'][:4], expected['dequant_first'])
            self.assertEqual(row['dequant'][-4:], expected['dequant_last'])
        entries = [(name, row['shape'], row['codes'], row['scales'])
                   for name, row in decoded['tensors'].items()]
        rebuilt, metadata2 = codec.encode_packed(reversed(entries))
        self.assertEqual(rebuilt, PAYLOAD)
        self.assertEqual(metadata2['sha256'], FIXTURE['sha256'])

    def test_validate_does_not_materialize_dequant(self):
        metadata = codec.validate_packed(PAYLOAD)
        self.assertEqual(metadata['total_bytes'], len(PAYLOAD))
        decoded = codec.unpack_packed(PAYLOAD)
        self.assertIn('dequant', next(iter(decoded['tensors'].values())))


class EncoderTests(unittest.TestCase):
    def test_roundtrip_sort_and_determinism(self):
        entries = [
            ('b.weight', [1, 3], [0] * 64, [1.0]),
            ('a.weight', [2, 64], [1] * 128, [0.5, 2.0]),
        ]
        payload, metadata = codec.encode_packed(entries)
        self.assertEqual(metadata['tensor_names'], ['a.weight', 'b.weight'])
        self.assertEqual(codec.validate_packed(payload)['sha256'], metadata['sha256'])
        payload2, metadata2 = codec.encode_packed(reversed(entries))
        self.assertEqual(payload, payload2)
        self.assertEqual(metadata, metadata2)

    def test_encoder_rejects_bad_entries(self):
        with self.assertRaises(ValueError):
            codec.encode_packed([])
        with self.assertRaises(ValueError):
            codec.encode_packed([('x', [1, 64], [0] * 63, [1.0])])
        with self.assertRaises(ValueError):
            codec.encode_packed([('x', [1, 64], [0] * 63 + [8], [1.0])])
        with self.assertRaises(ValueError):
            codec.encode_packed([('x', [1, 64], [0] * 64, [0.0])])
        with self.assertRaises(ValueError):
            codec.encode_packed([('x', [1, 64], [0] * 64, [1.0]),
                                 ('x', [1, 64], [0] * 64, [1.0])])
        with self.assertRaises(ValueError):
            codec.encode_packed([('../x', [1, 64], [0] * 64, [1.0])])
        with self.assertRaises(ValueError):
            codec.encode_packed([('x', [1, 65], [0] * 65 + [1] + [0] * 62, [1.0, 1.0])])


class HeaderAdversarialTests(unittest.TestCase):
    def assert_bad(self, payload):
        with self.assertRaises(ValueError):
            codec.validate_packed(payload)

    def test_unknown_missing_and_wrong_scalar_fields(self):
        base, _, _ = split(PAYLOAD)
        cases = []
        for field, value in (
            ('version', True), ('version', 1.0), ('version', '1'),
            ('group_size', True), ('group_size', 64.0), ('group_size', '64'),
            ('group_size', 32), ('tensor_count', True), ('tensor_count', 2.0),
            ('tensor_count', '2'), ('tensor_count', 3),
            ('policy', 'other'), ('format', 'other'), ('code_order', 'other'),
            ('scale_order', 'other'),
        ):
            header = json.loads(json.dumps(base))
            header[field] = value
            cases.append(mutated(header))
        header = json.loads(json.dumps(base))
        header['unknown'] = 1
        cases.append(mutated(header))
        header = json.loads(json.dumps(base))
        del header['version']
        cases.append(mutated(header))
        for payload in cases:
            self.assert_bad(payload)

    def test_tensor_metadata_mutations(self):
        base, _, _ = split(PAYLOAD)
        cases = []
        for field, value in (
            ('groups', True), ('groups', 1.0), ('groups', '1'), ('groups', 99),
            ('tail', True), ('tail', 0.0), ('tail', '0'), ('tail', 1),
            ('code_bytes', True), ('code_bytes', 1.0), ('code_bytes', '1'),
            ('code_bytes', 1), ('scale_bytes', True), ('scale_bytes', 1.0),
            ('scale_bytes', '1'), ('scale_bytes', 1),
            ('shape', [1, 64.0]), ('shape', [True, 64]), ('shape', [1, '64']),
            ('shape', [0, 64]), ('shape', [1]), ('shape', [1, 64, 1]),
            ('shape', [1_000_001, 1]), ('shape', [1_000_000, 1_000_000]),
            ('name', '../x'), ('name', ''), ('name', 'x' * 300),
            ('name', 'z.tensor'),
        ):
            header = json.loads(json.dumps(base))
            header['tensors'][0][field] = value
            cases.append(mutated(header))
        header = json.loads(json.dumps(base))
        header['tensors'][0]['unknown'] = 1
        cases.append(mutated(header))
        header = json.loads(json.dumps(base))
        del header['tensors'][0]['name']
        cases.append(mutated(header))
        header = json.loads(json.dumps(base))
        header['tensors'][0] = []
        cases.append(mutated(header))
        for payload in cases:
            self.assert_bad(payload)

    def test_unordered_duplicate_and_unsafe_names(self):
        base, codes, scales = split(PAYLOAD)
        for names in (['z.tensor', 'a.tensor'], ['a.tensor', 'a.tensor']):
            header = json.loads(json.dumps(base))
            header['tensors'][0]['name'], header['tensors'][1]['name'] = names
            self.assert_bad(mutated(header, codes, scales))
        header = json.loads(json.dumps(base))
        header['tensors'][0]['name'] = 'a..b'
        self.assert_bad(mutated(header, codes, scales))

    def test_noncanonical_duplicate_key_and_nonfinite_json(self):
        raw = json.dumps(split(PAYLOAD)[0], sort_keys=True,
                         separators=(',', ':')).encode()
        spaced = json.dumps(split(PAYLOAD)[0], sort_keys=True,
                            separators=(', ', ': ')).encode()
        self.assert_bad(codec.MAGIC + struct.pack('<I', len(spaced)) + spaced +
                        split(PAYLOAD)[1] + split(PAYLOAD)[2])
        duplicate = raw.replace(b'"version":1', b'"version":1,"version":1', 1)
        self.assert_bad(codec.MAGIC + struct.pack('<I', len(duplicate)) + duplicate +
                        split(PAYLOAD)[1] + split(PAYLOAD)[2])
        nonfinite = raw.replace(b'"version":1', b'"version":NaN', 1)
        self.assert_bad(codec.MAGIC + struct.pack('<I', len(nonfinite)) + nonfinite +
                        split(PAYLOAD)[1] + split(PAYLOAD)[2])

    def test_header_length_and_payload_bounds(self):
        _, codes, scales = split(PAYLOAD)
        self.assert_bad(codec.MAGIC + struct.pack('<I', 0) + codes + scales)
        self.assert_bad(codec.MAGIC + struct.pack('<I', 2 ** 32 - 1) + codes + scales)
        self.assert_bad(PAYLOAD + b'\x00')
        self.assert_bad(PAYLOAD[:-1])
        self.assert_bad(b'BADMAGIC' + PAYLOAD[8:])
        self.assert_bad(PAYLOAD[:PREFIX - 1])


class PayloadAdversarialTests(unittest.TestCase):
    def test_invalid_codes_and_tail(self):
        header, codes, scales = split(PAYLOAD)
        bad = bytearray(codes)
        bad[0] = (bad[0] & 0xF0) | 0x8
        with self.assertRaises(ValueError):
            codec.validate_packed(mutated(header, bytes(bad), scales))
        # a.tensor is 1x65, groups=2, tail=63; code 65 is the first tail code.
        bad = bytearray(codes)
        index = 65
        bad[index // 2] = (bad[index // 2] & 0x0F) | (1 << 4)
        with self.assertRaises(ValueError):
            codec.validate_packed(mutated(header, bytes(bad), scales))

    def test_invalid_scales_and_overflow(self):
        header, codes, scales = split(PAYLOAD)
        for value in (float('nan'), float('inf'), 0.0, -1.0,
                      codec.MAX_SCALE * 2, struct.unpack('<f', b'\xff\xff\x7f\x7f')[0]):
            bad = bytearray(scales)
            bad[:4] = struct.pack('<f', value)
            with self.assertRaises(ValueError):
                codec.validate_packed(mutated(header, codes, bytes(bad)))

    def test_tensor_count_and_payload_length_mismatch(self):
        base, codes, scales = split(PAYLOAD)
        header = json.loads(json.dumps(base))
        header['tensor_count'] = 1
        with self.assertRaises(ValueError):
            codec.validate_packed(mutated(header, codes, scales))
        header = json.loads(json.dumps(base))
        header['tensor_count'] = 10 ** 9
        with self.assertRaises(ValueError):
            codec.validate_packed(mutated(header, codes, scales))


if __name__ == '__main__':
    unittest.main(verbosity=2)
