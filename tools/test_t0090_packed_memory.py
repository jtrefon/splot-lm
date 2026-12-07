"""T0090/008 packed conditional-memory row tests."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from splot.conditional_memory import ConditionalMemory
from t0090_packed_memory import (
    HEADER, HEADER_BYTES, PackedConditionalMemory, PackedFormatError,
    PackedTable, PackedTableFile, address_plan, build_address_fixture,
    build_table, encode_table, memory_config, parse_table,
    reference_components)
from t0090_packed_reference import (
    CodecError, decode_selected_scalar, encode_table_scalar, f32,
    parse_scalar, round_ties_even, unpack_codes)

ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-7
RTOL = 1e-6


def redigest(data: bytes) -> bytes:
    data = bytearray(data)
    digest = hashlib.sha256(
        bytes(data[:HEADER.size]) + bytes(data[HEADER_BYTES:])).digest()
    data[HEADER.size:HEADER_BYTES] = digest
    return bytes(data)


def small_setup(rows: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    config = memory_config(rows=rows, seed=seed)
    module = ConditionalMemory(config)
    table = build_table(seed, rows, "normal")
    with torch.no_grad():
        module.table.data.copy_(table)
    fixture = build_address_fixture("main")
    plan_rows, mask, _, stats = address_plan(config, fixture)
    hidden = torch.randn(
        2, 20, config.d, generator=torch.Generator().manual_seed(seed + 50))
    return config, module, table, fixture, plan_rows, mask, hidden, stats


def adapt(module, table, mode, hidden, rows, mask):
    encoded = encode_table(table, mode)
    with tempfile.NamedTemporaryFile(suffix=".packed") as handle:
        handle.write(encoded.data)
        handle.flush()
        with PackedTableFile(handle.name) as packed:
            adapter = PackedConditionalMemory(module, packed, mode)
            with torch.no_grad():
                output, u, gate, accounting = adapter.forward(
                    hidden, rows, mask, trace=True)
    return encoded, output, u, gate, accounting


class CodecTests(unittest.TestCase):
    def test_envelope_metadata_and_fp32_roundtrip(self):
        table = build_table(0, 9, "normal", row_dim=8)
        encoded = encode_table(table, "fp32")
        meta = encoded.meta
        self.assertEqual(meta.mode, "fp32")
        self.assertEqual(meta.file_bytes, HEADER_BYTES + meta.payload_bytes)
        self.assertEqual(meta.payload_bytes, table.numel() * 4)
        self.assertEqual(meta.scale_bytes, 0)
        parsed = parse_table(encoded.data)
        self.assertEqual(parsed.digest, encoded.meta.digest)
        self.assertEqual(len(parsed.digest), 64)
        packed = PackedTable(encoded.data)
        self.assertTrue(torch.equal(packed.materialize(), table))

    def test_scalar_byte_parity_all_modes(self):
        for distribution in ("normal", "zero", "saturation", "ties_int4"):
            table = build_table(0, 7, distribution, row_dim=8)
            for mode in ("fp32", "int8", "int4"):
                encoded = encode_table(table, mode)
                scalar = encode_table_scalar(table.tolist(), mode)
                self.assertEqual(encoded.data, scalar,
                                 f"{distribution}/{mode}")
                self.assertEqual(parse_scalar(scalar)["mode"], mode)

    def test_ties_to_even(self):
        expected = {-0.5: 0, 0.5: 0, 1.5: 2, 2.5: 2, 3.5: 4,
                    -1.5: -2, -2.5: -2, -3.5: -4}
        for value, code in expected.items():
            self.assertEqual(round_ties_even(value), code)
        table = build_table(0, 2, "ties_int4")
        encoded = encode_table(table, "int4")
        packed = PackedTable(encoded.data)
        decoded, _ = packed.gather([(0, 0, 0)])
        self.assertEqual(decoded[(0, 0, 0)].tolist()[:16],
                         [-6.0, -6.0, -4.0, -4.0, -2.0, -2.0, 0.0, 0.0,
                          2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 7.0, 0.0])

    def test_int4_odd_width_padding_and_scalar_parity(self):
        table = build_table(1, 5, "normal", row_dim=7)
        encoded = encode_table(table, "int4")
        self.assertEqual(encoded.meta.row_bytes, 4)
        self.assertEqual(encoded.data, encode_table_scalar(table.tolist(), "int4"))
        packed = PackedTable(encoded.data)
        for order in range(2):
            for head in range(4):
                row, _ = packed.gather([(order, head, 4)])
                self.assertEqual(row[(order, head, 4)].numel(), 7)
        payload_base = HEADER_BYTES + encoded.meta.scale_bytes
        bad = bytearray(encoded.data)
        bad[payload_base + encoded.meta.payload_bytes - 1] |= 0x30
        with self.assertRaises(PackedFormatError):
            parse_table(redigest(bytes(bad)))

    def test_all_odd_padding_rows_rejected_at_open(self):
        # Recomputed digest is not permission to admit malformed padding.
        # Width 5 gives stride 3, deliberately not aligned to the 1 MiB scan.
        for rows, width, indices in ((5, 7, (0, 1, 39)),
                                     (44000, 5, (349525, 352000 - 1))):
            table = torch.zeros(2, 4, rows, width, dtype=torch.float32)
            encoded = encode_table(table, "int4")
            payload_base = HEADER_BYTES + encoded.meta.scale_bytes
            for index in indices:
                with self.subTest(rows=rows, row=index):
                    bad = bytearray(encoded.data)
                    bad[payload_base + (index + 1) * encoded.meta.row_bytes - 1] |= 0x30
                    damaged = redigest(bytes(bad))
                    with self.assertRaises(PackedFormatError):
                        parse_table(damaged)
                    with tempfile.NamedTemporaryFile() as handle:
                        handle.write(damaged)
                        handle.flush()
                        with self.assertRaises(PackedFormatError):
                            PackedTableFile(handle.name)

    def test_strict_header_length_and_digest_rejections(self):
        encoded = encode_table(build_table(0, 5, "normal"), "int8")
        good = encoded.data
        mutations = {
            "magic": b"XXXX" + good[4:],
            "version": good[:4] + struct.pack("<H", 9) + good[6:],
            "mode": good[:6] + bytes([9]) + good[7:],
            "truncated": good[:-1],
            "trailing": good + b"\x00",
            "digest": good[:HEADER.size]
            + bytes([good[HEADER.size] ^ 1]) + good[HEADER.size + 1:],
        }
        for name, data in mutations.items():
            with self.assertRaises(PackedFormatError, msg=name):
                parse_table(data)

    def test_strict_scales_codes_and_scalar_rejections(self):
        encoded = encode_table(build_table(0, 5, "normal"), "int8")
        good = encoded.data
        scale_base = HEADER_BYTES
        payload_base = HEADER_BYTES + encoded.meta.scale_bytes
        cases = []
        for value in (float("nan"), 0.0, -1.0, float("inf")):
            bad = bytearray(good)
            struct.pack_into("<f", bad, scale_base, value)
            cases.append(("scale", redigest(bytes(bad))))
        bad = bytearray(good)
        bad[payload_base] = 0x80
        cases.append(("int8_minus_128", redigest(bytes(bad))))
        for name, data in cases:
            with self.assertRaises(PackedFormatError, msg=name):
                parse_table(data)
        int4 = encode_table(build_table(0, 5, "normal", row_dim=7), "int4")
        bad = bytearray(int4.data)
        bad[payload_base] = 0x08
        with self.assertRaises(PackedFormatError):
            parse_table(redigest(bytes(bad)))
        with self.assertRaises(CodecError):
            unpack_codes(b"\x80", "int8", 1)
        with self.assertRaises(CodecError):
            unpack_codes(b"\x08", "int4", 2)
        with self.assertRaises(CodecError):
            unpack_codes(b"\x01\x30", "int4", 3)

    def test_selected_lookup_repeats_and_accounting(self):
        table = build_table(0, 9, "normal", row_dim=8)
        encoded = encode_table(table, "int4")
        packed = PackedTable(encoded.data)
        requests = [(0, 0, 1), (0, 0, 1), (1, 3, 8), (0, 0, 1)]
        decoded, accounting = packed.gather(requests)
        self.assertEqual(accounting["requests"], 4)
        self.assertEqual(accounting["unique_rows"], 2)
        self.assertEqual(accounting["repeated_requests"], 2)
        self.assertEqual(accounting["scale_bytes_read"], 8)
        self.assertEqual(accounting["payload_bytes_read"], 8)
        self.assertEqual(accounting["bytes_read"], 16)
        scalar = decode_selected_scalar(encoded.data, requests)
        for key, values in scalar["rows"].items():
            self.assertTrue(torch.equal(
                decoded[key], torch.tensor(values, dtype=torch.float32)))
        for order, head, row in ((2, 0, 0), (0, 4, 0), (0, 0, 9)):
            with self.assertRaises(PackedFormatError):
                packed.gather([(order, head, row)])
        with self.assertRaises(PackedFormatError):
            packed.gather([(0, 0, "x")])

    def test_file_backed_strict_and_selected_reads(self):
        encoded = encode_table(build_table(0, 9, "normal", row_dim=8), "int4")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.bin"
            path.write_bytes(encoded.data)
            with PackedTableFile(path) as packed:
                decoded, accounting = packed.gather(
                    [(0, 0, 3), (0, 0, 3), (1, 2, 8)])
                self.assertEqual(accounting["unique_rows"], 2)
                self.assertEqual(accounting["bytes_read"], 2 * (4 + 4))
                self.assertEqual(decoded[(0, 0, 3)].numel(), 8)
            truncated = Path(directory) / "truncated.bin"
            truncated.write_bytes(encoded.data[:-1])
            with self.assertRaises(PackedFormatError):
                PackedTableFile(truncated)
            corrupted = bytearray(encoded.data)
            corrupted[HEADER.size] ^= 1
            bad_digest = Path(directory) / "digest.bin"
            bad_digest.write_bytes(bytes(corrupted))
            with self.assertRaises(PackedFormatError):
                PackedTableFile(bad_digest)
            payload_base = HEADER_BYTES + encoded.meta.scale_bytes
            corrupted = bytearray(encoded.data)
            corrupted[payload_base] = 0x08
            bad_code = Path(directory) / "code.bin"
            bad_code.write_bytes(redigest(bytes(corrupted)))
            with self.assertRaises(PackedFormatError):
                PackedTableFile(bad_code)

    def test_nonfinite_and_shape_input_rejection(self):
        for distribution in ("invalid",):
            table = build_table(0, 5, distribution)
            for mode in ("fp32", "int8", "int4"):
                with self.assertRaises(PackedFormatError):
                    encode_table(table, mode)
        with self.assertRaises(PackedFormatError):
            encode_table(torch.zeros(2, 3, 4), "fp32")
        with self.assertRaises(PackedFormatError):
            encode_table(torch.zeros(2, 3, 4, 5, dtype=torch.float64),
                         "fp32")
        with self.assertRaises(PackedFormatError):
            encode_table(torch.zeros(2, 3, 0, 5), "fp32")

    def test_storage_accounting_invariants(self):
        table = build_table(0, 64, "normal")
        count = table.shape[0] * table.shape[1] * table.shape[2]
        sizes = {}
        for mode in ("fp32", "int8", "int4"):
            encoded = encode_table(table, mode)
            sizes[mode] = encoded.meta.file_bytes
            self.assertEqual(
                encoded.meta.file_bytes,
                HEADER_BYTES + encoded.meta.scale_bytes
                + encoded.meta.payload_bytes)
            if mode == "fp32":
                self.assertEqual(encoded.meta.payload_bytes, count * 32 * 4)
                self.assertEqual(encoded.meta.scale_bytes, 0)
            elif mode == "int8":
                self.assertEqual(encoded.meta.payload_bytes, count * 32)
                self.assertEqual(encoded.meta.scale_bytes, count * 4)
            else:
                self.assertEqual(encoded.meta.payload_bytes, count * 16)
                self.assertEqual(encoded.meta.scale_bytes, count * 4)
        self.assertLess(sizes["int4"], sizes["int8"])
        self.assertLess(sizes["int8"], sizes["fp32"])
        fp32_bytes = count * 32 * 4
        int4_per_row = 4 + 16
        capacity = (fp32_bytes - HEADER_BYTES) // int4_per_row
        self.assertGreater(capacity, count)


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.config, cls.module, cls.table, cls.fixture, cls.rows,
         cls.mask, cls.hidden, cls.stats) = small_setup()
        with torch.no_grad():
            cls.actual = cls.module.forward(cls.hidden, cls.rows, cls.mask)
        cls.reference = reference_components(
            cls.module, cls.table, cls.hidden, cls.rows, cls.mask)

    def test_fp32_adapter_bitwise_matches_actual_forward(self):
        _, output, u, gate, _ = adapt(
            self.module, self.table, "fp32", self.hidden, self.rows,
            self.mask)
        self.assertTrue(torch.equal(output, self.actual))
        self.assertTrue(torch.allclose(output, self.actual,
                                       atol=ATOL, rtol=RTOL))
        self.assertTrue(torch.equal(u, self.reference["u"]))
        self.assertTrue(torch.equal(gate, self.reference["gate"]))

    def test_quantized_adapter_matches_dequantized_reference(self):
        for mode in ("int8", "int4"):
            encoded, output, u, gate, _ = adapt(
                self.module, self.table, mode, self.hidden, self.rows,
                self.mask)
            reference_table = PackedTable(encoded.data).materialize()
            reference = reference_components(
                self.module, reference_table, self.hidden, self.rows,
                self.mask)
            self.assertTrue(torch.equal(output, reference["output"]))
            self.assertTrue(torch.equal(u, reference["u"]))
            self.assertTrue(torch.equal(gate, reference["gate"]))
            self.assertTrue(torch.allclose(
                output, reference["output"], atol=ATOL, rtol=RTOL))
            difference = (reference_table - self.table).abs()
            self.assertGreater(float(difference.max()), 0.0)

    def test_row_error_bound_and_masked_hidden(self):
        for mode in ("int8", "int4"):
            encoded, output, _, _, _ = adapt(
                self.module, self.table, mode, self.hidden, self.rows,
                self.mask)
            reference_table = PackedTable(encoded.data).materialize()
            difference = (reference_table - self.table).abs()
            flat_diff = difference.reshape(-1, 32)
            flat_ref = reference_table.reshape(-1, 32)
            count = flat_ref.shape[0]
            scale_tensor = torch.tensor(
                struct.unpack_from(f"<{count}f", encoded.data, HEADER_BYTES),
                dtype=torch.float32)
            bound = 0.5 * scale_tensor + 4 * torch.finfo(
                torch.float32).eps * flat_ref.abs().amax(dim=1)
            self.assertTrue(bool((flat_diff.amax(dim=1) <= bound).all()))
            all_missing = ~self.mask.any(dim=(2, 3))
            self.assertTrue(torch.equal(output[all_missing],
                                        self.hidden[all_missing]))
            self.assertTrue(bool(torch.isfinite(output).all()))

    def test_missing_and_out_of_bounds_semantics(self):
        _, output, _, _, accounting = adapt(
            self.module, self.table, "int4", self.hidden, self.rows,
            self.mask)
        all_missing = ~self.mask.any(dim=(2, 3))
        self.assertTrue(bool(all_missing.any()))
        self.assertTrue(torch.equal(output[all_missing],
                                    self.hidden[all_missing]))
        self.assertLess(accounting["unique_rows"], int(self.mask.sum()))
        bad_rows = self.rows.clone()
        bad_rows[0, 1, 0, 0] = self.config.rows
        with self.assertRaises(ValueError):
            with torch.no_grad():
                PackedConditionalMemory(
                    self.module,
                    PackedTable(encode_table(self.table, "fp32").data),
                    "fp32").forward(self.hidden, bad_rows, None)

    def test_no_model_state_mutation(self):
        before = {name: value.detach().clone()
                  for name, value in self.module.state_dict().items()}
        stats = self.module.transaction_stats()
        handle = self.module.pending_handle
        for mode in ("fp32", "int8", "int4"):
            adapt(self.module, self.table, mode, self.hidden, self.rows,
                  self.mask)
        after = self.module.state_dict()
        for name, value in before.items():
            self.assertTrue(torch.equal(value, after[name]), name)
        self.assertEqual(self.module.transaction_stats(), stats)
        self.assertIs(self.module.pending_handle, handle)


class GraphTests(unittest.TestCase):
    def test_addresses_shared_and_causal_boundaries(self):
        config = memory_config(rows=64, seed=0)
        fixture = build_address_fixture("main")
        rows, mask, states, stats = address_plan(config, fixture)
        first = {key: value[:, :7] for key, value in fixture.items()}
        second = {key: value[:, 7:] for key, value in fixture.items()}
        from splot.conditional_memory import CausalMemoryAddresser
        addresser = CausalMemoryAddresser(config)
        rows1, mask1, states1, _ = addresser.advance_tensors(
            first["input_ids"], first["document_ids"],
            first["position_ids"], first["valid"],
            previous=(None, None))
        rows2, mask2, _, _ = addresser.advance_tensors(
            second["input_ids"], second["document_ids"],
            second["position_ids"], second["valid"], previous=states1)
        self.assertTrue(torch.equal(rows, torch.cat((rows1, rows2), dim=1)))
        self.assertTrue(torch.equal(mask, torch.cat((mask1, mask2), dim=1)))
        self.assertFalse(bool(mask[:, 0].any()))
        self.assertTrue(bool(mask[:, 1, 0].all()))
        self.assertFalse(bool(mask[:, 1, 1].any()))
        self.assertTrue(bool(mask[:, 2].all()))
        self.assertGreater(stats["duplicate_lookups"], 0)
        no_alias = address_plan(config, build_address_fixture("no_alias"))[3]
        self.assertEqual(no_alias["duplicate_lookups"], 0)
        changed = build_address_fixture("changed_future")
        changed_rows, changed_mask, _, _ = address_plan(config, changed)
        self.assertTrue(torch.equal(rows[:, :6], changed_rows[:, :6]))
        self.assertTrue(torch.equal(mask[:, :6], changed_mask[:, :6]))
        self.assertFalse(torch.equal(rows[:, 6], changed_rows[:, 6]))

    def test_serialization_determinism_and_fresh_process(self):
        table = build_table(0, 8, "normal", row_dim=8)
        digests = {}
        for mode in ("fp32", "int8", "int4"):
            first = encode_table(table, mode)
            second = encode_table(table.clone(), mode)
            self.assertEqual(first.data, second.data)
            self.assertEqual(first.sha256, second.sha256)
            digests[mode] = first.sha256
        code = (
            "from t0090_packed_memory import build_table, encode_table\n"
            "table=build_table(0,8,'normal',row_dim=8)\n"
            "for mode in ('fp32','int8','int4'):\n"
            "    print(mode, encode_table(table,mode).sha256)\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            str(ROOT / part) for part in ("src", "tools")))
        output = subprocess.check_output(
            [sys.executable, "-c", code], cwd=ROOT, env=env, text=True)
        observed = dict(line.split() for line in output.splitlines())
        self.assertEqual(observed, digests)

    def test_p0_tolerance_is_predeclared(self):
        self.assertEqual(ATOL, 1e-7)
        self.assertEqual(RTOL, 1e-6)
        encoded = encode_table(build_table(0, 5, "normal"), "fp32")
        parsed = parse_table(encoded.data)
        self.assertEqual(parsed.payload_bytes, 2 * 4 * 5 * 32 * 4)
        self.assertEqual(parsed.digest, encoded.meta.digest)


if __name__ == "__main__":
    unittest.main()
