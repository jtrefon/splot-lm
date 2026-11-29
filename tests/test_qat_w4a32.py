"""W4A32 expert-only QAT quantizer, packed format and model correctness tests."""
import copy
import dataclasses
import json
import math
import struct
import unittest

import torch

from optimizers import build_optimizer, build_semantic_partition, optimizer_state_inventory
from splot import DenseConfig, RecurrentConfig, SPLOTLM, training_objective
from splot import qat

QAT = {'enabled': True, 'policy': qat.POLICY, 'version': 1,
       'group_size': 64, 'selection': qat.SELECTION}


def tiny_config(algorithm='chunk64'):
    dense = DenseConfig(vocab_size=264, width=32, layers=8, q_heads=4,
                        kv_heads=2, head_dim=8, intermediate=64)
    return RecurrentConfig(dense=dense, gdn_algorithm=algorithm)


def tiny_model(algorithm='chunk64'):
    torch.manual_seed(42)
    return SPLOTLM(tiny_config(algorithm), expert_intermediate=32)


def inputs(length=96):
    ids = torch.randint(8, 264, (1, length))
    docs = torch.zeros(1, length, dtype=torch.long)
    pos = torch.arange(length).unsqueeze(0)
    valid = torch.ones(1, length, dtype=torch.bool)
    return ids, docs, pos, valid


def payload_parts(payload):
    header_len = struct.unpack('<I', payload[len(qat.MAGIC):len(qat.MAGIC) + 4])[0]
    start = len(qat.MAGIC) + 4
    return header_len, start, payload[start:start + header_len]


class QuantizerTests(unittest.TestCase):
    def test_zero_constant_tail_multirow_and_hand_codes(self):
        weight = torch.zeros(2, 67)
        weight[0, 0] = 7.0
        weight[0, 1] = 3.5
        weight[0, 2] = 1.5
        weight[0, 3] = 2.5
        weight[0, 4] = -7.0
        weight[1, :] = 0.0
        dequant, codes, scales = qat.quantize_weight(weight)
        self.assertEqual(tuple(dequant.shape), (2, 67))
        self.assertEqual(tuple(codes.shape), (2, 2, 64))
        self.assertEqual(tuple(scales.shape), (2, 2))
        self.assertEqual(codes[0, 0, :5].tolist(), [7, 4, 2, 2, -7])
        self.assertEqual(float(scales[0, 0]), 1.0)
        self.assertEqual(codes[1].abs().sum().item(), 0)
        self.assertEqual(float(scales[1, 0]), 1.0)
        self.assertEqual(float(scales[1, 1]), 1.0)
        self.assertEqual(codes[0, 1, 3:].abs().sum().item(), 0)
        self.assertTrue(torch.equal(dequant[:, 67 - 1], torch.zeros(2)))
        self.assertTrue(torch.isfinite(dequant).all())

    def test_invalid_inputs_and_underflow(self):
        with self.assertRaises(ValueError):
            qat.quantize_weight(torch.ones(64))
        with self.assertRaises(ValueError):
            qat.quantize_weight(torch.ones(2, 64, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            qat.quantize_weight(torch.tensor([[float('nan')] * 64]))
        with self.assertRaises(ValueError):
            qat.quantize_weight(torch.tensor([[float('inf')] * 64]))
        with self.assertRaises(ValueError):
            qat.quantize_weight(torch.full((1, 64), 1e-45))
        with self.assertRaises(ValueError):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                qat.quantize_weight(torch.ones(2, 64))

    def test_ste_gradient_and_scale_detached(self):
        weight = (torch.randn(2, 64) * 3).requires_grad_(True)
        upstream = torch.randn(2, 64)
        fake = qat.fake_quantize_weight(weight)
        fake.mul(upstream).sum().backward()
        self.assertTrue(torch.equal(weight.grad, upstream))
        _, _, scales = qat.quantize_weight(weight.detach())
        self.assertFalse(scales.requires_grad)

    def test_deterministic_repeat(self):
        weight = torch.randn(3, 129) * 2
        a = qat.quantize_weight(weight)
        b = qat.quantize_weight(weight)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))


class PackedTests(unittest.TestCase):
    def test_roundtrip_codes_scales_and_dequant(self):
        weights = {'b': torch.randn(3, 129), 'a': torch.randn(2, 64)}
        payload, metadata = qat.pack_quantized(weights.items())
        self.assertEqual(metadata['tensor_names'], ['a', 'b'])
        self.assertEqual(metadata['total_bytes'], len(payload))
        decoded = qat.unpack_packed(payload)
        self.assertEqual(decoded['metadata']['tensor_names'], ['a', 'b'])
        for name, weight in weights.items():
            deq, codes, scales = qat.quantize_weight(weight)
            row = decoded['tensors'][name]
            self.assertEqual(row['shape'], list(weight.shape))
            self.assertEqual(row['codes'], codes.reshape(-1).tolist())
            self.assertTrue(all(abs(x - y) == 0 for x, y in
                                zip(row['scales'], scales.reshape(-1).tolist())))
            decoded_deq = torch.tensor(row['dequant'], dtype=torch.float32).reshape(weight.shape)
            torch.testing.assert_close(decoded_deq, deq, rtol=0, atol=0)

    def test_malformed_artifacts_rejected(self):
        weight = torch.randn(1, 65)
        payload, metadata = qat.pack_quantized([('x', weight)])
        header_len, start, header = payload_parts(payload)
        code_start = start + header_len
        with self.assertRaises(ValueError):
            qat.unpack_packed(b'BADMAGIC' + payload[8:])
        with self.assertRaises(ValueError):
            qat.unpack_packed(payload[:-1])
        bad = bytearray(payload)
        bad[code_start] = (bad[code_start] & 0xF0) | 0x8
        with self.assertRaises(ValueError):
            qat.unpack_packed(bytes(bad))
        header_obj = json.loads(header)
        spaced = json.dumps(header_obj, sort_keys=True, separators=(', ', ': ')).encode()
        noncanonical = payload[:8] + struct.pack('<I', len(spaced)) + spaced + payload[code_start:]
        with self.assertRaises(ValueError):
            qat.unpack_packed(noncanonical)
        scale_start = code_start + metadata['code_bytes']
        bad = bytearray(payload)
        bad[scale_start:scale_start + 4] = struct.pack('<f', float('nan'))
        with self.assertRaises(ValueError):
            qat.unpack_packed(bytes(bad))
        # Tensor shape 1x65 => groups=2, tail=63. Code index 65 is first tail code.
        bad = bytearray(payload)
        pack_index = 65 // 2
        bad[code_start + pack_index] = (bad[code_start + pack_index] & 0x0F) | (1 << 4)
        with self.assertRaises(ValueError):
            qat.unpack_packed(bytes(bad))
        with self.assertRaises(ValueError):
            qat.pack_quantized([('x', weight), ('x', weight)])

    def test_state_report_metadata(self):
        model = tiny_model()
        state = qat.apply_expert_qat(model, QAT)
        report = state.report(sum(p.numel() for p in model.parameters()))
        self.assertEqual(report['inventory']['tensor_count'], 96)
        self.assertEqual(report['packed']['tensor_count'], 96)
        self.assertGreater(report['packed']['total_bytes'], 0)
        self.assertEqual(len(report['packed']['sha256']), 64)
        self.assertGreater(report['selected_fraction'], 0)
        self.assertLess(report['selected_fraction'], 1)
        state.remove()


class ModelQATTests(unittest.TestCase):
    def test_selected_inventory_and_unselected_path(self):
        base = tiny_model()
        model = tiny_model()
        ids_before = {name: id(p) for name, p in model.named_parameters()}
        state = qat.apply_expert_qat(model, QAT)
        ids_after = {name: id(p) for name, p in model.named_parameters()}
        self.assertEqual(ids_before, ids_after)
        self.assertEqual(set(base.state_dict()), set(model.state_dict()))
        self.assertEqual(len(state.selected), 96)
        names = [row['name'] for row in state.selected]
        self.assertTrue(all('.moe.experts.' in name for name in names))
        self.assertFalse(any('.shared.' in name or 'router' in name or 'embedding' in name
                             or 'offset_' in name or '.attn.' in name or '.norm.' in name
                             for name in names))
        x = torch.randn(2, 4, 32)
        with torch.no_grad():
            a = base.core[0].moe.shared(x)
            b = model.core[0].moe.shared(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        state.remove()

    def test_fake_quant_vs_independent_decode_forward(self):
        model = tiny_model().eval()
        state = qat.apply_expert_qat(model, QAT)
        payload, metadata = state.pack()
        decoded = qat.unpack_packed(payload)
        reference = tiny_model().eval()
        reference.load_state_dict(model.state_dict())
        modules = dict(reference.named_modules())
        for name, module in modules.items():
            if name in decoded['tensors']:
                row = decoded['tensors'][name]
                tensor = torch.tensor(row['dequant'], dtype=torch.float32).reshape(row['shape'])
                with torch.no_grad():
                    module.weight.copy_(tensor)
        inputs_ = inputs()
        with torch.no_grad():
            a = model(*inputs_, loops=2, readouts=(1, 2), offset2_depths=(1, 2))
            b = reference(*inputs_, loops=2, readouts=(1, 2), offset2_depths=(1, 2))
        delta = (a.logits[2] - b.logits[2]).double()
        rel = delta.norm().item() / max(b.logits[2].double().norm().item(), 1e-12)
        self.assertLessEqual(delta.abs().max().item(), 1e-5)
        self.assertLessEqual(rel, 1e-6)
        ra = {key: route.selected.cpu() for key, route in a.routing}
        rb = {key: route.selected.cpu() for key, route in b.routing}
        self.assertEqual(set(ra), set(rb))
        for key in ra:
            self.assertTrue(torch.equal(torch.sort(ra[key], -1).values,
                                        torch.sort(rb[key], -1).values))
        state.remove()

    def test_optimizer_partition_update_and_no_stale_cache(self):
        model = tiny_model().train()
        state = qat.apply_expert_qat(model, QAT)
        partition = build_semantic_partition(model)
        total = sum(p.numel() for p in model.parameters())
        self.assertEqual(partition.metadata['inventory_numel'], total)
        self.assertEqual(partition.metadata['groups']['muon']['numel'] +
                         partition.metadata['groups']['adamw']['numel'], total)
        self.assertEqual(len({id(p) for p in partition.muon + partition.adamw}), total and
                         len(partition.muon) + len(partition.adamw))
        opt, _ = build_optimizer(model, {'lr': .003, 'weight_decay': 0})
        inputs_ = inputs()
        out = model(*inputs_, loops=2, readouts=(1, 2), offset2_depths=(1, 2))
        from splot import ntp_loss
        logits = out.logits[2]
        labels = torch.randint(0, 264, (1, 96))
        loss = ntp_loss(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        before = model.core[0].moe.experts[0].gate.weight.detach().clone()
        opt.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        self.assertFalse(torch.equal(before, model.core[0].moe.experts[0].gate.weight))
        weight = model.core[0].moe.experts[1].gate.weight
        first = qat.quantize_weight(weight)[0]
        second = qat.quantize_weight(weight)[0]
        self.assertTrue(torch.equal(first, second))
        with torch.no_grad():
            weight.add_(0.5)
        changed = qat.quantize_weight(weight)[0]
        self.assertFalse(torch.equal(first, changed))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        state.remove()

    def test_rejects_unsupported_model_and_policy(self):
        with self.assertRaises(ValueError):
            qat.apply_expert_qat(tiny_model('scan'), QAT)
        with self.assertRaises(ValueError):
            qat.apply_expert_qat(tiny_model(), {'enabled': False})
        state = qat.apply_expert_qat(tiny_model(), QAT)
        state.remove()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    unittest.main(verbosity=2)
