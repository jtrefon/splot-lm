"""Opt-in expert-first W4A32 fake-quantization for the FP32 chunk64 SPLOT path.

This module is intentionally experimental. It quantizes only physical routed
expert gate/up/down Linear weights for forward evaluation, retaining FP32
master parameters and identity straight-through gradients. It is not a native
INT4 kernel, does not reduce optimizer/master storage, and is not a default.

Packed artifacts use a deterministic nibble format and can be decoded without
PyTorch by ``unpack_packed`` (json/struct/math only in the decoder).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import types
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

POLICY = 'w4a32_group64_expert_only'
VERSION = 1
GROUP_SIZE = 64
SELECTION = 'routed_experts'
MAGIC = b'SPW4A32\x01'
IDEAL_BITS_PER_WEIGHT = 4 + 32 / GROUP_SIZE


def validate_policy(value):
    if not isinstance(value, dict):
        raise ValueError('qat must be an object')
    required = {'enabled', 'policy', 'version', 'group_size', 'selection'}
    if set(value) != required:
        raise ValueError(f'qat fields must be exactly {sorted(required)}')
    if value['enabled'] is not True:
        raise ValueError('qat.enabled must be true; omit qat for legacy behavior')
    if value['policy'] != POLICY:
        raise ValueError(f'qat.policy must be {POLICY}')
    if type(value['version']) is not int or value['version'] != VERSION:
        raise ValueError('qat.version must be 1')
    if type(value['group_size']) is not int or value['group_size'] != GROUP_SIZE:
        raise ValueError('qat.group_size must be 64')
    if value['selection'] != SELECTION:
        raise ValueError(f'qat.selection must be {SELECTION}')
    return dict(value)


def _check_weight(weight):
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError('W4A32 requires a 2-D weight')
    if weight.dtype != torch.float32:
        raise ValueError('W4A32 requires FP32 master weights')
    if torch.is_autocast_enabled(weight.device.type):
        raise ValueError('W4A32 requires autocast to be disabled')
    if not bool(torch.isfinite(weight).all()):
        raise ValueError('W4A32 rejects NaN/Inf weights')


def quantize_weight(weight, *, group_size=GROUP_SIZE):
    """Return FP32 dequantized values, int8 codes and FP32 group scales.

    The scale is detached by construction; this function is a no-grad oracle.
    """
    _check_weight(weight)
    if group_size != GROUP_SIZE:
        raise ValueError('unsupported W4A32 group size')
    out_features, in_features = weight.shape
    groups = math.ceil(in_features / group_size)
    tail = groups * group_size - in_features
    with torch.no_grad():
        padded = F.pad(weight, (0, tail))
        grouped = padded.reshape(out_features, groups, group_size)
        max_abs = grouped.abs().amax(-1)
        zero = max_abs.eq(0)
        scale = max_abs / 7.0
        if bool(((~zero) & ((scale == 0) | ~torch.isfinite(scale))).any()):
            raise ValueError('W4A32 nonzero group has zero/nonfinite scale')
        scale = torch.where(zero, torch.ones_like(scale), scale)
        codes = torch.round(grouped / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int8)
        dequant = (codes.to(torch.float32) * scale.unsqueeze(-1)).reshape(
            out_features, groups * group_size)[:, :in_features]
    return dequant.contiguous(), codes.contiguous(), scale.contiguous()


def fake_quantize_weight(weight, *, group_size=GROUP_SIZE):
    """Identity-STE W4A32 weight used in the forward path."""
    dequant, _, _ = quantize_weight(weight, group_size=group_size)
    return weight + (dequant - weight).detach()


def _nibble_pack(codes):
    flat = codes.reshape(-1).to(torch.int16).cpu().tolist()
    out = bytearray()
    for i in range(0, len(flat), 2):
        lo = int(flat[i])
        hi = int(flat[i + 1]) if i + 1 < len(flat) else 0
        for value in (lo, hi):
            if value < -7 or value > 7:
                raise ValueError('W4A32 packed codes must be in [-7, 7]')
        out.append((lo & 0xF) | ((hi & 0xF) << 4))
    return bytes(out)


def _nibble_unpack(data, count):
    if len(data) != (count + 1) // 2:
        raise ValueError('W4A32 packed code byte count mismatch')
    codes = []
    for byte in data:
        for nibble in (byte & 0xF, byte >> 4):
            value = nibble if nibble < 8 else nibble - 16
            if value == -8:
                raise ValueError('W4A32 invalid code -8')
            codes.append(value)
    return codes[:count]


def pack_quantized(entries: Iterable[tuple[str, torch.Tensor]], *, group_size=GROUP_SIZE):
    """Encode ordered named tensors into the deterministic W4A32 artifact.

    Returns ``(bytes, metadata)``. No raw tensor is included in metadata.
    """
    if group_size != GROUP_SIZE:
        raise ValueError('unsupported W4A32 group size')
    items = list(entries)
    names = [name for name, _ in items]
    if len(names) != len(set(names)) or not names:
        raise ValueError('W4A32 requires unique nonempty tensor names')
    items = sorted(items, key=lambda item: item[0])
    header_tensors = []
    code_blocks = []
    scale_blocks = []
    total_codes = total_scales = 0
    total_parameters = 0
    for name, weight in items:
        dequant, codes, scales = quantize_weight(weight, group_size=group_size)
        out_features, in_features = weight.shape
        groups = math.ceil(in_features / group_size)
        tail = groups * group_size - in_features
        if tail:
            for row in range(out_features):
                if int(codes[row, groups - 1, group_size - tail:].abs().sum()):
                    raise ValueError('W4A32 tail codes must be zero')
        code_bytes = _nibble_pack(codes)
        scale_bytes = b''.join(struct.pack('<f', float(value))
                               for value in scales.reshape(-1).cpu().tolist())
        header_tensors.append({
            'name': name, 'shape': [out_features, in_features], 'groups': groups,
            'tail': tail, 'code_bytes': len(code_bytes),
            'scale_bytes': len(scale_bytes),
        })
        code_blocks.append(code_bytes)
        scale_blocks.append(scale_bytes)
        total_codes += len(code_bytes)
        total_scales += len(scale_bytes)
        total_parameters += out_features * in_features
    header = {
        'code_order': 'row-major groups; low nibble first; signed two\'s complement; pad zero',
        'format': 'splot-w4a32-packed',
        'group_size': group_size,
        'policy': POLICY,
        'scale_order': 'row-major groups; little-endian float32',
        'tensor_count': len(items),
        'tensors': header_tensors,
        'version': VERSION,
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(',', ':'),
                              ensure_ascii=True).encode('utf-8')
    payload = MAGIC + struct.pack('<I', len(header_bytes)) + header_bytes + \
        b''.join(code_blocks) + b''.join(scale_blocks)
    metadata = {
        'format': 'splot-w4a32-packed', 'version': VERSION, 'policy': POLICY,
        'group_size': group_size, 'tensor_count': len(items),
        'tensor_names': [item['name'] for item in header_tensors],
        'tensors': header_tensors,
        'selected_parameter_numel': total_parameters,
        'header_bytes': len(header_bytes),
        'code_bytes': total_codes, 'scale_bytes': total_scales,
        'total_bytes': len(payload),
        'ideal_bits_per_weight': IDEAL_BITS_PER_WEIGHT,
        'ideal_selected_bytes': math.ceil(total_parameters * IDEAL_BITS_PER_WEIGHT / 8),
        'sha256': hashlib.sha256(payload).hexdigest(),
    }
    return payload, metadata


def unpack_packed(data):
    """Independent stdlib-only decoder for the W4A32 packed artifact.

    Returns metadata plus, per tensor, logical shape, padded codes, scales and
    FP32-rounded dequantized logical values. It deliberately does not use
    torch; ``qat`` tests compare its output to the fake-quantized tensors.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError('W4A32 packed payload must be bytes')
    data = bytes(data)
    if len(data) < len(MAGIC) + 4 or data[:len(MAGIC)] != MAGIC:
        raise ValueError('invalid W4A32 magic')
    header_len = struct.unpack('<I', data[len(MAGIC):len(MAGIC) + 4])[0]
    start = len(MAGIC) + 4
    end = start + header_len
    if end > len(data):
        raise ValueError('truncated W4A32 header')
    header_raw = data[start:end]
    try:
        header = json.loads(header_raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('invalid W4A32 header') from exc
    canonical = json.dumps(header, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=True).encode('utf-8')
    if canonical != header_raw:
        raise ValueError('noncanonical W4A32 header')
    required = {'code_order', 'format', 'group_size', 'policy', 'scale_order',
                'tensor_count', 'tensors', 'version'}
    if set(header) != required:
        raise ValueError('invalid W4A32 header fields')
    if header['format'] != 'splot-w4a32-packed' or header['version'] != VERSION:
        raise ValueError('unsupported W4A32 format/version')
    if header['policy'] != POLICY or header['group_size'] != GROUP_SIZE:
        raise ValueError('unsupported W4A32 policy/group')
    tensors = header['tensors']
    if type(tensors) is not list or header['tensor_count'] != len(tensors):
        raise ValueError('invalid W4A32 tensor count')
    names = [item.get('name') for item in tensors]
    if not names or len(names) != len(set(names)):
        raise ValueError('invalid or duplicate W4A32 tensor names')
    code_payload = data[end:]
    code_total = sum(int(item['code_bytes']) for item in tensors)
    scale_total = sum(int(item['scale_bytes']) for item in tensors)
    if len(code_payload) != code_total + scale_total:
        raise ValueError('truncated or oversized W4A32 payload')
    code_data = code_payload[:code_total]
    scale_data = code_payload[code_total:]
    code_offset = scale_offset = 0
    result = {'metadata': {'format': header['format'], 'version': header['version'],
                           'policy': header['policy'], 'group_size': header['group_size'],
                           'tensor_count': header['tensor_count'],
                           'tensor_names': names,
                           'header_bytes': header_len, 'code_bytes': code_total,
                           'scale_bytes': scale_total, 'total_bytes': len(data),
                           'sha256': hashlib.sha256(data).hexdigest()},
              'tensors': {}}
    for item in tensors:
        try:
            name = item['name']
            out_features, in_features = (int(x) for x in item['shape'])
            groups = int(item['groups'])
            tail = int(item['tail'])
            code_bytes = int(item['code_bytes'])
            scale_bytes = int(item['scale_bytes'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('invalid W4A32 tensor metadata') from exc
        if (out_features < 1 or in_features < 1 or groups != math.ceil(in_features / GROUP_SIZE)
                or tail != groups * GROUP_SIZE - in_features
                or code_bytes != math.ceil(out_features * groups * GROUP_SIZE / 2)
                or scale_bytes != out_features * groups * 4):
            raise ValueError('invalid W4A32 tensor dimensions/byte counts')
        codes = _nibble_unpack(code_data[code_offset:code_offset + code_bytes],
                               out_features * groups * GROUP_SIZE)
        code_offset += code_bytes
        scales = list(struct.unpack('<' + 'f' * (out_features * groups),
                                    scale_data[scale_offset:scale_offset + scale_bytes]))
        scale_offset += scale_bytes
        if any(not math.isfinite(value) or value <= 0 for value in scales):
            raise ValueError('invalid W4A32 scale')
        if tail:
            for row in range(out_features):
                base = (row * groups + groups - 1) * GROUP_SIZE
                if any(codes[base + GROUP_SIZE - tail:base + GROUP_SIZE]):
                    raise ValueError('nonzero W4A32 tail code')
        dequant = []
        for row in range(out_features):
            for col in range(in_features):
                index = row * groups * GROUP_SIZE + col
                value = codes[index] * scales[row * groups + col // GROUP_SIZE]
                dequant.append(struct.unpack('<f', struct.pack('<f', value))[0])
        result['tensors'][name] = {
            'shape': [out_features, in_features], 'groups': groups, 'tail': tail,
            'codes': codes, 'scales': scales, 'dequant': dequant,
        }
    return result


@dataclass
class QATState:
    policy: dict
    selected: list
    restore: list

    def inventory(self):
        return {
            'policy': self.policy,
            'tensor_count': len(self.selected),
            'parameter_numel': sum(item['numel'] for item in self.selected),
            'tensors': [{'name': item['name'], 'shape': list(item['shape']),
                         'numel': item['numel']} for item in sorted(
                             self.selected, key=lambda item: item['name'])],
        }

    def selected_weights(self):
        return [(item['name'], item['module'].weight) for item in
                sorted(self.selected, key=lambda item: item['name'])]

    def pack(self):
        return pack_quantized(self.selected_weights())

    def report(self, total_parameters):
        payload, metadata = self.pack()
        inventory = self.inventory()
        whole_ideal = math.ceil(total_parameters * IDEAL_BITS_PER_WEIGHT / 8)
        return {
            'policy': self.policy, 'inventory': inventory,
            'packed': metadata,
            'selected_fraction': inventory['parameter_numel'] / max(1, total_parameters),
            'whole_model_parameter_numel': total_parameters,
            'whole_model_ideal_bytes_if_all_w4a32': whole_ideal,
            'artifact_bytes_private': len(payload),
            'note': 'Fake quantization only; no native INT4 kernel, deployed memory or speed claim.',
        }

    def remove(self):
        for module, original in self.restore:
            module.forward = original
        self.restore = []


def apply_expert_qat(model, policy):
    """Wrap all physical routed-expert gate/up/down linears exactly once."""
    policy = validate_policy(policy)
    if getattr(getattr(model, 'config', None), 'gdn_algorithm', None) != 'chunk64':
        raise ValueError('QAT requires the FP32 chunk64 SPLOT configuration')
    selected = []
    restore = []
    for block_index, block in enumerate(getattr(model, 'core', ())):
        moe = getattr(block, 'moe', None)
        if moe is None or not hasattr(moe, 'experts'):
            continue
        for expert_index, expert in enumerate(moe.experts):
            for attribute in ('gate', 'up', 'down'):
                linear = getattr(expert, attribute, None)
                if not isinstance(linear, nn.Linear):
                    raise ValueError(f'missing routed expert linear: {block_index}/{expert_index}/{attribute}')
                if linear.weight.dtype != torch.float32:
                    raise ValueError('QAT requires FP32 routed-expert master weights')
                name = f'core.{block_index}.moe.experts.{expert_index}.{attribute}'
                original = linear.forward
                def forward(module, x, _orig=original):
                    return F.linear(x, fake_quantize_weight(module.weight), module.bias)
                linear.forward = types.MethodType(forward, linear)
                restore.append((linear, original))
                selected.append({'name': name, 'module': linear,
                                 'shape': tuple(linear.weight.shape),
                                 'numel': linear.weight.numel()})
    if not selected:
        raise ValueError('no routed expert linears selected for QAT')
    return QATState(policy=policy, selected=selected, restore=restore)
