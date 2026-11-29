"""Strict, deterministic W4A32 packed codec (Python standard library only).

This module deliberately has no project imports and no PyTorch dependency. It is
the independent decoder used to qualify artifacts produced by the QAT encoder;
the encoder here is the canonical byte producer for the same format.

Canonical format (version 1):

    magic ``SPW4A32\\x01``
    little-endian uint32 header length
    canonical JSON header (sorted keys, compact separators, ASCII)
    concatenated code blocks in header tensor order
    concatenated little-endian float32 scale blocks in header tensor order

Codes are row-major groups, low nibble first, signed two's complement, with
zero padding in the final nibble and zero tail codes. Scales are row-major
groups, little-endian float32. All counts are derived from logical shapes and
are checked before payload allocation or tensor materialization.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct

MAGIC = b'SPW4A32\x01'
FORMAT = 'splot-w4a32-packed'
POLICY = 'w4a32_group64_expert_only'
VERSION = 1
GROUP_SIZE = 64
CODE_ORDER = "row-major groups; low nibble first; signed two's complement; pad zero"
SCALE_ORDER = 'row-major groups; little-endian float32'
IDEAL_BITS_PER_WEIGHT = 4 + 32 / GROUP_SIZE

HEADER_FIELDS = frozenset({
    'code_order', 'format', 'group_size', 'policy', 'scale_order',
    'tensor_count', 'tensors', 'version',
})
TENSOR_FIELDS = frozenset({
    'code_bytes', 'groups', 'name', 'scale_bytes', 'shape', 'tail',
})

MAX_HEADER_BYTES = 8 * 1024 * 1024
MAX_TENSORS = 65_536
MAX_DIMENSION = 1_000_000
MAX_PARAMETERS = 200_000_000
MAX_PAYLOAD_BYTES = 1_500_000_000
MAX_NAME_BYTES = 255
MAX_SCALE = 3.4028234663852886e38 / 8.0
_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]*$')


def _fail(message):
    raise ValueError(message)


def _exact_int(value, label, *, minimum=None, maximum=None):
    if type(value) is not int:
        _fail(f'{label} must be an integer')
    if minimum is not None and value < minimum:
        _fail(f'{label} must be >= {minimum}')
    if maximum is not None and value > maximum:
        _fail(f'{label} must be <= {maximum}')
    return value


def _name(value):
    if type(value) is not str or not value:
        _fail('tensor name must be a nonempty string')
    try:
        encoded = value.encode('ascii', 'strict')
    except UnicodeEncodeError as exc:
        raise ValueError('tensor name must be ASCII') from exc
    if len(encoded) > MAX_NAME_BYTES:
        _fail('tensor name is too long')
    if not _NAME_RE.fullmatch(value) or value in ('.', '..') or '..' in value:
        _fail('tensor name is unsafe')
    return value


def _shape(value):
    if type(value) not in (list, tuple) or len(value) != 2:
        _fail('tensor shape must be a two-element sequence')
    out_features = _exact_int(value[0], 'tensor shape[0]', minimum=1,
                              maximum=MAX_DIMENSION)
    in_features = _exact_int(value[1], 'tensor shape[1]', minimum=1,
                             maximum=MAX_DIMENSION)
    if out_features * in_features > MAX_PARAMETERS:
        _fail('tensor parameter count exceeds limit')
    groups = math.ceil(in_features / GROUP_SIZE)
    tail = groups * GROUP_SIZE - in_features
    return out_features, in_features, groups, tail


def _derived_bytes(out_features, groups):
    code_bytes = math.ceil(out_features * groups * GROUP_SIZE / 2)
    scale_bytes = out_features * groups * 4
    return code_bytes, scale_bytes


def _pack_codes(codes, count):
    if not isinstance(codes, (list, tuple)):
        _fail('codes must be a sequence')
    if len(codes) != count:
        _fail('code count does not match shape/group')
    out = bytearray((count + 1) // 2)
    for index, value in enumerate(codes):
        if type(value) is not int:
            _fail('codes must be integers')
        if value < -7 or value > 7:
            _fail('codes must be in [-7, 7]')
        nibble = value & 0xF
        if index % 2 == 0:
            out[index // 2] = nibble
        else:
            out[index // 2] |= nibble << 4
    return bytes(out)


def _pack_scales(scales, count):
    if not isinstance(scales, (list, tuple)):
        _fail('scales must be a sequence')
    if len(scales) != count:
        _fail('scale count does not match shape/group')
    out = bytearray()
    for value in scales:
        if type(value) not in (int, float) or isinstance(value, bool):
            _fail('scales must be real numbers')
        number = float(value)
        if not math.isfinite(number) or number <= 0 or number > MAX_SCALE:
            _fail('invalid scale')
        try:
            out += struct.pack('<f', number)
        except (OverflowError, struct.error) as exc:
            raise ValueError('invalid scale') from exc
    return bytes(out)


def _check_tail(codes, out_features, groups, tail):
    if not tail:
        return
    for row in range(out_features):
        base = (row * groups + groups - 1) * GROUP_SIZE + (GROUP_SIZE - tail)
        if any(codes[base:base + tail]):
            _fail('nonzero tail code')


def encode_packed(entries):
    """Encode ``(name, shape, codes, scales)`` entries into canonical bytes.

    ``codes`` and ``scales`` are flat row-major group sequences, including the
    zero-padded final group. Entries are sorted by name. Returns
    ``(payload_bytes, metadata)`` without any raw tensor data.
    """
    items = []
    names = set()
    total_parameters = total_codes = total_scales = 0
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 4:
            _fail('each entry must be (name, shape, codes, scales)')
        name, shape, codes, scales = entry
        name = _name(name)
        if name in names:
            _fail('duplicate tensor name')
        names.add(name)
        out_features, in_features, groups, tail = _shape(shape)
        count = out_features * groups * GROUP_SIZE
        code_bytes, scale_bytes = _derived_bytes(out_features, groups)
        code_block = _pack_codes(codes, count)
        scale_block = _pack_scales(scales, out_features * groups)
        _check_tail(codes, out_features, groups, tail)
        total_parameters += out_features * in_features
        total_codes += code_bytes
        total_scales += scale_bytes
        if total_parameters > MAX_PARAMETERS:
            _fail('total parameter count exceeds limit')
        if total_codes + total_scales > MAX_PAYLOAD_BYTES:
            _fail('total payload exceeds limit')
        items.append((name, out_features, in_features, groups, tail, code_bytes,
                      scale_bytes, code_block, scale_block))
    if not items:
        _fail('at least one tensor is required')
    if len(items) > MAX_TENSORS:
        _fail('tensor count exceeds limit')
    items.sort(key=lambda item: item[0])
    header_tensors = []
    code_blocks = []
    scale_blocks = []
    for name, out_features, in_features, groups, tail, code_bytes, scale_bytes, \
            code_block, scale_block in items:
        header_tensors.append({
            'name': name,
            'shape': [out_features, in_features],
            'groups': groups,
            'tail': tail,
            'code_bytes': code_bytes,
            'scale_bytes': scale_bytes,
        })
        code_blocks.append(code_block)
        scale_blocks.append(scale_block)
    header = {
        'code_order': CODE_ORDER,
        'format': FORMAT,
        'group_size': GROUP_SIZE,
        'policy': POLICY,
        'scale_order': SCALE_ORDER,
        'tensor_count': len(items),
        'tensors': header_tensors,
        'version': VERSION,
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(',', ':'),
                              ensure_ascii=True).encode('utf-8')
    if len(header_bytes) > MAX_HEADER_BYTES:
        _fail('header exceeds limit')
    payload = MAGIC + struct.pack('<I', len(header_bytes)) + header_bytes + \
        b''.join(code_blocks) + b''.join(scale_blocks)
    if len(payload) > MAX_PAYLOAD_BYTES:
        _fail('payload exceeds limit')
    metadata = {
        'format': FORMAT,
        'version': VERSION,
        'policy': POLICY,
        'group_size': GROUP_SIZE,
        'tensor_count': len(items),
        'tensor_names': [item[0] for item in items],
        'tensors': header_tensors,
        'selected_parameter_numel': total_parameters,
        'header_bytes': len(header_bytes),
        'code_bytes': total_codes,
        'scale_bytes': total_scales,
        'total_bytes': len(payload),
        'ideal_bits_per_weight': IDEAL_BITS_PER_WEIGHT,
        'ideal_selected_bytes': math.ceil(total_parameters * IDEAL_BITS_PER_WEIGHT / 8),
        'sha256': hashlib.sha256(payload).hexdigest(),
    }
    return payload, metadata


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail('duplicate JSON key in header')
        result[key] = value
    return result


def _json_constant(value):
    _fail(f'non-finite JSON constant in header: {value}')


def _parse_header(raw):
    if not raw:
        _fail('empty W4A32 header')
    try:
        header = json.loads(raw.decode('utf-8'), object_pairs_hook=_json_pairs,
                            parse_constant=_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('invalid W4A32 header') from exc
    if type(header) is not dict:
        _fail('W4A32 header must be an object')
    canonical = json.dumps(header, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=True).encode('utf-8')
    if canonical != raw:
        _fail('noncanonical W4A32 header')
    if set(header) != HEADER_FIELDS:
        _fail('invalid W4A32 header fields')
    if header['format'] != FORMAT or type(header['format']) is not str:
        _fail('unsupported W4A32 format')
    if type(header['version']) is not int or header['version'] != VERSION:
        _fail('unsupported W4A32 version')
    if type(header['group_size']) is not int or header['group_size'] != GROUP_SIZE:
        _fail('unsupported W4A32 group size')
    if type(header['policy']) is not str or header['policy'] != POLICY:
        _fail('unsupported W4A32 policy')
    if type(header['code_order']) is not str or header['code_order'] != CODE_ORDER:
        _fail('unsupported W4A32 code order')
    if type(header['scale_order']) is not str or header['scale_order'] != SCALE_ORDER:
        _fail('unsupported W4A32 scale order')
    if type(header['tensor_count']) is not int:
        _fail('tensor count must be an integer')
    tensor_count = _exact_int(header['tensor_count'], 'tensor count', minimum=1,
                              maximum=MAX_TENSORS)
    tensors = header['tensors']
    if type(tensors) is not list or tensor_count != len(tensors):
        _fail('invalid W4A32 tensor count')
    specs = []
    names = []
    total_parameters = total_codes = total_scales = 0
    for item in tensors:
        if type(item) is not dict or set(item) != TENSOR_FIELDS:
            _fail('invalid W4A32 tensor metadata fields')
        name = _name(item['name'])
        names.append(name)
        out_features, in_features, groups, tail = _shape(item['shape'])
        expected_groups = _exact_int(item['groups'], 'groups', minimum=1,
                                     maximum=math.ceil(MAX_DIMENSION / GROUP_SIZE))
        expected_tail = _exact_int(item['tail'], 'tail', minimum=0,
                                   maximum=GROUP_SIZE - 1)
        code_bytes = _exact_int(item['code_bytes'], 'code bytes', minimum=1,
                                maximum=MAX_PAYLOAD_BYTES)
        scale_bytes = _exact_int(item['scale_bytes'], 'scale bytes', minimum=4,
                                 maximum=MAX_PAYLOAD_BYTES)
        if expected_groups != groups or expected_tail != tail:
            _fail('invalid W4A32 tensor dimensions/group')
        expected_codes, expected_scales = _derived_bytes(out_features, groups)
        if code_bytes != expected_codes or scale_bytes != expected_scales:
            _fail('invalid W4A32 tensor byte counts')
        total_parameters += out_features * in_features
        total_codes += code_bytes
        total_scales += scale_bytes
        if total_parameters > MAX_PARAMETERS:
            _fail('total parameter count exceeds limit')
        if total_codes + total_scales > MAX_PAYLOAD_BYTES:
            _fail('total payload exceeds limit')
        specs.append({'name': name, 'shape': [out_features, in_features],
                      'groups': groups, 'tail': tail, 'code_bytes': code_bytes,
                      'scale_bytes': scale_bytes})
    if names != sorted(names) or len(names) != len(set(names)):
        _fail('tensor names must be sorted and unique')
    return header, specs, total_codes, total_scales


def _nibble_unpack(raw, count):
    expected = (count + 1) // 2
    if len(raw) != expected:
        _fail('W4A32 packed code byte count mismatch')
    codes = [0] * count
    for index, byte in enumerate(raw):
        for slot, nibble in enumerate((byte & 0xF, byte >> 4)):
            position = 2 * index + slot
            if position >= count:
                if nibble != 0:
                    _fail('nonzero W4A32 final pad nibble')
                continue
            value = nibble if nibble < 8 else nibble - 16
            if value == -8:
                _fail('invalid W4A32 code -8')
            codes[position] = value
    return codes


def _scale_values(raw, count):
    if len(raw) != count * 4:
        _fail('W4A32 packed scale byte count mismatch')
    values = list(struct.unpack('<' + 'f' * count, raw))
    for value in values:
        if not math.isfinite(value) or value <= 0 or value > MAX_SCALE:
            _fail('invalid W4A32 scale')
    return values


def _materialize(codes, scales, out_features, in_features, groups):
    dequant = []
    for row in range(out_features):
        for column in range(in_features):
            value = codes[row * groups * GROUP_SIZE + column] * \
                scales[row * groups + column // GROUP_SIZE]
            if not math.isfinite(value):
                _fail('W4A32 dequantization overflow')
            packed = struct.pack('<f', value)
            dequant.append(struct.unpack('<f', packed)[0])
    return dequant


def _decode(data, *, materialize):
    if not isinstance(data, (bytes, bytearray)):
        _fail('W4A32 packed payload must be bytes')
    if len(data) > MAX_PAYLOAD_BYTES:
        _fail('W4A32 payload exceeds limit')
    prefix = len(MAGIC) + 4
    if len(data) < prefix or data[:len(MAGIC)] != MAGIC:
        _fail('invalid W4A32 magic')
    header_len = struct.unpack('<I', data[len(MAGIC):prefix])[0]
    if header_len < 2 or header_len > MAX_HEADER_BYTES:
        _fail('invalid W4A32 header length')
    end = prefix + header_len
    if end > len(data):
        _fail('truncated W4A32 header')
    header, specs, code_total, scale_total = _parse_header(data[prefix:end])
    if len(data) != end + code_total + scale_total:
        _fail('truncated or oversized W4A32 payload')
    code_data = data[end:end + code_total]
    scale_data = data[end + code_total:]
    result = {
        'metadata': {
            'format': header['format'],
            'version': header['version'],
            'policy': header['policy'],
            'group_size': header['group_size'],
            'tensor_count': header['tensor_count'],
            'tensor_names': [spec['name'] for spec in specs],
            'header_bytes': header_len,
            'code_bytes': code_total,
            'scale_bytes': scale_total,
            'total_bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
        },
        'tensors': {},
    }
    code_offset = scale_offset = 0
    for spec in specs:
        code_bytes = spec['code_bytes']
        scale_bytes = spec['scale_bytes']
        codes = _nibble_unpack(code_data[code_offset:code_offset + code_bytes],
                               spec['shape'][0] * spec['groups'] * GROUP_SIZE)
        code_offset += code_bytes
        scales = _scale_values(scale_data[scale_offset:scale_offset + scale_bytes],
                               spec['shape'][0] * spec['groups'])
        scale_offset += scale_bytes
        _check_tail(codes, spec['shape'][0], spec['groups'], spec['tail'])
        row = {'shape': list(spec['shape']), 'groups': spec['groups'],
               'tail': spec['tail'], 'codes': codes, 'scales': scales}
        if materialize:
            row['dequant'] = _materialize(codes, scales, spec['shape'][0],
                                          spec['shape'][1], spec['groups'])
        result['tensors'][spec['name']] = row
    return result


def validate_packed(data):
    """Strictly validate an artifact and return metadata without dequantizing.

    This still decodes every code and scale to enforce canonical bytes, invalid
    codes/scales, tail zeroes and the final pad nibble.
    """
    return _decode(data, materialize=False)['metadata']


def unpack_packed(data):
    """Strictly decode an artifact into metadata, codes, scales and dequant."""
    return _decode(data, materialize=True)
