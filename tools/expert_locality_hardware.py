"""T0047 hardware-only recovery using saved T0045 activation samples.

No model, no forward pass and no diagnostic validation block is executed. The
entrypoint loads the exact P checkpoint, packed artifact and saved activations,
then performs the bounded 12-expert x 3-format x 6-run CUDA microbenchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import struct
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from splot import qat_codec

FIRST_EXPERTS = [(block, expert) for block in range(4) for expert in range(8)][:12]
FORMATS = ('fp32_h2d_gemm', 'packed_cpu_decode_fp32_h2d_gemm',
           'packed_device_decode_gemm')
MAX_EXTRA = 2 * 1024 ** 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def summary(values):
    values = list(values)
    return {'n': len(values), 'min': min(values), 'median': statistics.median(values),
            'mean': statistics.mean(values), 'max': max(values)}


def parse_packed(payload):
    qat_codec.validate_packed(payload)
    prefix = len(qat_codec.MAGIC) + 4
    header_len = struct.unpack('<I', payload[len(qat_codec.MAGIC):prefix])[0]
    header = json.loads(payload[prefix:prefix + header_len].decode('utf-8'))
    code_start = prefix + header_len
    code_total = sum(item['code_bytes'] for item in header['tensors'])
    scale_start = code_start + code_total
    records = {}
    code_offset = scale_offset = 0
    for item in header['tensors']:
        code = payload[code_start + code_offset:code_start + code_offset + item['code_bytes']]
        scale = payload[scale_start + scale_offset:scale_start + scale_offset + item['scale_bytes']]
        records[item['name']] = {
            'shape': list(item['shape']), 'groups': item['groups'],
            'code_bytes': code, 'scale_bytes': scale,
            'code_nbytes': item['code_bytes'], 'scale_nbytes': item['scale_bytes'],
        }
        code_offset += item['code_bytes']
        scale_offset += item['scale_bytes']
    if scale_start + scale_offset != len(payload):
        raise ValueError('packed payload layout mismatch')
    return header, records


def decode_cpu(record):
    out_features, in_features = record['shape']
    count = out_features * record['groups'] * qat_codec.GROUP_SIZE
    codes = qat_codec._nibble_unpack(record['code_bytes'], count)
    scales = qat_codec._scale_values(record['scale_bytes'], out_features * record['groups'])
    values = qat_codec._materialize(codes, scales, out_features, in_features,
                                   record['groups'])
    return torch.tensor(values, dtype=torch.float32).reshape(out_features, in_features)


def decode_device_tensors(raw, scales, shape, groups):
    out_features, in_features = shape
    count = out_features * groups * qat_codec.GROUP_SIZE
    codes = torch.empty(raw.numel() * 2, dtype=torch.int8, device=raw.device)
    codes[0::2] = (raw & 0xF).to(torch.int8)
    codes[1::2] = (raw >> 4).to(torch.int8)
    codes = torch.where(codes >= 8, codes - 16, codes)
    codes = codes[:count].to(torch.float32).reshape(
        out_features, groups, qat_codec.GROUP_SIZE)
    values = (codes * scales.reshape(out_features, groups)[..., None]).reshape(
        out_features, groups * qat_codec.GROUP_SIZE)[:, :in_features]
    return values.contiguous()


def expert_forward(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _weights(state, block, expert):
    prefix = f'core.{block}.moe.experts.{expert}'
    return [state[f'{prefix}.{name}.weight'].detach().float().contiguous()
            for name in ('gate', 'up', 'down')]


def _raw(records, block, expert):
    return [records[f'core.{block}.moe.experts.{expert}.{name}']
            for name in ('gate', 'up', 'down')]


def _prepare_device_host(records):
    values = []
    for record in records:
        code = torch.tensor(list(record['code_bytes']), dtype=torch.uint8)
        scale = torch.tensor(list(struct.unpack(
            '<' + 'f' * (record['shape'][0] * record['groups']),
            record['scale_bytes'])), dtype=torch.float32)
        values.append((code, scale))
    return values


def _measure_one(x, source, ref, kind, device, raw_host=None, decode_cpu_ms=0.0):
    wall_start = time.perf_counter()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    transfer_end = torch.cuda.Event(enable_timing=True)
    decode_end = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    if kind in ('fp32', 'cpu_decode'):
        gate = source[0].to(device, non_blocking=False)
        up = source[1].to(device, non_blocking=False)
        down = source[2].to(device, non_blocking=False)
        transfer_end.record()
        decode_end.record()
        decode_ms = 0.0
    else:
        (code_gate, scale_gate), (code_up, scale_up), (code_down, scale_down) = raw_host
        code_gate = code_gate.to(device); scale_gate = scale_gate.to(device)
        code_up = code_up.to(device); scale_up = scale_up.to(device)
        code_down = code_down.to(device); scale_down = scale_down.to(device)
        transfer_end.record()
        gate = decode_device_tensors(code_gate, scale_gate, source[0].shape,
                                     source[0].shape[1] // 64)
        up = decode_device_tensors(code_up, scale_up, source[1].shape,
                                   source[1].shape[1] // 64)
        down = decode_device_tensors(code_down, scale_down, source[2].shape,
                                     source[2].shape[1] // 64)
        decode_end.record()
        decode_ms = 0.0
    out = expert_forward(x, gate, up, down)
    end.record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - wall_start) * 1000
    transfer_ms = start.elapsed_time(transfer_end)
    if kind == 'device':
        decode_ms = transfer_end.elapsed_time(decode_end)
    compute_ms = decode_end.elapsed_time(end)
    error = (out.detach().cpu() - ref).abs()
    tolerance = 1e-5 + 1e-5 * ref.abs()
    max_abs = float(error.max())
    return {'transfer_ms': transfer_ms, 'decode_gpu_ms': decode_ms,
            'decode_cpu_ms': decode_cpu_ms, 'compute_ms': compute_ms,
            'wall_ms': wall_ms, 'wall_total_ms': wall_ms + decode_cpu_ms,
            'max_abs': max_abs,
            'within_elementwise_tolerance': bool((error <= tolerance).all()),
            'finite': bool(torch.isfinite(out).all()),
            'output_rows': int(out.shape[0])}


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint)
    artifact = Path(args.artifact)
    activation = Path(args.activation)
    checkpoint_bytes = checkpoint.read_bytes()
    if len(checkpoint_bytes) != args.checkpoint_bytes or sha(checkpoint) != args.checkpoint_sha:
        raise ValueError('P checkpoint identity mismatch')
    if artifact.stat().st_size != args.artifact_bytes or sha(artifact) != args.artifact_sha:
        raise ValueError('P packed artifact identity mismatch')
    if activation.stat().st_size != args.activation_bytes or sha(activation) != args.activation_sha:
        raise ValueError('activation sample identity mismatch')
    payload = artifact.read_bytes()
    header, records = parse_packed(payload)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['identity']['commit'] != args.checkpoint_commit:
        raise ValueError('P checkpoint source commit mismatch')
    samples = torch.load(activation, map_location='cpu', weights_only=True)
    expected_keys = {f'{b}/{e}' for b, e in FIRST_EXPERTS}
    if set(samples) != expected_keys:
        raise ValueError('activation expert inventory mismatch')
    if any(sample.ndim != 2 or sample.shape[0] > 16 or sample.shape[1] != 384
           for sample in samples.values()):
        raise ValueError('activation sample shape/row bound mismatch')
    device = torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = int(torch.cuda.memory_allocated(device))
    partial_path = out / 'hardware-partial.json'
    if args.resume:
        if not partial_path.is_file():
            raise ValueError('resume requested without hardware-partial.json')
        report = json.loads(partial_path.read_text())
        if (report.get('checkpoint_sha256') != args.checkpoint_sha
                or report.get('packed_sha256') != args.artifact_sha
                or report.get('activation_sha256') != args.activation_sha):
            raise ValueError('resume identity mismatch')
        report['resumed_from_partial'] = True
    else:
        report = {'status': 'passed', 'checkpoint': str(checkpoint.name),
                  'checkpoint_sha256': args.checkpoint_sha,
                  'packed_sha256': args.artifact_sha,
                  'activation_sha256': args.activation_sha,
                  'experts': [f'{b}/{e}' for b, e in FIRST_EXPERTS],
                  'formats': list(FORMATS), 'measured_iterations': 0,
                  'total_iterations': 0, 'host_memory': 'pageable; pinned not measured',
                  'device_decode_verified': False,
                  'per_element_tolerance': '1e-5 + 1e-5*abs(reference)',
                  'extra_peak_limit_bytes': MAX_EXTRA, 'rows': []}
    completed = {(row['expert'], row['format']) for row in report['rows']}
    # Weight-level master-vs-decoded approximation, aggregate only.
    for block, expert in FIRST_EXPERTS:
        master = _weights(state['model'], block, expert)
        raw = _raw(records, block, expert)
        decoded = [decode_cpu(record) for record in raw]
        device_check = 0.0
        for record, ref_cpu in zip(raw, decoded):
            code = torch.tensor(list(record['code_bytes']), dtype=torch.uint8, device=device)
            scale = torch.tensor(list(struct.unpack(
                '<' + 'f' * (record['shape'][0] * record['groups']),
                record['scale_bytes'])), dtype=torch.float32, device=device)
            value = decode_device_tensors(code, scale, record['shape'], record['groups'])
            device_check = max(device_check,
                               float((value.detach().cpu() - ref_cpu).abs().max()))
        if device_check > 1e-6:
            report['status'] = 'blocked'
            report['reason'] = 'device decode does not match strict CPU decoder'
            report['device_decode_max_abs'] = device_check
            (out / 'hardware.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
            return 2
        report['device_decode_verified'] = True
        x_cpu = samples[f'{block}/{expert}'].float().contiguous()
        x = x_cpu.to(device)
        ref_master = expert_forward(x_cpu, *master)
        ref_dequant = expert_forward(x_cpu, *decoded)
        weight_master_minus_dequant = max(
            float((m - d).abs().max()) for m, d in zip(master, decoded))
        raw_host = _prepare_device_host(raw)
        for fmt in FORMATS:
            if (f'{block}/{expert}', fmt) in completed:
                continue
            if fmt == 'fp32_h2d_gemm':
                source = master
                ref = ref_master
                transfer_bytes = sum(value.numel() * 4 for value in master)
                host_bytes = transfer_bytes
                kind = 'fp32'
            elif fmt == 'packed_cpu_decode_fp32_h2d_gemm':
                source = None
                ref = ref_dequant
                transfer_bytes = sum(value.numel() * 4 for value in decoded)
                host_bytes = transfer_bytes
                kind = 'cpu_decode'
            else:
                source = master
                ref = ref_dequant
                transfer_bytes = sum(len(r['code_bytes']) + len(r['scale_bytes'])
                                     for r in raw)
                host_bytes = transfer_bytes
                kind = 'device'
            metrics = {key: [] for key in ('transfer_ms', 'decode_gpu_ms',
                                           'decode_cpu_ms', 'compute_ms', 'wall_ms',
                                           'wall_total_ms', 'max_abs')}
            tolerances = []
            finite = []
            for repeat in range(6):
                report['total_iterations'] += 1
                if fmt == 'packed_cpu_decode_fp32_h2d_gemm':
                    prepare_start = time.perf_counter()
                    source = [decode_cpu(record) for record in raw]
                    cpu_decode_ms = (time.perf_counter() - prepare_start) * 1000
                else:
                    cpu_decode_ms = 0.0
                result = _measure_one(x, source, ref, kind, device,
                                      raw_host=raw_host,
                                      decode_cpu_ms=cpu_decode_ms)
                if repeat:
                    report['measured_iterations'] += 1
                    for key in metrics:
                        metrics[key].append(result[key])
                    tolerances.append(result['within_elementwise_tolerance'])
                    finite.append(result['finite'])
            report['rows'].append({
                'expert': f'{block}/{expert}', 'format': fmt,
                'rows': int(x_cpu.shape[0]),
                'transfer_bytes': transfer_bytes, 'host_staging_bytes': host_bytes,
                'transfer_ms': summary(metrics['transfer_ms']),
                'device_decode_ms': summary(metrics['decode_gpu_ms']),
                'cpu_decode_ms': summary(metrics['decode_cpu_ms']),
                'compute_ms': summary(metrics['compute_ms']),
                'wall_ms': summary(metrics['wall_ms']),
                'wall_total_including_cpu_decode_ms': summary(metrics['wall_total_ms']),
                'max_abs': max(metrics['max_abs']),
                'all_within_elementwise_tolerance': all(tolerances),
                'all_finite': all(finite),
                'master_vs_dequant_weight_max_abs': weight_master_minus_dequant,
                'master_vs_dequant_output_max_abs': float((ref_master - ref_dequant).abs().max()),
            })
            # Durable phase output after every format.
            partial_path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    extra = int(torch.cuda.max_memory_allocated(device)) - baseline
    report['extra_peak_bytes'] = extra
    report['within_extra_limit'] = extra <= MAX_EXTRA
    report['all_within_elementwise_tolerance'] = all(
        row['all_within_elementwise_tolerance'] for row in report['rows'])
    report['all_finite'] = all(row['all_finite'] for row in report['rows'])
    report['fp32_expert_bytes'] = 3 * 512 * 384 * 4
    report['w4_expert_bytes'] = sum(
        records[f'core.0.moe.experts.0.{name}']['code_nbytes'] +
        records[f'core.0.moe.experts.0.{name}']['scale_nbytes']
        for name in ('gate', 'up', 'down'))
    report['w4_shared_header_bytes'] = len(payload) - 12 - sum(
        record['code_nbytes'] + record['scale_nbytes'] for record in records.values())
    if not (report['within_extra_limit'] and report['all_within_elementwise_tolerance']
            and report['all_finite']):
        report['status'] = 'failed'
    (out / 'hardware.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    (out / 'hardware-run.json').write_text(json.dumps({
        'status': report['status'], 'model_forwards': 0,
        'checkpoint': args.checkpoint_sha, 'packed': args.artifact_sha,
        'activation': args.activation_sha,
        'total_iterations': report['total_iterations'],
        'measured_iterations': report['measured_iterations'],
        'extra_peak_bytes': report['extra_peak_bytes'],
        'host_memory': report['host_memory'],
    }, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': report['status'], 'model_forwards': 0,
                      'total_iterations': report['total_iterations'],
                      'measured_iterations': report['measured_iterations'],
                      'all_within': report['all_within_elementwise_tolerance'],
                      'all_finite': report['all_finite'],
                      'extra_peak_bytes': report['extra_peak_bytes']}, indent=2))
    return 0 if report['status'] == 'passed' else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha', required=True)
    parser.add_argument('--checkpoint-bytes', type=int, required=True)
    parser.add_argument('--checkpoint-commit', required=True)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--artifact-sha', required=True)
    parser.add_argument('--artifact-bytes', type=int, required=True)
    parser.add_argument('--activation', type=Path, required=True)
    parser.add_argument('--activation-sha', required=True)
    parser.add_argument('--activation-bytes', type=int, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
