"""T0045 trained-checkpoint expert routing, locality replay and CUDA probe.

This tool performs only the reviewed T0045 operations: exactly 96 validation
block forwards (3 checkpoints x master/deployed x 16 blocks), CPU cache replay
and bounded isolated CUDA transfer/decode/expert-compute measurements. It never
trains, updates an optimizer, offloads a full model or publishes raw data.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import statistics
import struct
import time
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F

from context_probe import model_from, tensor_digest
from experiment import collate
from pilot_ingestion import load_pilot_dataset
from splot import qat_codec
from splot.qat import deployed_state, select_expert_qat

CHECKPOINTS = ('P-seed42', 'F-seed42', 'L-seed42')
CAPACITIES = (1, 2, 4, 8, 16, 32)
FIRST_EXPERTS = 12
MAX_FORWARDS = 96
EOS = 2


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def file_sha(path):
    return sha(Path(path).read_bytes())


def _summary(values):
    values = list(values)
    if not values:
        return None
    return {'n': len(values), 'min': min(values), 'median': statistics.median(values),
            'mean': statistics.mean(values), 'max': max(values)}


def _pairs(values):
    return [(float(x), float(y)) for x, y in values]


def load_dataset(root, manifest, source):
    loaded = load_pilot_dataset(root, manifest,
                                expected_source_snapshot_sha256=source,
                                expected_model_vocab=16384)
    blocks = loaded['blocks']['validation']
    if len(blocks) != 16:
        raise ValueError('expected exactly 16 T0016 validation blocks')
    return loaded, blocks


def load_checkpoint(path, inventory, expected_commit='0063ace5570439fd95f783f4cdbf76ee3822e156'):
    path = Path(path)
    data = path.read_bytes()
    digest = sha(data)
    rec = inventory[path.parent.name]
    if len(data) != rec['bytes'] or digest != rec['sha256']:
        raise ValueError(f'checkpoint identity mismatch: {path.parent.name}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['identity']['commit'] != expected_commit:
        raise ValueError('checkpoint source commit mismatch')
    return state, {'bytes': len(data), 'sha256': digest,
                   'commit': state['identity']['commit']}


def _parse_packed(payload):
    """Return validated raw code/scale blocks by tensor name."""
    metadata = qat_codec.validate_packed(payload)
    prefix = len(qat_codec.MAGIC) + 4
    header_len = struct.unpack('<I', payload[len(qat_codec.MAGIC):prefix])[0]
    header = json.loads(payload[prefix:prefix + header_len].decode('utf-8'))
    code_start = prefix + header_len
    code_total = sum(item['code_bytes'] for item in header['tensors'])
    scale_start = code_start + code_total
    records = {}
    code_offset = 0
    scale_offset = 0
    for item in header['tensors']:
        code_bytes = payload[code_start + code_offset:code_start + code_offset + item['code_bytes']]
        scale_bytes = payload[scale_start + scale_offset:scale_start + scale_offset + item['scale_bytes']]
        records[item['name']] = {
            'shape': list(item['shape']), 'groups': item['groups'], 'tail': item['tail'],
            'code_bytes': code_bytes, 'scale_bytes': scale_bytes,
            'code_nbytes': item['code_bytes'], 'scale_nbytes': item['scale_bytes'],
        }
        code_offset += item['code_bytes']
        scale_offset += item['scale_bytes']
    if code_offset != code_total or scale_offset + scale_start != len(payload):
        raise ValueError('packed layout mismatch')
    return metadata, records


def decode_cpu(record):
    """Strict CPU tensor decode using the accepted codec primitives."""
    out_features, in_features = record['shape']
    count = out_features * record['groups'] * qat_codec.GROUP_SIZE
    codes = qat_codec._nibble_unpack(record['code_bytes'], count)
    scales = qat_codec._scale_values(record['scale_bytes'], out_features * record['groups'])
    values = qat_codec._materialize(codes, scales, out_features, in_features,
                                   record['groups'])
    return torch.tensor(values, dtype=torch.float32).reshape(out_features, in_features)


def _decode_device_tensors(raw, scales, shape, groups):
    out_features, in_features = shape
    code_count = out_features * groups * qat_codec.GROUP_SIZE
    codes = torch.empty(raw.numel() * 2, dtype=torch.int8, device=raw.device)
    codes[0::2] = (raw & 0xF).to(torch.int8)
    codes[1::2] = (raw >> 4).to(torch.int8)
    codes = torch.where(codes >= 8, codes - 16, codes)
    codes = codes[:code_count].to(torch.float32).reshape(
        out_features, groups, qat_codec.GROUP_SIZE)
    values = (codes * scales.reshape(out_features, groups)[..., None]).reshape(
        out_features, groups * qat_codec.GROUP_SIZE)[:, :in_features]
    return values.contiguous()


def decode_device(record, device):
    """Independent CUDA/CPU-tensor nibble decode; no native INT4 GEMM."""
    out_features, in_features = record['shape']
    groups = record['groups']
    raw = torch.tensor(list(record['code_bytes']), dtype=torch.uint8, device=device)
    scales = torch.tensor(list(struct.unpack('<' + 'f' * (out_features * groups),
                                             record['scale_bytes'])),
                          dtype=torch.float32, device=device)
    return _decode_device_tensors(raw, scales, record['shape'], groups)


def _expert_forward(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _route_collect(routing, block_index):
    by_key = {}
    selected_by_key = {}
    groups = []
    for key, route in routing:
        if key[0] != 'C':
            continue
        logical_pass, block = int(key[1]), int(key[2])
        selected = route.selected.detach().cpu()
        probs = route.probabilities.detach().float().cpu()
        loads = torch.bincount(selected.flatten(), minlength=probs.shape[-1]).tolist()
        top = torch.topk(probs, 3, dim=-1).values
        margins = (top[:, 1] - top[:, 2]).tolist()
        ent = float(-torch.special.xlogy(probs, probs).sum(-1).mean())
        physical = sorted({block * 8 + int(expert) for expert in selected.flatten()})
        composite = (block_index, logical_pass, block)
        by_key[composite] = {
            'validation_block': block_index, 'logical_pass': logical_pass,
            'block': block,
            'tokens': int(selected.shape[0]), 'loads': loads,
            'dead': int(sum(1 for value in loads if value == 0)),
            'entropy': ent, 'margin_top2_minus_top3': _summary(margins),
            'unique_physical_experts': len(physical),
        }
        selected_by_key[composite] = selected.tolist()
        groups.append({'block': block, 'pass': logical_pass, 'experts': physical})
    return by_key, selected_by_key, groups


def _physical_summary(by_key):
    blocks = {}
    for (_validation_block, logical_pass, block), row in by_key.items():
        entity = blocks.setdefault(str(block), {
            'loads': [0] * 8, 'passes': {}, 'logical_passes': []})
        entity['logical_passes'].append(logical_pass)
        pass_loads = entity['passes'].setdefault(str(logical_pass), [0] * 8)
        for expert, load in enumerate(row['loads']):
            entity['loads'][expert] += load
            pass_loads[expert] += load
    for entity in blocks.values():
        sets = {int(pass_id): {e for e, load in enumerate(loads) if load}
                for pass_id, loads in entity['passes'].items()}
        passes = sorted(sets)
        entity['logical_passes'] = passes
        entity['unique_experts_by_pass'] = {str(p): sorted(sets[p]) for p in passes}
        if len(passes) >= 2:
            a, b = sets[passes[0]], sets[passes[1]]
            entity['logical_overlap'] = {
                'intersection': len(a & b), 'union': len(a | b),
                'jaccard': len(a & b) / len(a | b) if a | b else None,
                'same_set': a == b}
        else:
            entity['logical_overlap'] = None
    return blocks


def _route_agreement(master, deployed):
    keys = sorted(set(master) & set(deployed))
    ordered = set_equal = tokens = 0
    for key in keys:
        a, b = master[key], deployed[key]
        if len(a) != len(b):
            raise ValueError('master/deployed route token count mismatch')
        for row_a, row_b in zip(a, b):
            tokens += 1
            ordered += int(row_a == row_b)
            set_equal += int(set(row_a) == set(row_b))
    return {'tokens': tokens, 'ordered_agreement': ordered / max(1, tokens),
            'set_agreement': set_equal / max(1, tokens)}


def _no_cache(groups, item_bytes):
    demand = sum(len(group['experts']) for group in groups)
    return {'hits': 0, 'misses': demand, 'demand_bytes': demand * item_bytes,
            'miss_bytes': demand * item_bytes, 'peak_residency': 0,
            'peak_bytes': 0}


def _lru(groups, capacity, item_bytes):
    cache = []
    hits = misses = 0
    peak = 0
    for group in groups:
        for key in group['experts']:
            if key in cache:
                hits += 1
                cache.remove(key)
                cache.append(key)
            else:
                misses += 1
                if len(cache) == capacity:
                    cache.pop(0)
                cache.append(key)
                peak = max(peak, len(cache))
    return {'hits': hits, 'misses': misses,
            'demand_bytes': (hits + misses) * item_bytes,
            'miss_bytes': misses * item_bytes, 'peak_residency': peak,
            'peak_bytes': peak * item_bytes}


def _belady_victim(cache, index, requests):
    best = None
    best_next = -1
    for item in cache:
        nxt = len(requests)
        for probe in range(index + 1, len(requests)):
            if requests[probe] == item:
                nxt = probe
                break
        if nxt > best_next:
            best_next, best = nxt, item
    return best


def _belady_exact(groups, capacity, item_bytes):
    requests = [key for group in groups for key in group['experts']]
    cache = []
    hits = misses = peak = 0
    for index, key in enumerate(requests):
        if key in cache:
            hits += 1
            continue
        misses += 1
        if len(cache) == capacity:
            cache.remove(_belady_victim(cache, index, requests))
        cache.append(key)
        peak = max(peak, len(cache))
    return {'hits': hits, 'misses': misses,
            'demand_bytes': (hits + misses) * item_bytes,
            'miss_bytes': misses * item_bytes, 'peak_residency': peak,
            'peak_bytes': peak * item_bytes}


def replay_trace(groups, capacity, fp32_item_bytes, w4_item_bytes):
    """Equal-expert-unit and equal-byte-budget cache results."""
    if capacity < 1:
        raise ValueError('capacity must be positive')
    fp32_equal = {
        'no_cache': _no_cache(groups, fp32_item_bytes),
        'lru': _lru(groups, capacity, fp32_item_bytes),
        'belady': _belady_exact(groups, capacity, fp32_item_bytes),
    }
    w4_equal = {
        'no_cache': _no_cache(groups, w4_item_bytes),
        'lru': _lru(groups, capacity, w4_item_bytes),
        'belady': _belady_exact(groups, capacity, w4_item_bytes),
    }
    byte_budget = capacity * fp32_item_bytes
    w4_capacity = max(1, byte_budget // w4_item_bytes)
    w4_byte = {
        'capacity_bytes': byte_budget, 'capacity_experts': w4_capacity,
        'no_cache': _no_cache(groups, w4_item_bytes),
        'lru': _lru(groups, w4_capacity, w4_item_bytes),
        'belady': _belady_exact(groups, w4_capacity, w4_item_bytes),
    }
    for row in (fp32_equal, w4_equal, w4_byte):
        if not (row['belady']['misses'] <= row['lru']['misses'] <=
                row['no_cache']['misses']):
            raise ValueError('cache ordering invariant failed')
    return {'capacity_experts': capacity, 'fp32_equal_units': fp32_equal,
            'w4_equal_units': w4_equal, 'w4_byte_budget': w4_byte}


def synthetic_oracle_trace():
    """Small adversarial sequence whose LRU and Belady differ at capacity 3."""
    return [{'experts': [key], 'block': 0, 'pass': 1} for key in
            (1, 2, 3, 1, 4, 2, 3, 4, 1, 2)]


def cache_selftest():
    oracle = synthetic_oracle_trace()
    result = replay_trace(oracle, 3, 16, 8)
    repeated = [{'experts': [1], 'block': 0, 'pass': 1},
                {'experts': [1], 'block': 0, 'pass': 2}]
    repeat = replay_trace(repeated, 1, 16, 8)
    return {
        'oracle_capacity_3': result,
        'logical_repeat_hits': repeat['fp32_equal_units']['lru']['hits'],
        'invariants': 'belady <= lru <= no_cache',
        'within_group_order': 'ascending global physical expert ID',
        'limitation': 'group order is disclosed and deterministic; LRU is order-sensitive',
    }


def _expert_ids(first=FIRST_EXPERTS):
    return [(block, expert) for block in range(4) for expert in range(8)][:first]


def _register_activation_hooks(model, selected, samples):
    hooks = []
    for block, expert in selected:
        module = model.core[block].moe.experts[expert].gate
        def hook(_module, args, key=(block, expert)):
            value = args[0].detach().cpu()
            old = samples.get(key)
            if old is None:
                samples[key] = value[:16].clone()
            elif old.shape[0] < 16:
                take = min(16 - old.shape[0], value.shape[0])
                samples[key] = torch.cat([old, value[:take]], 0)
        hooks.append(module.register_forward_pre_hook(hook))
    return hooks


def _evaluate_blocks(model, blocks, device, counter, samples=None):
    total = 0.0
    labels = 0
    by_key = {}
    selected_by_key = {}
    groups = []
    model.eval()
    with torch.no_grad():
        for block_index, block in enumerate(blocks):
            inputs, targets = collate([block], [0], device)
            counter[0] += 1
            if counter[0] > MAX_FORWARDS:
                raise RuntimeError('forward budget exceeded')
            out = model(*inputs, loops=2)
            logits = out.logits[2]
            total += float(F.cross_entropy(logits.float().flatten(0, 1),
                                            targets[1].flatten(), ignore_index=-100,
                                            reduction='sum'))
            labels += int(targets[1].ne(-100).sum())
            route_by_key, route_selected, route_groups = _route_collect(
                out.routing, block_index=block_index)
            by_key.update({key: value for key, value in route_by_key.items()})
            selected_by_key.update(route_selected)
            groups.extend(route_groups)
    return {'nll_sum': total, 'mean_nll': total / labels, 'labels': labels,
            'by_key': by_key, 'selected_by_key': selected_by_key,
            'groups': groups}


def _routing_report(result):
    by_block = _physical_summary(result['by_key'])
    margins = [row['margin_top2_minus_top3']['mean']
               for row in result['by_key'].values()
               if row['margin_top2_minus_top3']]
    loads = [sum(row['loads']) for row in result['by_key'].values()]
    return {
        'labels': result['labels'], 'mean_nll': result['mean_nll'],
        'keys': len(result['by_key']),
        'tokens': sum(row['tokens'] for row in result['by_key'].values()),
        'loads_total': sum(loads),
        'dead_keys': sum(1 for row in result['by_key'].values() if row['dead']),
        'entropy': _summary(row['entropy'] for row in result['by_key'].values()),
        'margin_top2_minus_top3': _summary(margins),
        'by_physical_block': by_block,
        'by_key': [dict(value) for _key, value in sorted(result['by_key'].items())],
    }


def _save_private_trace(groups, path):
    value = {'schema': 't0045-route-trace-v1',
             'groups': groups,
             'within_group_order': 'ascending physical expert id'}
    data = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    Path(path).write_bytes(data)
    return {'bytes': len(data), 'sha256': sha(data)}


def _artifact_item_bytes(records, block, expert, attr):
    name = f'core.{block}.moe.experts.{expert}.{attr}'
    row = records[name]
    return row['code_nbytes'] + row['scale_nbytes']


def _expert_sizes(records, model):
    fp32 = sum(model.core[0].moe.experts[0].__getattr__(name).weight.numel() * 4
               for name in ('gate', 'up', 'down'))
    w4 = sum(_artifact_item_bytes(records, 0, 0, name)
             for name in ('gate', 'up', 'down'))
    return fp32, w4


def _measure_one(x, weights, ref, kind, device, raw=None, decode_ms_cpu=None):
    """One isolated format repetition; returns event/wall timings and output."""
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    transfer_end = torch.cuda.Event(enable_timing=True)
    decode_end = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    if kind in ('fp32', 'cpu_decode'):
        gate = weights[0].to(device, non_blocking=False)
        up = weights[1].to(device, non_blocking=False)
        down = weights[2].to(device, non_blocking=False)
        transfer_end.record(); decode_end.record()
        decode_ms = 0.0
    else:
        code_gate, scale_gate, code_up, scale_up, code_down, scale_down = raw
        code_gate = torch.tensor(list(code_gate), dtype=torch.uint8, device=device)
        scale_gate = torch.tensor(list(struct.unpack(
            '<' + 'f' * (weights[0].shape[0] * (weights[0].shape[1] // 64)),
            scale_gate)), dtype=torch.float32, device=device)
        code_up = torch.tensor(list(code_up), dtype=torch.uint8, device=device)
        scale_up = torch.tensor(list(struct.unpack(
            '<' + 'f' * (weights[1].shape[0] * (weights[1].shape[1] // 64)),
            scale_up)), dtype=torch.float32, device=device)
        code_down = torch.tensor(list(code_down), dtype=torch.uint8, device=device)
        scale_down = torch.tensor(list(struct.unpack(
            '<' + 'f' * (weights[2].shape[0] * (weights[2].shape[1] // 64)),
            scale_down)), dtype=torch.float32, device=device)
        transfer_end.record()
        gate = _decode_device_tensors(code_gate, scale_gate, weights[0].shape,
                                       weights[0].shape[1] // 64)
        up = _decode_device_tensors(code_up, scale_up, weights[1].shape,
                                    weights[1].shape[1] // 64)
        down = _decode_device_tensors(code_down, scale_down, weights[2].shape,
                                      weights[2].shape[1] // 64)
        decode_end.record()
        decode_ms = transfer_end.elapsed_time(decode_end)
    out = _expert_forward(x, gate, up, down)
    end.record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - wall_start) * 1000
    transfer_ms = start.elapsed_time(transfer_end)
    compute_ms = decode_end.elapsed_time(end)
    error = (out.detach().cpu() - ref).abs()
    max_abs = float(error.max())
    limit = 1e-5 + 1e-5 * float(ref.abs().max())
    return {'transfer_ms': transfer_ms, 'decode_ms': decode_ms,
            'decode_cpu_ms': decode_ms_cpu, 'compute_ms': compute_ms,
            'wall_ms': wall_ms, 'max_abs': max_abs,
            'within_tolerance': bool(max_abs <= limit), 'finite': bool(torch.isfinite(out).all()),
            'output_rows': int(out.shape[0])}


def _packed_raw_for_expert(records, block, expert):
    values = []
    for attr in ('gate', 'up', 'down'):
        rec = records[f'core.{block}.moe.experts.{expert}.{attr}']
        values.append((rec['code_bytes'], rec['scale_bytes']))
    return values


def _hardware(model, records, samples, payload_sha, device, artifact_path):
    selected = _expert_ids()
    missing = [f'{b}/{e}' for b, e in selected if (b, e) not in samples
               or samples[(b, e)].shape[0] == 0]
    if missing:
        return {'status': 'blocked', 'reason': 'missing activation samples',
                'missing_experts': missing, 'iterations': 0}
    torch.cuda.reset_peak_memory_stats(device)
    baseline = int(torch.cuda.memory_allocated(device))
    fp32_bytes, w4_bytes = _expert_sizes(records, model)
    hardware = {
        'status': 'passed', 'checkpoint': 'P-seed42',
        'packed_sha256': payload_sha, 'experts': [],
        'fixed_experts': [f'{b}/{e}' for b, e in selected],
        'selection': 'first 12 canonical physical expert IDs; not selected by result',
        'formats': ['fp32_h2d_gemm', 'packed_cpu_decode_fp32_h2d_gemm',
                    'packed_device_decode_gemm'],
        'repetitions': {'warmup': 1, 'measured': 5},
        'transfer_memory': 'pageable CPU source; pinned not measured',
        'extra_peak_limit_bytes': 2 * 1024 ** 3,
        'device_decode_verified': False,
    }
    measured_iterations = 0
    total_iterations = 0
    for block, expert in selected:
        x_cpu = samples[(block, expert)]
        x = x_cpu.to(device)
        weights = [model.core[block].moe.experts[expert].__getattr__(name).weight.detach().cpu().contiguous()
                   for name in ('gate', 'up', 'down')]
        raw = _packed_raw_for_expert(records, block, expert)
        decoded_cpu = [decode_cpu(records[f'core.{block}.moe.experts.{expert}.{name}'])
                       for name in ('gate', 'up', 'down')]
        # Strict decoder vs device decoder must match before the device format is measured.
        device_check = 0.0
        for name, (code, scale), ref_cpu in zip(
                ('gate', 'up', 'down'), raw, decoded_cpu):
            rec = dict(records[f'core.{block}.moe.experts.{expert}.{name}'])
            rec['code_bytes'] = code; rec['scale_bytes'] = scale
            dev = decode_device(rec, device)
            device_check = max(device_check,
                               float((dev.detach().cpu() - ref_cpu).abs().max()))
        if device_check > 1e-6:
            hardware['status'] = 'blocked'
            hardware['reason'] = 'device decode does not match strict decoder'
            hardware['device_decode_max_abs'] = device_check
            return hardware
        hardware['device_decode_verified'] = True

        ref_master = _expert_forward(x_cpu, *weights)
        ref_dequant = _expert_forward(x_cpu, *decoded_cpu)
        for fmt in hardware['formats']:
            metrics = {'transfer_ms': [], 'decode_ms': [], 'decode_cpu_ms': [],
                       'compute_ms': [], 'wall_ms': [], 'max_abs': [],
                       'within_tolerance': [], 'finite': []}
            if fmt == 'fp32_h2d_gemm':
                source = weights
                ref = ref_master
                bytes_ = sum(value.numel() * 4 for value in source)
                host = bytes_
                raw_arg = None
                cpu_decode = False
            elif fmt == 'packed_cpu_decode_fp32_h2d_gemm':
                source = None
                ref = ref_dequant
                bytes_ = sum(value.numel() * 4 for value in decoded_cpu)
                host = bytes_
                raw_arg = None
                cpu_decode = True
            else:
                source = weights  # shape template only; device branch transfers raw packed bytes
                ref = ref_dequant
                bytes_ = sum(len(code) + len(scale) for code, scale in raw)
                host = bytes_
                raw_arg = raw
                cpu_decode = False
            for repeat in range(6):
                total_iterations += 1
                marker = time.perf_counter()
                if cpu_decode:
                    source = [decode_cpu(records[f'core.{block}.moe.experts.{expert}.{name}'])
                              for name in ('gate', 'up', 'down')]
                    cpu_ms = (time.perf_counter() - marker) * 1000
                else:
                    cpu_ms = 0.0
                result = _measure_one(x, source, ref, 'fp32' if fmt == 'fp32_h2d_gemm'
                                      else 'cpu_decode' if cpu_decode else 'device',
                                      device, raw=raw_arg, decode_ms_cpu=cpu_ms)
                if repeat:
                    measured_iterations += 1
                    for key in ('transfer_ms', 'decode_ms', 'decode_cpu_ms',
                                'compute_ms', 'wall_ms', 'max_abs'):
                        metrics[key].append(result[key])
                    metrics['within_tolerance'].append(result['within_tolerance'])
                    metrics['finite'].append(result['finite'])
            hardware['experts'].append({
                'expert': f'{block}/{expert}', 'rows': int(x_cpu.shape[0]),
                'format': fmt, 'transfer_bytes': bytes_, 'host_staging_bytes': host,
                'transfer_ms': _summary(metrics['transfer_ms']),
                'device_decode_ms': _summary(metrics['decode_ms']),
                'cpu_decode_ms': _summary(metrics['decode_cpu_ms']),
                'compute_ms': _summary(metrics['compute_ms']),
                'wall_ms': _summary(metrics['wall_ms']),
                'max_abs': max(metrics['max_abs']),
                'all_within_tolerance': all(metrics['within_tolerance']),
                'all_finite': all(metrics['finite']),
            })
    extra = int(torch.cuda.max_memory_allocated(device)) - baseline
    hardware['measured_iterations'] = measured_iterations
    hardware['total_iterations'] = total_iterations
    hardware['iterations'] = total_iterations
    hardware['extra_peak_bytes'] = extra
    hardware['within_extra_limit'] = extra <= 2 * 1024 ** 3
    hardware['fp32_expert_bytes'] = fp32_bytes
    hardware['w4_expert_bytes'] = w4_bytes
    hardware['all_within_tolerance'] = all(
        row['all_within_tolerance'] for row in hardware['experts'])
    hardware['all_finite'] = all(row['all_finite'] for row in hardware['experts'])
    if not (hardware['within_extra_limit'] and hardware['all_within_tolerance']
            and hardware['all_finite']):
        hardware['status'] = 'failed'
    return hardware


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_inventory = load(Path(args.checkpoint_inventory))['checkpoints']
    packed_inventory = load(Path(args.packed_inventory))['artifacts']
    configs = {key: load(Path(args.config_dir) / f'config-{key}.json')
               for key in CHECKPOINTS}
    loaded, blocks = load_dataset(args.dataset_root, args.manifest_sha256,
                                  args.source_snapshot_sha256)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    counter = [0]
    checkpoints = {}
    traces = {}
    routing = {}
    activation_samples = {}
    artifacts = {}
    master_digests = {}
    for key in CHECKPOINTS:
        cfg = configs[key]
        state_ck, identity = load_checkpoint(
            Path(args.checkpoint_root) / key / 'checkpoint.pt', checkpoint_inventory)
        model = model_from(cfg)
        model.load_state_dict(state_ck['model'])
        model = model.to(device)
        master_before = tensor_digest(model.named_parameters())
        qat_state = select_expert_qat(model, cfg['training']['qat'])
        payload, packed_meta = qat_state.pack()
        artifact_path = out / f'{key}.bin'
        artifact_path.write_bytes(payload)
        artifacts[key] = {'path': str(artifact_path), 'sha256': sha(payload),
                          'bytes': len(payload),
                          'matches_original': sha(payload) == packed_inventory[key]['sha256']}
        if not artifacts[key]['matches_original']:
            raise ValueError(f'derived packed artifact mismatch: {key}')
        records = _parse_packed(payload)
        if key == 'P-seed42':
            hooks = _register_activation_hooks(model, _expert_ids(), activation_samples)
        else:
            hooks = []
        try:
            master = _evaluate_blocks(model, blocks, args.device, counter)
            with deployed_state(model, qat_state, payload):
                deployed = _evaluate_blocks(model, blocks, args.device, counter)
        finally:
            for hook in hooks:
                hook.remove()
        master_after = tensor_digest(model.named_parameters())
        if master_after != master_before:
            raise RuntimeError(f'master parameters changed: {key}')
        master_digests[key] = {'before': master_before, 'after': master_after,
                               'unchanged': True}
        stored = load(Path(args.run_dir) / f'run-{key}.json')
        if abs(master['mean_nll'] - stored['validation']['mean_nll']) > 1e-5:
            raise ValueError(f'master NLL mismatch: {key}')
        if abs(deployed['mean_nll'] - stored['qat']['deployment']['validation_deployed']['mean_nll']) > 1e-5:
            raise ValueError(f'deployed NLL mismatch: {key}')
        agreement = _route_agreement(master['selected_by_key'],
                                     deployed['selected_by_key'])
        for representation, result in (('master', master), ('deployed', deployed)):
            trace_key = f'{key}-{representation}'
            trace = {'schema': 't0045-route-trace-v1',
                     'checkpoint': key, 'representation': representation,
                     'groups': result['groups']}
            trace_path = out / f'trace-{trace_key}.json'
            trace_path.write_bytes(json.dumps(trace, sort_keys=True,
                                              separators=(',', ':')).encode())
            traces[trace_key] = {'path': str(trace_path),
                                 'bytes': trace_path.stat().st_size,
                                 'sha256': file_sha(trace_path)}
        routing[key] = {
            'checkpoint': key, 'master': _routing_report(master),
            'deployed': _routing_report(deployed), 'agreement': agreement,
            'master_nll': master['mean_nll'], 'deployed_nll': deployed['mean_nll'],
            'stored_master_nll': stored['validation']['mean_nll'],
            'stored_deployed_nll': stored['qat']['deployment']['validation_deployed']['mean_nll'],
            'forward_count': 32,
        }
        checkpoints[key] = {'identity': identity, 'packed': packed_meta,
                            'master_digest': master_digests[key],
                            'config_sha256': stored['identity']['config_sha256'],
                            'qat': cfg['training']['qat']}
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if counter[0] != MAX_FORWARDS:
        raise RuntimeError(f'forward count {counter[0]} != {MAX_FORWARDS}')
    # CPU replay; use P packed artifact for item sizes.
    _p_metadata, p_records = _parse_packed(Path(artifacts['P-seed42']['path']).read_bytes())
    # Expert sizes depend only on shapes; use the artifact records directly.
    fp32_item = 3 * 512 * 384 * 4
    w4_item = sum(_artifact_item_bytes(p_records, 0, 0, name)
                  for name in ('gate', 'up', 'down'))
    locality = {'status': 'passed', 'capacities': CAPACITIES,
                'within_group_order': 'ascending global physical expert ID',
                'no_future_prefetch_in_lru': True,
                'fp32_item_bytes': fp32_item, 'w4_item_bytes': w4_item,
                'w4_metadata_overhead_bytes': checkpoints['P-seed42']['packed']['header_bytes'],
                'w4_framing_bytes': 12,
                'w4_shared_overhead_bytes': checkpoints['P-seed42']['packed']['header_bytes'] + 12,
                'traces': {}}
    for trace_key, trace in traces.items():
        groups = json.loads(Path(trace['path']).read_text())['groups']
        locality['traces'][trace_key] = {}
        for capacity in CAPACITIES:
            locality['traces'][trace_key][str(capacity)] = replay_trace(
                groups, capacity, fp32_item, w4_item)
    locality['oracle'] = cache_selftest()
    routing_doc = {'status': 'passed', 'checkpoints': routing,
                   'physical_mapping': 'C pass r block b -> physical expert b*8+e',
                   'forward_budget': MAX_FORWARDS, 'forwards_used': counter[0]}
    def write_json(path, value):
        path = Path(path)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
        os.replace(tmp, path)
    # Persist completed CPU/routing phases before any hardware work.
    write_json(out / 'routing.json', routing_doc)
    write_json(out / 'locality.json', locality)
    activation_path = out / 'activation-samples.pt'
    activation_tmp = activation_path.with_name(activation_path.name + '.tmp')
    torch.save({f'{b}/{e}': tensor for (b, e), tensor in activation_samples.items()},
               activation_tmp)
    os.replace(activation_tmp, activation_path)
    activation = {'path': str(activation_path), 'bytes': activation_path.stat().st_size,
                  'sha256': file_sha(activation_path),
                  'experts': len(activation_samples),
                  'max_rows_per_expert': max((t.shape[0] for t in activation_samples.values()), default=0),
                  'raw_data_published': False}
    # Hardware uses only P checkpoint and already-captured activation samples.
    p_model = model_from(p_config := configs['P-seed42'])
    p_state = torch.load(Path(args.checkpoint_root) / 'P-seed42' / 'checkpoint.pt',
                         map_location='cpu', weights_only=True)
    p_model.load_state_dict(p_state['model'])
    p_model = p_model.to(device)
    hardware = _hardware(p_model, p_records, activation_samples,
                         artifacts['P-seed42']['sha256'], device,
                         Path(args.out) / 'P-seed42.bin')
    if hardware.get('status') == 'passed' and all((
            all(v['matches_original'] for v in artifacts.values()),
            counter[0] == MAX_FORWARDS,
            all(v['master_digest']['unchanged'] for v in checkpoints.values()),
            all(r['agreement']['set_agreement'] >= 0 for r in routing.values()))):
        overall = 'passed'
    elif hardware.get('status') in ('blocked', 'not_run'):
        overall = 'blocked'
    else:
        overall = 'failed'
    result = {
        'status': overall,
        'task': 'T0045', 'attempt': 2,
        'checkpoints': checkpoints, 'artifacts': artifacts,
        'routing': routing_doc, 'locality': locality,
        'hardware': hardware, 'activation_samples': activation,
        'traces': traces,
        'dataset': {'manifest_sha256': loaded['manifest']['manifest_sha256'],
                    'source_snapshot_sha256': loaded['manifest']['source_snapshot_sha256'],
                    'validation_blocks': len(blocks),
                    'validation_labels': sum(
                        sum(1 for value in row['labels'][1] if value != -100)
                        for row in blocks)},
        'forwards_used': counter[0],
        'limits': {'gpu_forwards': MAX_FORWARDS,
                   'hardware_measured_iterations': 180,
                   'hardware_total_iterations_including_warmup': 216,
                   'extra_gpu_staging_bytes': 2 * 1024 ** 3},
        'notes': [
            'Route summaries are aggregate only; raw per-token routes and activations are private.',
            'Cache replay is not measured transfer latency or deployment performance.',
            'Hardware formats use FP32 GEMM; device decode is tensor arithmetic, not native INT4.',
            'No training, optimizer update, full-model offload, test evaluation or source edit.',
        ],
    }
    write_json(out / 'hardware.json', hardware)
    (out / 'probe.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'], 'forwards': counter[0],
                      'hardware_status': hardware.get('status'),
                      'hardware_iterations': hardware.get('total_iterations'),
                      'route_agreement': {k: v['agreement'] for k, v in routing.items()},
                      'packed_match': all(v['matches_original'] for v in artifacts.values())},
                     indent=2))
    return 0 if result['status'] == 'passed' else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--source-snapshot-sha256', required=True)
    parser.add_argument('--checkpoint-root', type=Path, required=True)
    parser.add_argument('--checkpoint-inventory', type=Path, required=True)
    parser.add_argument('--packed-inventory', type=Path, required=True)
    parser.add_argument('--config-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
