"""T0037 bounded synthetic Nano CUDA probe for expert-first W4A32 QAT.

One complete optimizer update per fresh process. No real data, checkpoint,
sustained learning, native INT4 kernel or FP8 combination. Raw routes and the
packed artifact remain private; only scalar/aggregate metrics and hashes are
published.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

from context_probe import build_contiguous_case, model_from, tensor_digest, _move_inputs, _partition_summary
from experiment import (assert_post_update_finite, digest, parameter_inventory,
                        optimizer_state_inventory, seed_all)
from optimizers import build_optimizer
from splot import ntp_loss
from splot.qat import apply_expert_qat, validate_policy

REF_CONFIG = 'configs/experiments/splot-nano-v16384-fp32-chunk64.json'
QAT_CONFIG = 'configs/experiments/splot-nano-v16384-fp32-chunk64-qat.json'
PARAMETERS = 36763620


def build_case(length, seed, vocab=16384):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    content = torch.randint(8, vocab, (length - 2,), generator=generator, dtype=torch.long)
    ids = torch.empty((1, length), dtype=torch.long)
    ids[0, 0] = 1
    ids[0, 1:-1] = content
    ids[0, -1] = 2
    docs = torch.zeros((1, length), dtype=torch.long)
    pos = torch.arange(length).unsqueeze(0)
    valid = torch.ones((1, length), dtype=torch.bool)
    labels = {
        1: torch.cat((ids[:, 1:], torch.full((1, 1), -100, dtype=torch.long)), 1),
        2: torch.cat((ids[:, 2:], torch.full((1, 2), -100, dtype=torch.long)), 1),
    }
    case = {'length': length, 'seed': seed, 'vocab': vocab,
            'input_sha256': tensor_digest(
                [(f'input.{i}', value) for i, value in enumerate((ids, docs, pos, valid))] +
                [(f'label.{key}', value) for key, value in sorted(labels.items())])}
    return (ids, docs, pos, valid), labels, case


def finite(tensor):
    return bool(torch.isfinite(tensor).all().item())


def summary(values):
    values = list(values)
    if not values:
        return None
    return {'n': len(values), 'min': min(values), 'median': statistics.median(values),
            'mean': statistics.mean(values), 'max': max(values)}


def routing_stats(routing):
    by_key = {}
    all_loads = None
    margins12 = []
    margins23 = []
    selected_private = {}
    for key, route in routing:
        selected_private[str(key)] = route.selected.detach().cpu()
        loads = torch.bincount(route.selected.flatten(), minlength=route.probabilities.shape[-1])
        all_loads = loads if all_loads is None else all_loads + loads
        probs = route.probabilities.float()
        top = torch.topk(probs, 3, dim=-1).values
        margins12.append((top[:, 0] - top[:, 1]).cpu())
        margins23.append((top[:, 1] - top[:, 2]).cpu())
        by_key[str(key)] = {
            'tokens': int(route.selected.shape[0]),
            'loads': loads.cpu().tolist(),
            'dead': int(loads.eq(0).sum()),
            'entropy': float(-torch.special.xlogy(probs, probs).sum(-1).mean()),
        }
    return {
        'by_key': by_key,
        'total_loads': all_loads.cpu().tolist() if all_loads is not None else None,
        'top1_minus_top2': summary(torch.cat(margins12).tolist()) if margins12 else None,
        'top2_minus_top3': summary(torch.cat(margins23).tolist()) if margins23 else None,
    }, selected_private


def run(args):
    cfg = json.loads(Path(QAT_CONFIG if args.qat else REF_CONFIG).read_text())
    policy = validate_policy(cfg['training']['qat']) if args.qat else None
    seed_all(args.seed)
    model = model_from(cfg)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != PARAMETERS:
        raise RuntimeError(f'parameter count mismatch: {parameters}')
    init = tensor_digest(model.named_parameters())
    model = model.to('cuda')
    qat_state = apply_expert_qat(model, policy) if policy is not None else None
    if sum(p.numel() for p in model.parameters()) != parameters:
        raise RuntimeError('QAT changed parameter inventory')
    optimizer, optimizer_policy = build_optimizer(model, cfg['training'])
    inputs, labels, case = build_case(512, args.seed)
    moved_inputs, moved_labels = _move_inputs(inputs, labels, 'cuda')
    identity = {
        'input_sha256': case['input_sha256'], 'initialization_sha256': init,
        'partition_plan_sha256': _partition_summary(optimizer_policy)['plan_sha256'],
        'config_sha256': digest(cfg), 'qat': policy,
    }
    baseline = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    phase = time.perf_counter()
    with torch.no_grad():
        pass
    phases = {'prepare': time.perf_counter() - phase}
    phase = time.perf_counter()
    out = model(*moved_inputs, loops=2, readouts=(2,), offset2_depths=())
    final = ntp_loss(out.logits[2], moved_labels[1])
    balance = out.balance_loss
    total = final + cfg['training']['balance_weight'] * balance
    torch.cuda.synchronize(); phases['forward'] = time.perf_counter() - phase
    phase = time.perf_counter()
    total.backward()
    torch.cuda.synchronize(); phases['backward'] = time.perf_counter() - phase
    gradients_finite = all(p.grad is None or finite(p.grad) for p in model.parameters())
    phase = time.perf_counter()
    optimizer.step()
    torch.cuda.synchronize(); phases['optimizer'] = time.perf_counter() - phase
    phases['end_to_end'] = time.perf_counter() - started
    assert_post_update_finite(model, optimizer, 'T0037 one complete update')
    model_finite = all(finite(p) for p in model.parameters())
    optimizer_finite = True
    optimizer_inventory = optimizer_state_inventory(optimizer)
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_res = int(torch.cuda.max_memory_reserved())
    route_summary, selected_routes = routing_stats(out.routing)
    if args.routes:
        torch.save(selected_routes, args.routes)
    qat_report = None
    artifact_sha = artifact_bytes = None
    if qat_state is not None:
        payload, metadata = qat_state.pack()
        qat_report = qat_state.report(parameters)
        if args.artifact:
            Path(args.artifact).write_bytes(payload)
        artifact_sha = hashlib.sha256(payload).hexdigest()
        artifact_bytes = len(payload)
    result = {
        'status': 'passed' if model_finite and optimizer_finite and gradients_finite else 'failed',
        'seed': args.seed, 'qat': bool(args.qat), 'policy': policy,
        'identity': identity, 'parameters': parameters,
        'parameter_inventory': parameter_inventory(model),
        'qat_report': qat_report,
        'losses': {'total': float(total.detach()), 'final_ntp': float(final.detach()),
                   'balance': float(balance.detach()), 'early_ntp': 0.0, 'offset2': 0.0},
        'gradients_finite': gradients_finite, 'model_finite': model_finite,
        'optimizer_finite': optimizer_finite,
        'optimizer_inventory': optimizer_inventory,
        'phases': phases, 'peak_allocated_bytes': peak_alloc,
        'peak_reserved_bytes': peak_res, 'baseline_allocated_bytes': baseline,
        'labels': int(moved_labels[1].ne(-100).sum()),
        'routing': route_summary,
        'packed_artifact': {'private': True, 'sha256': artifact_sha,
                            'bytes': artifact_bytes},
        'no_real_data': True, 'no_native_int4': True, 'one_update': True,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'], 'seed': args.seed, 'qat': bool(args.qat),
                      'end_to_end': phases['end_to_end'],
                      'parameters': parameters,
                      'qat_tensors': qat_report['inventory']['tensor_count'] if qat_report else None,
                      'routes': sum(len(v['loads']) for v in route_summary['by_key'].values())}, indent=2))
    return 0 if result['status'] == 'passed' else 2


def compare(args):
    reports = {}
    routes = {}
    for seed in (42, 43):
        for mode in ('ref', 'qat'):
            path = args.root / f'run-{seed}-{mode}.json'
            reports[(seed, mode)] = json.loads(path.read_text())
            route_path = args.root / f'routes-{seed}-{mode}.pt'
            routes[(seed, mode)] = torch.load(route_path, map_location='cpu', weights_only=False)
    result = {'status': 'passed', 'seeds': []}
    for seed in (42, 43):
        ref, qat = reports[(seed, 'ref')], reports[(seed, 'qat')]
        ra, rb = routes[(seed, 'ref')], routes[(seed, 'qat')]
        same = 0; total = 0
        for key in ra:
            a = ra[key].detach().cpu(); b = rb[key].detach().cpu()
            if a.shape != b.shape:
                raise ValueError(f'route shape mismatch at {key}')
            same += int((torch.sort(a, -1).values == torch.sort(b, -1).values).all(-1).sum())
            total += a.shape[0]
        inv_ref = ref['parameter_inventory']['physical_parameter_numel']
        inv_qat = qat['parameter_inventory']['physical_parameter_numel']
        qat_inv = qat['qat_report']['inventory'] if qat['qat_report'] else None
        status = (ref['status'] == qat['status'] == 'passed' and inv_ref == inv_qat == PARAMETERS
                  and qat_inv and qat_inv['tensor_count'] == 96)
        result['seeds'].append({
            'seed': seed, 'status': 'passed' if status else 'failed',
            'parameter_inventory_equal': inv_ref == inv_qat == PARAMETERS,
            'qat_tensor_count': qat_inv['tensor_count'] if qat_inv else None,
            'qat_parameter_numel': qat_inv['parameter_numel'] if qat_inv else None,
            'qat_selected_fraction': qat['qat_report']['selected_fraction'] if qat['qat_report'] else None,
            'qat_packed_bytes': qat['qat_report']['packed']['total_bytes'] if qat['qat_report'] else None,
            'route_top2_agreement_fraction': same / max(1, total),
            'route_mismatch_tokens': total - same, 'route_tokens': total,
            'ref_loss': ref['losses'], 'qat_loss': qat['losses'],
            'ref_end_to_end': ref['phases']['end_to_end'],
            'qat_end_to_end': qat['phases']['end_to_end'],
            'ref_peak_allocated': ref['peak_allocated_bytes'],
            'qat_peak_allocated': qat['peak_allocated_bytes'],
            'ref_routing': ref['routing'], 'qat_routing': qat['routing'],
        })
        if not status:
            result['status'] = 'failed'
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'],
                      'seeds': [{k: v for k, v in row.items()
                                  if k in ('seed', 'status', 'route_top2_agreement_fraction',
                                           'qat_tensor_count', 'qat_selected_fraction')}
                                for row in result['seeds']]}, indent=2))
    return 0 if result['status'] == 'passed' else 2


def check(args):
    report = {}
    for mode, path in (('ref', REF_CONFIG), ('qat', QAT_CONFIG)):
        cfg = json.loads(Path(path).read_text())
        policy = validate_policy(cfg['training']['qat']) if mode == 'qat' else None
        seed_all(42)
        model = model_from(cfg)
        init = tensor_digest(model.named_parameters())
        qat_state = apply_expert_qat(model, policy) if policy else None
        optimizer, opt_policy = build_optimizer(model, cfg['training'])
        report[mode] = {'parameters': sum(p.numel() for p in model.parameters()),
                        'initialization_sha256': init,
                        'partition_plan_sha256': _partition_summary(opt_policy)['plan_sha256'],
                        'config_sha256': digest(cfg),
                        'qat_inventory': qat_state.inventory() if qat_state else None}
        if qat_state:
            payload, metadata = qat_state.pack()
            report[mode]['packed'] = metadata
            report[mode]['artifact_bytes_private'] = len(payload)
            qat_state.remove()
    result = {'status': 'passed' if (
        report['ref']['parameters'] == report['qat']['parameters'] == PARAMETERS
        and report['ref']['initialization_sha256'] == report['qat']['initialization_sha256']
        and report['ref']['partition_plan_sha256'] == report['qat']['partition_plan_sha256']
        and report['qat']['qat_inventory']['tensor_count'] == 96) else 'failed',
        'ref': report['ref'], 'qat': report['qat']}
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'],
                      'same_init': report['ref']['initialization_sha256'] == report['qat']['initialization_sha256'],
                      'same_partition': report['ref']['partition_plan_sha256'] == report['qat']['partition_plan_sha256'],
                      'qat_tensors': report['qat']['qat_inventory']['tensor_count']}, indent=2))
    return 0 if result['status'] == 'passed' else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('check', 'run', 'compare'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(42, 43), default=42)
    parser.add_argument('--qat', action='store_true')
    parser.add_argument('--artifact', type=Path, default=None)
    parser.add_argument('--routes', type=Path, default=None)
    parser.add_argument('--root', type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.mode == 'check':
        return check(args)
    if args.mode == 'run':
        return run(args)
    if args.root is None:
        parser.error('--root required for compare')
    return compare(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'QAT PROBE ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
