"""T0039 bounded synthetic Nano CUDA probe for expert-first W4A32 QAT.

One complete optimizer update per fresh process. No real data, checkpoint,
sustained learning, native INT4 kernel or FP8 combination. Raw routes and the
packed artifact remain private; only scalar/aggregate metrics and hashes are
published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from context_probe import model_from, tensor_digest, _move_inputs, _partition_summary
from experiment import (assert_post_update_finite, digest, parameter_inventory,
                        optimizer_state_inventory, seed_all)
from optimizers import build_optimizer
from splot import ntp_loss
from splot.qat import (QATController, QATSchedule, validate_packed,
                       validate_policy)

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
            'input_min': int(ids.min()), 'input_max': int(ids.max()),
            'label_min': int(labels[1][labels[1].ne(-100)].min()),
            'label_max': int(labels[1][labels[1].ne(-100)].max()),
            'input_sha256': tensor_digest(
                [(f'input.{i}', value) for i, value in enumerate((ids, docs, pos, valid))] +
                [(f'label.{key}', value) for key, value in sorted(labels.items())])}
    return (ids, docs, pos, valid), labels, case


def validate_case(inputs, labels, case):
    ids, docs, pos, valid = inputs
    if ids.dtype != torch.long or labels[1].dtype != torch.long:
        raise ValueError('synthetic case must use int64 ids/labels')
    if case['input_min'] < 0 or case['input_max'] >= case['vocab']:
        raise ValueError('synthetic input token id outside V16384 vocabulary')
    if case['label_min'] < 0 or case['label_max'] >= case['vocab']:
        raise ValueError('synthetic label token id outside V16384 vocabulary')
    if case['input_sha256'] != tensor_digest(
            [(f'input.{i}', value) for i, value in enumerate((ids, docs, pos, valid))] +
            [(f'label.{key}', value) for key, value in sorted(labels.items())]):
        raise ValueError('synthetic case digest mismatch')
    return case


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
    schedule = QATSchedule.from_policy(policy) if policy is not None else None
    if schedule is not None and (schedule.total_updates != 1 or schedule.switch_update != 0):
        raise ValueError('CUDA requalification requires total_updates=1, switch_update=0')
    inputs, labels, case = build_case(512, args.seed)
    validate_case(inputs, labels, case)
    seed_all(args.seed)
    model = model_from(cfg)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != PARAMETERS:
        raise RuntimeError(f'parameter count mismatch: {parameters}')
    init = tensor_digest(model.named_parameters())
    model = model.to('cuda')
    controller = QATController(model, policy) if policy is not None else None
    if sum(p.numel() for p in model.parameters()) != parameters:
        raise RuntimeError('QAT changed parameter inventory')
    optimizer, optimizer_policy = build_optimizer(model, cfg['training'])
    moved_inputs, moved_labels = _move_inputs(inputs, labels, 'cuda')
    identity = {
        'input_sha256': case['input_sha256'], 'initialization_sha256': init,
        'partition_plan_sha256': _partition_summary(optimizer_policy)['plan_sha256'],
        'config_sha256': digest(cfg), 'qat': policy, 'schedule': schedule.report()
        if schedule is not None else None,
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
    qat_applied = controller.prepare_step(0) if controller is not None else False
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
    if controller is not None:
        controller.finish()
    assert_post_update_finite(model, optimizer, 'T0039 one complete update')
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
    strict_decode = None
    if controller is not None:
        payload, metadata = controller.pack()
        decoded = validate_packed(payload)
        strict_decode = {'status': 'passed', 'sha256': decoded['sha256'],
                         'tensor_count': decoded['tensor_count'],
                         'total_bytes': decoded['total_bytes']}
        qat_report = controller.report(parameters, packed=(payload, metadata))
        qat_report['schedule']['completed_updates'] = 1
        qat_report['schedule']['complete'] = True
        qat_report['schedule']['qat_applied_steps'] = [1] if qat_applied else []
        qat_report['schedule']['quantized_update_count'] = int(bool(qat_applied))
        qat_report['strict_decode'] = strict_decode
        if args.artifact:
            Path(args.artifact).write_bytes(payload)
        artifact_sha = hashlib.sha256(payload).hexdigest()
        artifact_bytes = len(payload)
    passed = (model_finite and optimizer_finite and gradients_finite
              and (controller is None or (qat_applied and strict_decode is not None)))
    result = {
        'status': 'passed' if passed else 'failed',
        'seed': args.seed, 'qat': bool(args.qat), 'policy': policy,
        'schedule': schedule.report() if schedule is not None else None,
        'qat_applied': bool(qat_applied),
        'input_case': case, 'identity': identity, 'parameters': parameters,
        'parameter_inventory': parameter_inventory(model),
        'qat_report': qat_report, 'strict_decode': strict_decode,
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
        input_case_equal = ref['input_case'] == qat['input_case']
        decode_ok = qat['strict_decode'] is not None and             qat['strict_decode']['status'] == 'passed'
        status = (ref['status'] == qat['status'] == 'passed' and inv_ref == inv_qat == PARAMETERS
                  and qat_inv and qat_inv['tensor_count'] == 96
                  and qat['qat_applied'] is True and decode_ok and input_case_equal)
        result['seeds'].append({
            'seed': seed, 'status': 'passed' if status else 'failed',
            'parameter_inventory_equal': inv_ref == inv_qat == PARAMETERS,
            'input_case_equal': input_case_equal,
            'input_case': qat['input_case'],
            'schedule': qat['schedule'],
            'qat_applied': qat['qat_applied'],
            'strict_decode': qat['strict_decode'],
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
    inputs, labels, case = build_case(512, 42)
    validate_case(inputs, labels, case)
    report = {}
    for mode, path in (('ref', REF_CONFIG), ('qat', QAT_CONFIG)):
        cfg = json.loads(Path(path).read_text())
        policy = validate_policy(cfg['training']['qat']) if mode == 'qat' else None
        schedule = QATSchedule.from_policy(policy) if policy is not None else None
        if schedule is not None and (schedule.total_updates != 1 or schedule.switch_update != 0):
            raise ValueError('CUDA check requires total_updates=1, switch_update=0')
        seed_all(42)
        model = model_from(cfg)
        init = tensor_digest(model.named_parameters())
        controller = QATController(model, policy) if policy is not None else None
        optimizer, opt_policy = build_optimizer(model, cfg['training'])
        report[mode] = {'parameters': sum(p.numel() for p in model.parameters()),
                        'initialization_sha256': init,
                        'partition_plan_sha256': _partition_summary(opt_policy)['plan_sha256'],
                        'config_sha256': digest(cfg), 'input_case': case,
                        'schedule': schedule.report() if schedule is not None else None,
                        'qat_inventory': controller.state.inventory() if controller else None}
        if controller is not None:
            try:
                applied = controller.prepare_step(0)
                payload, metadata = controller.pack()
                decoded = validate_packed(payload)
                report[mode].update({
                    'qat_applied': bool(applied), 'packed': metadata,
                    'artifact_bytes_private': len(payload),
                    'strict_decode': {'status': 'passed', 'sha256': decoded['sha256'],
                                      'tensor_count': decoded['tensor_count'],
                                      'total_bytes': decoded['total_bytes']},
                })
                if decoded['sha256'] != metadata['sha256']:
                    raise ValueError('strict decode digest mismatch')
            finally:
                controller.finish()
    result = {'status': 'passed' if (
        report['ref']['parameters'] == report['qat']['parameters'] == PARAMETERS
        and report['ref']['initialization_sha256'] == report['qat']['initialization_sha256']
        and report['ref']['partition_plan_sha256'] == report['qat']['partition_plan_sha256']
        and report['qat']['qat_inventory']['tensor_count'] == 96
        and report['qat']['qat_applied'] is True
        and report['qat']['strict_decode']['status'] == 'passed'
        and report['qat']['input_case']['input_min'] >= 0
        and report['qat']['input_case']['input_max'] < report['qat']['input_case']['vocab']
        and report['ref']['input_case'] == report['qat']['input_case']) else 'failed',
        'ref': report['ref'], 'qat': report['qat']}
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'],
                      'same_init': report['ref']['initialization_sha256'] == report['qat']['initialization_sha256'],
                      'same_partition': report['ref']['partition_plan_sha256'] == report['qat']['partition_plan_sha256'],
                      'qat_tensors': report['qat']['qat_inventory']['tensor_count'],
                      'input_min': case['input_min'], 'input_max': case['input_max'],
                      'vocab': case['vocab']}, indent=2))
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
