"""T0066 matched SPLOT A0/A2 continuation from the exact T0060 5M checkpoint."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import t0058_diagnostics as t58
import t0060_diagnostics as t60
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from experiment import (assert_post_update_finite, parameter_digest,
                        restore_rng, seed_all, snapshot_rng)
from pretraining_stream import IGNORE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--order-run', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--mode', choices=('A0', 'A2'), required=True)
    parser.add_argument('--updates', type=int, default=512)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--full-validation', action='store_true')
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--liveness', type=Path)
    args = parser.parse_args()
    started_wall = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('output must be empty')
    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()

    def stage(phase, step=0, **extra):
        if args.stage is not None:
            payload = {'updated_monotonic': time.monotonic(),
                       'phase': phase, 'mode': args.mode,
                       'step': step, 'updates': args.updates}
            payload.update(extra)
            mtp.write_atomic(args.stage, payload)

    stage('start')
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = mtp.load(args.config)
    panel = mtp.load(args.panel)
    panel_blocks = [dataset.read_block(i) for i in panel['block_ids']]
    meta = t58.segment_metadata(dataset)
    run = mtp.load(args.order_run)
    state, start, batches, plan = mtp.continuation(
        run, args.checkpoint, args.updates)
    identity = state.get('identity', {})
    if (identity.get('manifest_sha256') != dataset.manifest_sha256
            or identity.get('config_sha256') != mtp.sha(config)):
        raise RuntimeError('checkpoint identity mismatch')
    t50.configure_cuda()
    seed_all(config['training']['seed'])
    model, optimizer, _, _ = mtp.build(config, args.device, args.checkpoint)
    initial_model = {k: v.detach().clone()
                     for k, v in model.state_dict().items()}
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    initial_rng = snapshot_rng(args.device)

    def restore_initial():
        model.load_state_dict(initial_model)
        optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
        mtp.common.canonicalize_optimizer(optimizer)
        restore_rng(initial_rng)

    def batch(step):
        ids = batches[step]
        blocks, inputs, labels = mtp.batch(dataset, ids, args.device)
        return blocks, inputs, labels

    def update(inputs, labels):
        optimizer.zero_grad(set_to_none=True)
        output = mtp.objective(model, inputs, labels, args.mode)
        if not torch.isfinite(output.total):
            raise FloatingPointError('nonfinite objective')
        output.total.backward()
        grads = mtp.active_parameter_grads(model)
        if args.mode == 'A2' and (grads['offset_tensors'] != 2
                                  or not grads['offset_finite']):
            raise FloatingPointError('A2 offset head grad failure')
        if args.mode == 'A0' and grads['offset_tensors'] != 0:
            raise RuntimeError('A0 offset head received gradient')
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None):
            raise FloatingPointError('nonfinite gradient')
        optimizer.step()
        t50.sync(args.device)
        assert_post_update_finite(model, optimizer, 'update')
        return float(output.total.detach()), grads

    # Warm kernels, then restore the exact checkpoint state.
    _, warm_inputs, warm_labels = batch(0)
    restore_initial()
    update(warm_inputs, warm_labels)
    del warm_inputs, warm_labels
    gc.collect()
    torch.cuda.synchronize(args.device)
    restore_initial()
    initial_model_digest = parameter_digest(model)
    initial_optimizer_digest = t52.state_digest(optimizer.state_dict())
    stage('initial_panel')
    model.eval()
    initial_panel = mtp.evaluate_panel(model, panel_blocks, config, meta,
                                       args.device)
    model.train()
    stage('train', 0)
    torch.cuda.reset_peak_memory_stats(args.device)
    history = []
    started = time.perf_counter()
    for step in range(args.updates):
        end_to_end_started = time.perf_counter()
        data_started = time.perf_counter()
        blocks, inputs, labels = batch(step)
        data_seconds = time.perf_counter() - data_started
        ntp_labels = int(labels[1].ne(IGNORE).sum())
        offset2_labels = int(labels[2].ne(IGNORE).sum())
        valid_tokens = int(inputs[3].sum())
        t50.sync(args.device)
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        forward_started = time.perf_counter()
        output = mtp.objective(model, inputs, labels, args.mode)
        if not torch.isfinite(output.total):
            raise FloatingPointError('nonfinite objective')
        t50.sync(args.device)
        forward_seconds = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        output.total.backward()
        grads = mtp.active_parameter_grads(model)
        if args.mode == 'A2' and (grads['offset_tensors'] != 2
                                  or not grads['offset_finite']):
            raise FloatingPointError('A2 offset head grad failure')
        if args.mode == 'A0' and grads['offset_tensors'] != 0:
            raise RuntimeError('A0 offset head received gradient')
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None):
            raise FloatingPointError('nonfinite gradient')
        t50.sync(args.device)
        backward_seconds = time.perf_counter() - backward_started
        optimizer_started = time.perf_counter()
        optimizer.step()
        t50.sync(args.device)
        optimizer_seconds = time.perf_counter() - optimizer_started
        check_started = time.perf_counter()
        assert_post_update_finite(model, optimizer, f'step {step + 1}')
        check_seconds = time.perf_counter() - check_started
        log_started = time.perf_counter()
        labels_cpu = labels[1].detach().cpu().tolist()
        order_digest = mtp.sha({'step': step + 1, 'block_ids': batches[step],
                                'labels': labels_cpu})
        log_seconds = time.perf_counter() - log_started
        step_seconds = time.perf_counter() - step_started
        end_to_end_seconds = time.perf_counter() - end_to_end_started
        row = {
            'step': step + 1, 'block_ids': batches[step],
            'valid_tokens': valid_tokens, 'ntp_labels': ntp_labels,
            'offset2_labels': offset2_labels,
            'data_seconds': data_seconds,
            'forward_seconds': forward_seconds,
            'backward_seconds': backward_seconds,
            'optimizer_seconds': optimizer_seconds,
            'check_seconds': check_seconds, 'log_seconds': log_seconds,
            'step_seconds': step_seconds,
            'end_to_end_seconds': end_to_end_seconds,
            'total': float(output.total.detach()),
            'final_ntp': float(output.final_ntp.detach()),
            'early_ntp': float(output.early_ntp.detach()),
            'offset2': float(output.offset2.detach()),
            'balance': float(output.balance.detach()),
            'ntp_count': output.ntp_count,
            'offset2_count': output.offset2_count,
            'grads': grads, 'order_digest': order_digest,
        }
        history.append(row)
        if args.stage is not None:
            mtp.write_atomic(args.stage, {
                'updated_monotonic': time.monotonic(),
                'phase': 'train', 'mode': args.mode,
                'step': step + 1, 'updates': args.updates,
                'total': row['total'], 'final_ntp': row['final_ntp'],
                'offset2': row['offset2'],
            })
    training_seconds = time.perf_counter() - started
    stage('final_panel', args.updates)
    model.eval()
    final_panel = mtp.evaluate_panel(model, panel_blocks, config, meta,
                                     args.device)
    stage('full_validation', args.updates)
    full_validation = (t56.evaluate_real(model, dataset, config,
                                         device=args.device)
                       if args.full_validation else None)
    stage('routing', args.updates)
    routing = t58.instrument_routes(model, panel_blocks, config, meta,
                                    args.device)
    invariant = all(row['assignment_count'] == row['expected_assignments']
                    for row in routing['rows'])
    final_model_digest = parameter_digest(model)
    final_optimizer_digest = t52.state_digest(optimizer.state_dict())
    rng_state = snapshot_rng(args.device)
    rng_digest = t52.rng_digest(rng_state)
    stage('checkpoint', args.updates)
    checkpoint = out / 'checkpoint.pt'
    t52.atomic_checkpoint(checkpoint, {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'rng': rng_state, 'step': args.updates,
        'mode': args.mode,
        'config_sha256': mtp.sha(config),
        'manifest_sha256': dataset.manifest_sha256,
        'panel_sha256': mtp.sha(panel),
        'plan_sha256': mtp.sha(plan),
        'start_step': start,
        'initial_model_digest': initial_model_digest,
        'final_model_digest': final_model_digest,
        'final_optimizer_digest': final_optimizer_digest,
        'rng_digest': rng_digest,
    })
    steady_rows = history[4:] if len(history) > 4 else history
    steady = [row['end_to_end_seconds'] for row in steady_rows]
    result = {
        'schema': 'splot-t0066-mtp-arm-v1',
        'mode': args.mode,
        'config_sha256': mtp.sha(config),
        'manifest_sha256': dataset.manifest_sha256,
        'panel_sha256': mtp.sha(panel),
        'plan': plan,
        'seed': config['training']['seed'],
        'updates': args.updates,
        'batch_size': 8,
        'start_step': start,
        'initial_model_digest': initial_model_digest,
        'initial_optimizer_digest': initial_optimizer_digest,
        'final_model_digest': final_model_digest,
        'final_optimizer_digest': final_optimizer_digest,
        'rng_digest': rng_digest,
        'initial_panel': initial_panel,
        'final_panel': final_panel,
        'full_validation': full_validation,
        'training_seconds': training_seconds,
        'full_wall_seconds': time.perf_counter() - started_wall,
        'steady_step_seconds': {
            'n': len(steady), 'median': statistics.median(steady),
            'mean': statistics.mean(steady), 'min': min(steady),
            'max': max(steady),
            'p90': sorted(steady)[int(.9 * (len(steady) - 1))],
        },
        'step_seconds_sum': sum(row['step_seconds'] for row in history),
        'end_to_end_seconds_sum': sum(row['end_to_end_seconds']
                                      for row in history),
        'forward_seconds_sum': sum(row['forward_seconds'] for row in history),
        'backward_seconds_sum': sum(row['backward_seconds'] for row in history),
        'optimizer_seconds_sum': sum(row['optimizer_seconds']
                                     for row in history),
        'check_seconds_sum': sum(row['check_seconds'] for row in history),
        'log_seconds_sum': sum(row['log_seconds'] for row in history),
        'data_seconds_sum': sum(row['data_seconds'] for row in history),
        'tokens_per_second': sum(row['valid_tokens'] for row in history)
        / sum(row['end_to_end_seconds'] for row in history),
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(args.device),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(args.device),
        'routing': {
            'rows': len(routing['rows']),
            'global_dead': routing['global_dead'],
            'assignment_invariant': invariant,
            'cell_absences': sum(row['dead_cell_experts']
                                 for row in routing['rows']),
        },
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'test_blocks_read': False,
        'history': history,
    }
    mtp.write(out / 'run.json', result)
    if heartbeat is not None:
        heartbeat.stop()
    if args.stage is not None:
        mtp.write_atomic(args.stage, {
            'updated_monotonic': time.monotonic(), 'phase': 'done',
            'mode': args.mode, 'step': args.updates, 'updates': args.updates,
        })
    print(json.dumps({key: result[key] for key in (
        'mode', 'updates', 'plan', 'steady_step_seconds',
        'training_seconds', 'full_wall_seconds',
        'peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes',
        'final_panel', 'final_model_digest', 'final_optimizer_digest',
        'rng_digest')}, indent=2))


if __name__ == '__main__':
    main()
