"""Shared T0066 native-MTP continuation, evaluation and runtime helpers."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0064_common as common
from pretraining_stream import IGNORE
from splot.mtp import training_objective


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def write_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha(value):
    return hashlib.sha256(t52.canonical(value)).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Heartbeat:
    def __init__(self, path, interval=5.0):
        self.path = Path(path)
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.interval):
            write_atomic(self.path, {
                'updated_monotonic': time.monotonic(),
                'phase': 'heartbeat',
            })

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


def continuation(run, checkpoint, updates):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    start = state.get('order_count')
    if state.get('step') != start:
        raise RuntimeError('checkpoint step/order mismatch')
    if not 1 <= updates <= len(run['history']) - start:
        raise RuntimeError('insufficient continuation steps')
    rows = run['history'][start:start + updates]
    batches = [row['block_ids'] for row in rows]
    flat = [block_id for batch in batches for block_id in batch]
    if len(set(flat)) != len(flat):
        raise RuntimeError('continuation repeats a block')
    return state, start, batches, {
        'start_step': start,
        'updates': updates,
        'unique_blocks': len(flat),
        'content_targets': sum(row['content_tokens'] for row in rows),
        'ntp_labels': sum(row['ntp_labels'] for row in rows),
        'valid_tokens': sum(row['valid_tokens'] for row in rows),
        'order_sha256': sha(batches),
    }


def build(config, device, checkpoint):
    model, family, optimizer, objective, identity = common.build(
        config, device, checkpoint)
    if family != 'splot':
        raise RuntimeError('SPLOT-only MTP continuation')
    model.train()
    return model, optimizer, objective, identity


def batch(dataset, ids, device):
    blocks = [dataset.read_block(i) for i in ids]
    return blocks, *t52.collate(blocks, device)


def active_parameter_grads(model):
    offset = []
    other = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = parameter.grad.detach()
        if name.startswith(('offset_projection.', 'offset_norm.')):
            offset.append((name, float(value.norm()), bool(torch.isfinite(value).all())))
        else:
            other.append(float(value.norm()))
    return {
        'offset_tensors': len(offset),
        'offset_finite': all(row[2] for row in offset),
        'offset_norm_sum': sum(row[1] for row in offset),
        'other_tensors': len(other),
        'other_finite': all(torch.isfinite(torch.tensor(other)).tolist()),
        'other_norm_sum': sum(other),
    }


def objective(model, inputs, labels, mode):
    return training_objective(
        model, inputs, labels, mode=mode, loops=2,
        depth_weight=.25, offset_weight=.25, balance_weight=.01)


def step(model, optimizer, objective_fn, inputs, labels, mode, device):
    optimizer.zero_grad(set_to_none=True)
    output = objective_fn(model, inputs, labels, mode)
    if not torch.isfinite(output.total):
        raise FloatingPointError('nonfinite objective')
    output.total.backward()
    grads = active_parameter_grads(model)
    if not grads['other_finite'] or (mode == 'A2' and not grads['offset_finite']):
        raise FloatingPointError('nonfinite gradient')
    if mode == 'A2' and grads['offset_tensors'] != 2:
        raise RuntimeError('A2 offset head did not receive gradients')
    if mode != 'A2' and grads['offset_tensors'] != 0:
        raise RuntimeError('inactive offset head received gradients')
    if not all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None):
        raise FloatingPointError('nonfinite gradient')
    optimizer.step()
    t50.sync(device)
    return output, grads


def evaluate_panel(model, blocks, config, meta, device, batch_size=8):
    """Final NTP plus early NTP and offset-2 held metrics with calibration."""
    model.eval()
    totals = {
        'blocks': 0, 'valid_tokens': 0,
        'ntp_labels': 0, 'ntp_nll': 0.0, 'ntp_correct': 0,
        'early_labels': 0, 'early_nll': 0.0, 'early_correct': 0,
        'offset2_labels': 0, 'offset2_nll': 0.0, 'offset2_correct': 0,
        'offset2_bytes': 0,
    }
    depth = {1: {'labels': 0, 'nll': 0.0, 'correct': 0},
             2: {'labels': 0, 'nll': 0.0, 'correct': 0}}
    bins = [[0, 0, 0.0, 0.0] for _ in range(10)]
    content_bytes = 0
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch_blocks = blocks[start:start + batch_size]
            inputs, labels = t52.collate(batch_blocks, device)
            out = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
            final_logits = out.logits[2]
            early_logits = out.logits[1]
            final_nll = F.cross_entropy(
                final_logits.float().reshape(-1, final_logits.shape[-1]),
                labels[1].reshape(-1), reduction='none').reshape(labels[1].shape)
            early_nll = F.cross_entropy(
                early_logits.float().reshape(-1, early_logits.shape[-1]),
                labels[1].reshape(-1), reduction='none').reshape(labels[1].shape)
            for row, block in enumerate(batch_blocks):
                _, content_positions, bytes_row = t50._block_targets(
                    block, labels[1][row].detach().cpu())
                content_bytes += bytes_row
                totals['blocks'] += 1
                totals['valid_tokens'] += int(inputs[3][row].sum())
                mask = labels[1][row].ne(IGNORE)
                totals['ntp_labels'] += int(mask.sum())
                totals['ntp_nll'] += float(final_nll[row][mask].sum())
                totals['ntp_correct'] += int(
                    (final_logits[row].argmax(-1)[mask]
                     == labels[1][row][mask]).sum())
                totals['early_labels'] += int(mask.sum())
                totals['early_nll'] += float(early_nll[row][mask].sum())
                totals['early_correct'] += int(
                    (early_logits[row].argmax(-1)[mask]
                     == labels[1][row][mask]).sum())
                off_mask = labels[2][row].ne(IGNORE)
                off_count = int(off_mask.sum())
                totals['offset2_labels'] += off_count
                if off_count:
                    totals['offset2_bytes'] += sum(
                        block['token_byte_lengths'][p + 1]
                        for p in off_mask.nonzero().flatten().tolist()
                        if p + 1 < len(block['token_byte_lengths']))
                for r in (1, 2):
                    logits = out.offset2[r]
                    nll = F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        labels[2].reshape(-1), reduction='none').reshape(labels[2].shape)
                    totals['offset2_nll'] += float(nll[row][off_mask].sum())
                    totals['offset2_correct'] += int(
                        (logits[row].argmax(-1)[off_mask]
                         == labels[2][row][off_mask]).sum())
                    depth[r]['labels'] += off_count
                    depth[r]['nll'] += float(nll[row][off_mask].sum())
                    depth[r]['correct'] += int(
                        (logits[row].argmax(-1)[off_mask]
                         == labels[2][row][off_mask]).sum())
                if off_count:
                    probs = out.offset2[2][row].float().softmax(-1)
                    conf = probs.max(-1).values[off_mask]
                    correct = (out.offset2[2][row].argmax(-1)[off_mask]
                               == labels[2][row][off_mask])
                    for c, ok in zip(conf.tolist(), correct.tolist()):
                        index = min(9, int(c * 10))
                        bins[index][0] += 1
                        bins[index][1] += int(ok)
                        bins[index][2] += c
                        bins[index][3] += int(ok)
    def ratio(nll, labels):
        return nll / labels if labels else None
    ece = 0.0
    total = sum(row[0] for row in bins)
    for count, correct, conf, _ in bins:
        if count:
            ece += count / total * abs(conf / count - correct / count)
    return {
        'blocks': totals['blocks'],
        'valid_tokens': totals['valid_tokens'],
        'ntp_labels': totals['ntp_labels'],
        'ntp_nll': ratio(totals['ntp_nll'], totals['ntp_labels']),
        'ntp_bpb': (totals['ntp_nll'] / (torch.log(torch.tensor(2.0)).item()
                                         * content_bytes) if content_bytes else None),
        'ntp_accuracy': (totals['ntp_correct'] / totals['ntp_labels']
                         if totals['ntp_labels'] else None),
        'ntp_content_bytes': content_bytes,
        'early_ntp_nll': ratio(totals['early_nll'], totals['early_labels']),
        'early_ntp_accuracy': (totals['early_correct'] / totals['early_labels']
                               if totals['early_labels'] else None),
        'offset2_labels': totals['offset2_labels'],
        'offset2_depth_labels': totals['offset2_labels'] * 2,
        'offset2_nll': (totals['offset2_nll'] / (2 * totals['offset2_labels'])
                        if totals['offset2_labels'] else None),
        'offset2_accuracy': (totals['offset2_correct'] / (2 * totals['offset2_labels'])
                             if totals['offset2_labels'] else None),
        'offset2_bpb': (totals['offset2_nll']
                        / (2 * torch.log(torch.tensor(2.0)).item()
                           * totals['offset2_bytes'])
                        if totals['offset2_bytes'] else None),
        'offset2_content_bytes': totals['offset2_bytes'],
        'offset2_depth': {
            str(r): {
                'labels': depth[r]['labels'],
                'nll': ratio(depth[r]['nll'], depth[r]['labels']),
                'accuracy': (depth[r]['correct'] / depth[r]['labels']
                             if depth[r]['labels'] else None),
            } for r in (1, 2)},
        'offset2_depth2_ece': ece,
        'offset2_depth2_calibration_bins': bins,
    }
