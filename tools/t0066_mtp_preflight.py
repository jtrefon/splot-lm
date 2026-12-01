"""T0066 MTP objective, offset-label integrity and 2+2 resume preflight."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from experiment import seed_all


def label_integrity(dataset, batches):
    bad = checked = 0
    for ids in batches[:4]:
        for block_id in ids:
            block = dataset.read_block(block_id)
            inputs, labels = t52.collate([block], 'cpu')
            label2 = labels[2][0].tolist()
            for t, value in enumerate(label2):
                if value == -100:
                    continue
                checked += 1
                if (t + 2 >= len(block['input_ids'])
                        or not block['valid'][t + 2]
                        or block['document_ids'][t + 2] != block['document_ids'][t]
                        or block['input_ids'][t + 2] != value):
                    bad += 1
    return {'checked': checked, 'bad': bad, 'passed': bad == 0}


def one_step(config, dataset, ids, mode, device):
    model, optimizer, _, _ = mtp.build(config, device, args.checkpoint)
    _, inputs, labels = mtp.batch(dataset, ids, device)
    output, grads = mtp.step(model, optimizer, mtp.objective, inputs, labels,
                             mode, device)
    return {
        'mode': mode,
        'total': float(output.total.detach()),
        'final_ntp': float(output.final_ntp.detach()),
        'early_ntp': float(output.early_ntp.detach()),
        'offset2': float(output.offset2.detach()),
        'balance': float(output.balance.detach()),
        'ntp_count': output.ntp_count,
        'offset2_count': output.offset2_count,
        'grads': grads,
    }


def resume(config, dataset, batches, mode, device, out):
    digests = {}
    model, optimizer, _, _ = mtp.build(config, device, args.checkpoint)
    for step in range(4):
        _, inputs, labels = mtp.batch(dataset, batches[step], device)
        mtp.step(model, optimizer, mtp.objective, inputs, labels, mode, device)
    digests['uninterrupted'] = mtp.common.digests(model, optimizer, device)
    mid = out / f'mid-{mode}.pt'
    t52.atomic_checkpoint(mid, {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'rng': mtp.common.snapshot_rng(device), 'step': 2,
        'mode': mode,
    })
    model2, optimizer2, _, _ = mtp.build(config, device, args.checkpoint)
    for step in range(2):
        _, inputs, labels = mtp.batch(dataset, batches[step], device)
        mtp.step(model2, optimizer2, mtp.objective, inputs, labels, mode, device)
    t52.atomic_checkpoint(mid, {
        'model': model2.state_dict(), 'optimizer': optimizer2.state_dict(),
        'rng': mtp.common.snapshot_rng(device), 'step': 2,
        'mode': mode,
    })
    model3, optimizer3, _, _ = mtp.build(config, device, mid)
    for step in (2, 3):
        _, inputs, labels = mtp.batch(dataset, batches[step], device)
        mtp.step(model3, optimizer3, mtp.objective, inputs, labels, mode, device)
    digests['resumed'] = mtp.common.digests(model3, optimizer3, device)
    digests['model_equal'] = digests['uninterrupted']['model'] == digests['resumed']['model']
    digests['optimizer_equal'] = digests['uninterrupted']['optimizer'] == digests['resumed']['optimizer']
    digests['rng_equal'] = digests['uninterrupted']['rng'] == digests['resumed']['rng']
    digests['passed'] = all(digests[key] for key in
                            ('model_equal', 'optimizer_equal', 'rng_equal'))
    return digests


def main():
    global args
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--order-run', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--updates', type=int, default=384)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('output must be empty')
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = mtp.load(args.config)
    run = mtp.load(args.order_run)
    state, start, batches, plan = mtp.continuation(run, args.checkpoint, args.updates)
    identity = state.get('identity', {})
    identity_ok = (identity.get('manifest_sha256') == dataset.manifest_sha256
                   and identity.get('config_sha256') == mtp.sha(config))
    if not identity_ok:
        raise RuntimeError('checkpoint identity mismatch')
    t50.configure_cuda()
    seed_all(config['training']['seed'])
    labels = label_integrity(dataset, batches)
    a0 = one_step(config, dataset, batches[0], 'A0', args.device)
    a2 = one_step(config, dataset, batches[0], 'A2', args.device)
    a0_grad = a0['grads']
    a2_grad = a2['grads']
    objective_ok = (
        a0_grad['offset_tensors'] == 0
        and a2_grad['offset_tensors'] == 2
        and a2_grad['offset_finite']
        and a2['offset2_count'] > 0
        and a0['offset2_count'] == 0
        and labels['passed'])
    resume_a0 = resume(config, dataset, batches, 'A0', args.device, out)
    resume_a2 = resume(config, dataset, batches, 'A2', args.device, out)
    result = {
        'schema': 'splot-t0066-mtp-preflight-v1',
        'checkpoint': {
            'sha256': mtp.sha_file(args.checkpoint),
            'bytes': args.checkpoint.stat().st_size,
            'step': state.get('step'), 'content_tokens': state.get('content_tokens'),
            'identity_ok': identity_ok,
        },
        'plan': plan,
        'labels': labels,
        'a0_one_step': a0,
        'a2_one_step': a2,
        'objective_passed': objective_ok,
        'resume_a0': resume_a0,
        'resume_a2': resume_a2,
        'passed': (objective_ok and labels['passed']
                   and resume_a0['passed'] and resume_a2['passed']),
        'test_blocks_read': False,
    }
    mtp.write(out / 'preflight.json', result)
    print(mtp.json.dumps({key: result[key] for key in
                          ('plan', 'labels', 'objective_passed',
                           'resume_a0', 'resume_a2', 'passed')}, indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
