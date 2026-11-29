"""Experiment harness: synthetic fixtures plus opt-in real-stream and MPS paths.

Synthetic modes remain the default. Real-stream mode requires an externally
pinned provenance record and never marks a run as a fixture. Apple MPS is an
explicit opt-in device; silent CPU fallback is disabled.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import time
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch

from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        is_hybrid_optimizer, optimizer_state_inventory)
from splot.qat import (QATController, QATSchedule, deployed_state,
                       select_expert_qat, validate_policy as validate_qat_policy)
from splot.fp8 import (aggregate_fp8_diagnostics, clear_fp8_weight_cache,
                       convert_selected_linears, fp8_assert_finite, fp8_diagnostics,
                       fp8_runtime_probe, has_fp8, reset_fp8_audit)

SHARD_FORMAT = 'splot-tokenized-shards-v2'
STREAM_MODE = 'synthetic-stream-v1'
REAL_STREAM_MODE = 'real-stream-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def git_identity(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=normal'):
        raise RuntimeError('run from clean checkout; put outputs outside repository')
    return git('rev-parse', 'HEAD')


def atomic_save(value, path, *, tensor=False):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    if tensor:
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def resolve_precision(device, precision):
    """Resolve the requested training precision and reject silent fallback."""
    if precision not in ('fp32', 'bf16', 'fp8'):
        raise ValueError('precision must be fp32, bf16 or fp8')
    dev = torch.device(device)
    if precision == 'fp32':
        return {'requested': 'fp32', 'policy': 'fp32', 'autocast_dtype': None,
                'autocast_dtype_name': None, 'probe_dtype': 'not_run', 'bf16_supported': None}
    if dev.type != 'cuda' and precision == 'fp8':
        raise RuntimeError('fp8 requires a CUDA device')
    supported = None
    if dev.type == 'cuda':
        supported = torch.cuda.is_bf16_supported()
        if not supported:
            raise RuntimeError('CUDA BF16 is not supported on this device')
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
        probe = torch.nn.functional.linear(torch.ones(2, 4, device=dev), torch.ones(4, 4, device=dev))
    if probe.dtype != torch.bfloat16:
        raise RuntimeError(f'BF16 autocast unavailable on {dev.type}: probe projection returned {probe.dtype}')
    if precision == 'fp8':
        fp8_probe = fp8_runtime_probe(dev)
        if not fp8_probe.get('available'):
            raise RuntimeError('native FP8 unavailable: ' + str(fp8_probe.get('error')))
        return {'requested': 'fp8', 'policy': 'fp8-native-autograd-bf16-residual',
                'autocast_dtype': torch.bfloat16, 'autocast_dtype_name': 'bfloat16',
                'probe_dtype': 'bfloat16', 'bf16_supported': supported,
                'fp8_probe': fp8_probe}
    return {'requested': 'bf16', 'policy': 'bf16-autocast-fp32-master',
            'autocast_dtype': torch.bfloat16, 'autocast_dtype_name': 'bfloat16',
            'probe_dtype': 'bfloat16', 'bf16_supported': supported}


def batch_indices(n, batch_size, step, seed):
    if min(n, batch_size) < 1 or step < 0:
        raise ValueError('invalid schedule')
    batches = math.ceil(n/batch_size)
    epoch, index = divmod(step, batches)
    order = list(range(n)); random.Random(seed+epoch).shuffle(order)
    return order[index*batch_size:(index+1)*batch_size]


def collate(blocks, indices, device):
    rows = [blocks[i] for i in indices]
    inputs = tuple(torch.tensor([r[k] for r in rows], device=device) for k in
                   ('input_ids', 'document_ids', 'position_ids', 'valid'))
    labels = {k: torch.tensor([r['labels'][k] for r in rows], device=device) for k in (1, 2)}
    return inputs, labels


def sync(device):
    kind = torch.device(device).type
    if kind == 'cuda':
        torch.cuda.synchronize(device)
    elif kind == 'mps':
        torch.mps.synchronize()


def load_shard_dataset(root, manifest_sha256, *, expected_vocab, expected_length):
    """Load one verified synthetic v2 manifest and expose train/validation only."""
    from tokenized_shards import load_dataset
    if not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64 or any(
            character not in '0123456789abcdef' for character in manifest_sha256):
        raise ValueError('manifest SHA-256 must be 64 lowercase hex characters')
    dataset = load_dataset(Path(root), manifest_sha256)
    manifest = dataset['manifest']
    if manifest.get('format') != SHARD_FORMAT or manifest.get('version') != 2:
        raise ValueError('only splot-tokenized-shards-v2 is supported')
    tokenizer = manifest['tokenizer']
    if tokenizer['actual_vocab_size'] != expected_vocab:
        raise ValueError('dataset tokenizer vocabulary does not match model vocabulary')
    if manifest['pack_config']['length'] != expected_length:
        raise ValueError('dataset block length does not match sequence length')
    blocks = {}
    for split in ('train', 'validation'):
        selected = []
        for block in dataset['blocks']:
            if block['split'] != split:
                continue
            converted = dict(block)
            converted['labels'] = {int(key): list(value)
                                   for key, value in block['labels'].items()}
            selected.append(converted)
        if not selected:
            raise ValueError(f'dataset has no {split} blocks')
        blocks[split] = selected
    summary = {
        'format': manifest['format'],
        'version': manifest['version'],
        'manifest_sha256': manifest_sha256,
        'tokenizer': dict(tokenizer),
        'logical_digest': manifest['logical_digest'],
        'packed_logical_digest': manifest['packed_logical_digest'],
        'physical_manifest_digest': manifest['physical_manifest_digest'],
        'counts': manifest['counts'],
        'pack_config': dict(manifest['pack_config']),
        'source_identity': dict(manifest['source_identity']),
        'training_splits': ['train', 'validation'],
    }
    return blocks, summary


def annotate_fp8_policy(fp8_policy, optimizer_policy):
    if fp8_policy is not None:
        fp8_policy['optimizer'] = optimizer_policy['name']
        fp8_policy['adamw_only'] = optimizer_policy['name'] == 'adamw'
    return fp8_policy


def assert_post_update_finite(model, optimizer, stage='post-update'):
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(f'nonfinite master weight {name} at {stage}')
    assert_optimizer_state_finite(optimizer, stage)


def assert_loss_finite(objective, stage='forward'):
    for name in ('total', 'final_ntp', 'early_ntp', 'offset2', 'balance'):
        value = getattr(objective, name, None)
        if value is not None and not torch.isfinite(value).all():
            raise FloatingPointError(f'nonfinite {name} at {stage}')


def resolve_model_family(config):
    """Return the explicit model family; absence preserves legacy SPLOT."""
    family = config.get('model_family', 'splot')
    if family not in ('splot', 'dense-ntp'):
        raise ValueError(f'unknown model_family: {family!r}')
    return family


def validate_dense_config(config, training):
    """Fail closed for the dense NTP-only comparator."""
    if 'recurrence' in config or 'expert_intermediate' in config:
        raise ValueError('dense-ntp must not contain recurrence/expert configuration')
    if training.get('mode') != 'A0' or training.get('loops') != 1:
        raise ValueError('dense-ntp requires mode A0 and loops 1')
    if training.get('precision') not in ('fp32', 'bf16'):
        raise ValueError('dense-ntp supports only fp32 or bf16')
    if training.get('fp8_weight_reuse', False):
        raise ValueError('dense-ntp does not support FP8 weight reuse')
    for key in ('depth_weight', 'offset_weight', 'balance_weight'):
        if training.get(key, 0) not in (0, 0.0):
            raise ValueError(f'dense-ntp does not support {key}')


def dense_ntp_objective(model, inputs, labels):
    """A0-compatible objective: final NTP only, auxiliary fields zero."""
    from splot.dense import ntp_loss
    from splot.mtp import Objective
    if not isinstance(labels, dict) or 1 not in labels:
        raise ValueError('dense NTP labels missing offset-1')
    logits, _ = model(*inputs)
    final = ntp_loss(logits, labels[1])
    zero = final.new_zeros(())
    return Objective(final, final, zero, zero,
                     int(labels[1].ne(-100).sum()), 0, zero)


def parameter_inventory(model):
    """Physical and gradient-present inventory; dormant MTP is reported separately."""
    named = list(model.named_parameters())
    physical = [p for _, p in named]
    gradient = [p for _, p in named if p.grad is not None]
    mtp = [p for name, p in named if name.startswith('offset_')]
    dormant = [p for name, p in named
               if name.startswith('offset_') and p.grad is None]
    return {
        'physical_parameter_tensors': len(physical),
        'physical_parameter_numel': sum(p.numel() for p in physical),
        'gradient_present_parameter_tensors': len(gradient),
        'gradient_present_parameter_numel': sum(p.numel() for p in gradient),
        'mtp_parameter_tensors': len(mtp),
        'mtp_parameter_numel': sum(p.numel() for p in mtp),
        'dormant_mtp_parameter_tensors': len(dormant),
        'dormant_mtp_parameter_numel': sum(p.numel() for p in dormant),
    }


def parameter_digest(model):
    """Deterministic digest of named parameter bytes for stream evidence."""
    hasher = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        value = parameter.detach().cpu().contiguous()
        hasher.update(name.encode('utf-8'))
        hasher.update(str(tuple(value.shape)).encode('ascii'))
        hasher.update(str(value.dtype).encode('ascii'))
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def snapshot_rng(device):
    kind = torch.device(device).type
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if kind == 'cuda' else None,
            'mps': torch.mps.get_rng_state() if kind == 'mps' else None}


def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    if state['cuda'] is not None: torch.cuda.set_rng_state_all(state['cuda'])
    if state.get('mps') is not None: torch.mps.set_rng_state(state['mps'])


def train(model, optimizer, blocks, objective, identity, out, *, steps, batch_size, seed, device,
          resume=False, autocast_dtype=None, post_update_check=False,
          checkpoint_interval=1, checkpoint_stats=None, qat_controller=None,
          batch_loader=None):
    """One optimizer step per batch. Checkpoint is sole authoritative progress ledger."""
    if autocast_dtype is not None and autocast_dtype != torch.bfloat16:
        raise ValueError('autocast dtype must be bfloat16')
    if type(checkpoint_interval) is not int or checkpoint_interval < 1:
        raise ValueError('checkpoint interval must be a positive integer')
    if checkpoint_stats is None:
        checkpoint_stats = {}
    checkpoint_stats.update({'interval': checkpoint_interval, 'writes': 0,
                             'write_seconds': 0., 'bytes_total': 0,
                             'bytes_last': 0, 'write_steps': []})
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cp = out/'checkpoint.pt'
    if resume:
        # Only resume self-produced trusted checkpoints; Python RNG uses tuples.
        state = torch.load(cp, map_location='cpu', weights_only=True)
        if state['identity'] != identity: raise ValueError('run identity mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng']); history = state['history']
        if has_fp8(model): clear_fp8_weight_cache(model)
    else:
        if cp.exists() or any(out.iterdir()): raise FileExistsError('new run directory must be empty')
        history = []
    checkpoint_stats['initial_history_steps'] = len(history)
    if steps < len(history): raise ValueError('steps is total target, not additional steps')
    fp8_enabled = has_fp8(model)
    post_update_check = bool(post_update_check or fp8_enabled or is_hybrid_optimizer(optimizer))
    model.train()
    for step in range(len(history), steps):
        if batch_loader is None:
            indices = batch_indices(len(blocks), batch_size, step, seed)
            inputs, labels = collate(blocks, indices, device)
        else:
            indices, rows = batch_loader(step)
            if not rows: raise ValueError('empty stream batch')
            inputs, labels = collate(rows, list(range(len(rows))), device)
        if not labels[1].ne(-100).any(): raise ValueError('empty NTP batch')
        if torch.device(device).type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
        if fp8_enabled: reset_fp8_audit(model)
        sync(device); start = time.perf_counter()
        qat_applied = (qat_controller.prepare_step(step)
                       if qat_controller is not None else None)
        optimizer.zero_grad(set_to_none=True)
        audit = None
        try:
            with (torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype)
                  if autocast_dtype is not None else nullcontext()):
                o = objective(model, inputs, labels)
            if not torch.isfinite(o.total): raise FloatingPointError('nonfinite objective')
            if fp8_enabled:
                assert_loss_finite(o, 'forward')
                fp8_assert_finite(model, 'forward')
            o.total.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('nonfinite gradient')
            if fp8_enabled: fp8_assert_finite(model, 'backward')
            audit = fp8_diagnostics(model) if fp8_enabled else None
        except Exception:
            if fp8_enabled: clear_fp8_weight_cache(model)
            raise
        if fp8_enabled: clear_fp8_weight_cache(model)
        optimizer.step(); sync(device)
        if post_update_check:
            assert_post_update_finite(model, optimizer, f'post-update step {step+1}')
        elapsed = time.perf_counter()-start
        row = {'step':step+1, 'batch_indices':indices, 'valid_tokens':int(inputs[3].sum()),
               'ntp_labels':int(labels[1].ne(-100).sum()), 'offset2_labels_available':int(labels[2].ne(-100).sum()),
               'objective':float(o.total.detach()), 'final_ntp':float(o.final_ntp.detach()),
               'early_ntp':float(o.early_ntp.detach()), 'offset2':float(o.offset2.detach()),
               'balance':float(o.balance.detach()), 'step_seconds':elapsed,
               'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(device) if torch.device(device).type=='cuda' else None,
               'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(device) if torch.device(device).type=='cuda' else None,
               'mps_allocated_bytes':torch.mps.current_allocated_memory() if torch.device(device).type=='mps' else None,
               'mps_driver_allocated_bytes':torch.mps.driver_allocated_memory() if torch.device(device).type=='mps' else None}
        if audit is not None:
            row['audit'] = audit
        if qat_controller is not None:
            row['qat_applied'] = bool(qat_applied)
        history.append(row)
        checkpoint_stats['final_history_steps'] = len(history)
        if (step+1) % checkpoint_interval == 0 or step+1 == steps:
            write_started = time.perf_counter()
            atomic_save({'identity':identity, 'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
                         'rng':snapshot_rng(device), 'history':history}, cp, tensor=True)
            checkpoint_stats['write_seconds'] += time.perf_counter() - write_started
            checkpoint_stats['writes'] += 1
            checkpoint_stats['bytes_last'] = cp.stat().st_size
            checkpoint_stats['bytes_total'] += checkpoint_stats['bytes_last']
            checkpoint_stats['write_steps'].append(step+1)
    checkpoint_stats['final_history_steps'] = len(history)
    return history


@torch.no_grad()
def evaluate(model, blocks, predict, *, batch_size, device, autocast_dtype=None):
    if autocast_dtype is not None and autocast_dtype != torch.bfloat16:
        raise ValueError('autocast dtype must be bfloat16')
    fp8_enabled = has_fp8(model)
    if fp8_enabled:
        reset_fp8_audit(model)
        clear_fp8_weight_cache(model)
    model.eval(); nll=0.; count=0
    for i in range(0,len(blocks),batch_size):
        x,y=collate(blocks,list(range(i,min(i+batch_size,len(blocks)))),device)
        with (torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype)
              if autocast_dtype is not None else nullcontext()):
            logits=predict(model,x)
        if fp8_enabled:
            fp8_assert_finite(model, 'evaluation')
            if not torch.isfinite(logits).all():
                raise FloatingPointError('nonfinite evaluation logits')
        nll+=float(torch.nn.functional.cross_entropy(logits.float().flatten(0,1),y[1].flatten(),ignore_index=-100,reduction='sum'))
        count+=int(y[1].ne(-100).sum())
    if not count or not math.isfinite(nll): raise ValueError('invalid validation')
    result = {'ntp_labels':count,'nll_sum':nll,'mean_nll':nll/count,'perplexity':math.exp(nll/count)}
    if fp8_enabled:
        result['fp8_audit'] = fp8_diagnostics(model)
        result['fp8_cache_scope'] = 'cleared-before-and-after-evaluation'
        clear_fp8_weight_cache(model)
        reset_fp8_audit(model)
    return result


def logical_macs(blocks, indices, count_document):
    """Sum unpadded document contractions; not actual padded kernel work."""
    return sum(count_document(n) for i in indices
               for n in Counter(d for d in blocks[i]['document_ids'] if d >= 0).values())


def main():
    from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM, training_objective
    from data_fixture import synthetic_documents, split_documents, pack, manifest
    from accounting import DenseShape, Shape, account, dense_account
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--steps',type=int,required=True); p.add_argument('--device',choices=('cpu','cuda','mps'),default='cpu')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dataset-root',type=Path,default=None)
    p.add_argument('--manifest-sha256',default=None)
    p.add_argument('--source-snapshot-sha256',default=None)
    p.add_argument('--tokenizer-artifact',type=Path,default=None)
    p.add_argument('--provenance',type=Path,default=None)
    p.add_argument('--provenance-sha256',default=None)
    p.add_argument('--checkpoint-interval',type=int,default=None); a=p.parse_args()
    if a.steps<1: p.error('steps must be positive')
    root=Path(__file__).resolve().parents[1]; commit=git_identity(root)
    if a.out.resolve().is_relative_to(root): p.error('output must be outside checkout')
    c=json.loads(a.config.read_text()); t=c['training']; d=DenseConfig(**c['dense'])
    family=resolve_model_family(c)
    if family=='dense-ntp':
        try: validate_dense_config(c,t)
        except ValueError as exc: p.error(str(exc))
        rc=None
    else:
        rc=RecurrentConfig(dense=d,**c['recurrence'])
    qat_policy = None
    qat_schedule = None
    if 'qat' in t and t['qat'] is not None:
        try:
            qat_policy = validate_qat_policy(t['qat'])
            qat_schedule = QATSchedule.from_policy(qat_policy)
        except (ValueError, TypeError) as exc:
            p.error(str(exc))
        if family != 'splot':
            p.error('qat requires the SPLOT model family')
        if t['precision'] != 'fp32':
            p.error('qat requires precision fp32')
        if rc.gdn_algorithm != 'chunk64':
            p.error('qat requires gdn_algorithm chunk64')
        if a.steps > qat_schedule.total_updates:
            p.error('steps exceeds qat.total_updates fixed budget')
    if t['data'] not in ('synthetic-v1','synthetic-shards-v2','pilot-blocks-v1',STREAM_MODE,REAL_STREAM_MODE):
        p.error(f'data must be synthetic-v1, synthetic-shards-v2, pilot-blocks-v1, {STREAM_MODE} or {REAL_STREAM_MODE}')
    stream_mode = t['data']==STREAM_MODE
    real_mode = t['data']==REAL_STREAM_MODE
    dataset_modes = ('synthetic-shards-v2','pilot-blocks-v1',STREAM_MODE,REAL_STREAM_MODE)
    if t['data']=='synthetic-v1' and (a.dataset_root is not None or a.manifest_sha256 is not None
                                    or a.source_snapshot_sha256 is not None
                                    or a.tokenizer_artifact is not None
                                    or a.provenance is not None):
        p.error('dataset options are only valid for shard/pilot/stream modes')
    if t['data'] in dataset_modes and (a.dataset_root is None or a.manifest_sha256 is None):
        p.error(f"{t['data']} requires --dataset-root and --manifest-sha256")
    if t['data']=='synthetic-shards-v2' and (a.source_snapshot_sha256 is not None
                                            or a.tokenizer_artifact is not None
                                            or a.provenance is not None):
        p.error('--source-snapshot-sha256/--tokenizer-artifact/--provenance are not valid for synthetic-shards-v2')
    if t['data']=='pilot-blocks-v1' and (a.tokenizer_artifact is not None
                                         or a.provenance is not None):
        p.error('--tokenizer-artifact/--provenance are only valid for stream modes')
    if stream_mode or real_mode:
        if a.tokenizer_artifact is None:
            p.error(f"{t['data']} requires --tokenizer-artifact")
        if a.source_snapshot_sha256 is not None:
            p.error('--source-snapshot-sha256 is not valid for stream modes')
    if stream_mode:
        if t.get('synthetic_stream_fixture') is not True:
            p.error('synthetic-stream-v1 requires training.synthetic_stream_fixture=true')
        if a.provenance is not None or a.provenance_sha256 is not None:
            p.error('--provenance is only valid for real-stream-v1')
    elif real_mode:
        if t.get('synthetic_stream_fixture') is not None:
            p.error('real-stream-v1 must not set synthetic_stream_fixture')
        if a.provenance is None or a.provenance_sha256 is None:
            p.error('real-stream-v1 requires --provenance and --provenance-sha256')
    else:
        if a.provenance is not None or a.provenance_sha256 is not None:
            p.error('--provenance is only valid for real-stream-v1')
        if t.get('synthetic_stream_fixture') is not None:
            p.error('synthetic_stream_fixture is only valid for synthetic-stream-v1')
    reuse = t.get('fp8_weight_reuse', False)
    if not isinstance(reuse, bool):
        p.error('fp8_weight_reuse must be boolean')
    if qat_policy is not None and reuse:
        p.error('qat cannot be combined with fp8_weight_reuse')
    interval = a.checkpoint_interval if a.checkpoint_interval is not None else t.get('checkpoint_interval', 1)
    if type(interval) is not int or interval < 1:
        p.error('checkpoint interval must be a positive integer')
    if t['precision'] not in ('fp32', 'bf16', 'fp8'): p.error('precision must be fp32, bf16 or fp8')
    if family=='splot' and rc.gdn_algorithm == 'chunk64' and t['precision'] != 'fp32':
        p.error('gdn_algorithm chunk64 requires precision fp32; BF16 and FP8 chunk64 are not qualified')
    if a.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    if a.device=='mps' and not (torch.backends.mps.is_built()
                                and torch.backends.mps.is_available()):
        p.error('MPS backend is unavailable; silent CPU fallback is disabled')
    mps_available = bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        p.error('PYTORCH_ENABLE_MPS_FALLBACK=0 is required for MPS runs')
    if t['mode'] not in ('A0','A1','A2') or t['batch_size']<1: p.error('invalid training settings')
    if family=='splot' and not 1<=t['loops']<=rc.max_loops: p.error('invalid training settings')
    torch.set_num_threads(1)
    if a.device=='mps':
        torch.use_deterministic_algorithms(False)
    else:
        torch.use_deterministic_algorithms(True)
    if a.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    try:
        policy=resolve_precision(a.device,t['precision'])
    except (ValueError,RuntimeError) as exc:
        p.error(str(exc))
    if family=='splot' and rc.gdn_algorithm == 'chunk64' and policy['autocast_dtype'] is not None:
        p.error('gdn_algorithm chunk64 requires autocast disabled')
    seed_all(t['seed'])
    dataset_manifest_sha256 = None
    dataset_source_snapshot_sha256 = None
    dataset_tokenizer_sha256 = None
    dataset_tokenizer_artifact_sha256 = None
    stream_adapter = None
    stream_identity = None
    real_provenance = None
    stream_before = None
    stream_loader = None
    stream_test_audit = None
    stream_memory = None
    if t['data']=='synthetic-v1':
        splits=split_documents(synthetic_documents()); packed={k:pack(v,t['sequence_length']) for k,v in splits.items() if k!='test'}
        data=manifest()
    elif t['data']=='synthetic-shards-v2':
        try:
            packed, data = load_shard_dataset(
                a.dataset_root, a.manifest_sha256,
                expected_vocab=d.vocab_size, expected_length=t['sequence_length'])
        except (OSError, ValueError, TypeError, KeyError) as exc:
            p.error(f'dataset ingestion failed: {exc}')
        dataset_manifest_sha256 = a.manifest_sha256
        packed = {'train': packed['train'], 'validation': packed['validation']}
        if not packed['train'] or not packed['validation']:
            p.error('dataset must contain train and validation blocks')
    elif stream_mode or real_mode:
        from synthetic_stream_cli import (StreamBatchLoader, identity_dict,
                                           open_adapter, stream_integrity)
        from pilot_stream_real import (RealBatchLoader, RealStreamError,
                                       verify_fixture, verify_provenance)
        try:
            stream_adapter = open_adapter(
                a.dataset_root, a.manifest_sha256, a.tokenizer_artifact,
                d.vocab_size)
            stream_identity = identity_dict(stream_adapter)
            binding = stream_identity['tokenizer_binding']
            if binding is None or not binding['matches_dataset']:
                raise ValueError('stream tokenizer artifact was not bound')
            if stream_identity['sequence_length'] != t['sequence_length']:
                raise ValueError('stream sequence length does not match training config')
            if stream_identity['vocab_size'] != d.vocab_size or binding['vocab_size'] != d.vocab_size:
                raise ValueError('stream vocabulary does not match model vocabulary')
            stream_before = stream_integrity(stream_adapter, a.tokenizer_artifact)
            artifact_sha = stream_before['files']['tokenizer-artifact.json']['sha256']
            if artifact_sha != binding['artifact_sha256']:
                raise ValueError('stream tokenizer artifact SHA mismatch')
            stream_test_audit = stream_adapter.test_audit()
            if stream_test_audit['test_blocks_exposed'] or stream_test_audit['test_targets_exposed']:
                raise ValueError('stream test split was exposed')
            stream_memory = stream_adapter.memory_accounting(t['batch_size'])
            stream_identity['integrity_before'] = stream_before
            stream_identity['test_audit'] = stream_test_audit
            stream_identity['memory'] = stream_memory
            source_marker = REAL_STREAM_MODE if real_mode else STREAM_MODE
            if real_mode:
                real_provenance = verify_provenance(
                    a.provenance, a.provenance_sha256, stream_adapter.loaded,
                    binding)
                stream_identity['provenance'] = real_provenance
                stream_identity['fixture'] = False
            else:
                stream_identity['fixture_identity'] = verify_fixture(
                    stream_adapter.loaded)
                stream_identity['fixture'] = True
            data = stream_identity
            packed = {'format': source_marker,
                      'manifest_sha256': stream_identity['dataset_manifest_sha256'],
                      'sequence_length': stream_identity['sequence_length'],
                      'vocab_size': stream_identity['vocab_size'],
                      'train_blocks': stream_identity['train_blocks'],
                      'validation_blocks': stream_identity['validation_blocks']}
            dataset_manifest_sha256 = a.manifest_sha256
            dataset_tokenizer_sha256 = stream_identity['tokenizer_sha256']
            dataset_tokenizer_artifact_sha256 = binding['artifact_sha256']
            loader_class = RealBatchLoader if real_mode else StreamBatchLoader
            stream_loader = loader_class(
                stream_adapter, 'train', t['batch_size'], t['seed'])
        except (OSError, ValueError, TypeError, KeyError, RealStreamError) as exc:
            p.error(f'stream ingestion failed: {exc}')
        if stream_adapter is None:
            p.error('stream adapter was not opened')
    else:
        from pilot_ingestion import load_pilot_dataset
        try:
            loaded = load_pilot_dataset(
                a.dataset_root, a.manifest_sha256,
                expected_source_snapshot_sha256=a.source_snapshot_sha256,
                expected_model_vocab=d.vocab_size)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            p.error(f'pilot ingestion failed: {exc}')
        packed = {'train': loaded['blocks']['train'],
                  'validation': loaded['blocks']['validation']}
        data = loaded['manifest']
        dataset_manifest_sha256 = a.manifest_sha256
        dataset_source_snapshot_sha256 = data['source_snapshot_sha256']
        dataset_tokenizer_sha256 = data.get('tokenizer_sha256')
        if not packed['train'] or not packed['validation']:
            p.error('pilot dataset must contain train and validation blocks')
    if family=='dense-ntp':
        model=DenseLM(d).to(a.device)
        expected=d.parameter_count()
    else:
        model=SPLOTLM(rc,expert_intermediate=c['expert_intermediate']).to(a.device)
        expected=model.parameter_count()
    actual=sum(v.numel() for v in model.parameters())
    if actual!=expected: raise RuntimeError('parameter count mismatch')
    if stream_mode or real_mode:
        stream_identity['model_initial_sha256']=parameter_digest(model)
        stream_identity['training_binding']={
            'train_split':'train','validation_split':'validation',
            'seed':t['seed'],'batch_size':t['batch_size'],
            'source_mode':REAL_STREAM_MODE if real_mode else STREAM_MODE,
            'fixture':not real_mode,
            'provenance_sha256':(real_provenance['sha256'] if real_mode else None),
        }
    qat_controller=None
    if qat_policy is not None:
        try:
            qat_controller=QATController(model,qat_policy)
        except (ValueError,TypeError,RuntimeError) as exc:
            p.error(str(exc))
        if sum(v.numel() for v in model.parameters()) != actual:
            raise RuntimeError('QAT changed parameter inventory')
    fp8_policy=None
    if t['precision']=='fp8':
        try:
            fp8_policy=convert_selected_linears(model, weight_reuse=reuse)
        except (ValueError,TypeError,RuntimeError) as exc:
            p.error(str(exc))
        if fp8_policy['selected_count'] < 1:
            p.error('no selected FP8 projections')
        if sum(v.numel() for v in model.parameters()) != actual:
            raise RuntimeError('FP8 conversion changed parameter inventory')
    try:
        opt, optimizer_policy = build_optimizer(model,t)
    except (ValueError,TypeError,RuntimeError) as exc:
        p.error(str(exc))
    annotate_fp8_policy(fp8_policy, optimizer_policy)
    if stream_mode or real_mode:
        stream_identity['optimizer_plan_sha256']=(
            optimizer_policy.get('partition',{}).get('plan_sha256'))
        stream_identity['optimizer_name']=optimizer_policy['name']
    env={'python':platform.python_version(),'torch':str(torch.__version__),'device':a.device,
        'cpu':platform.processor() or platform.machine(),'platform':platform.platform(),'threads':1,
        'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if a.device=='cuda' else None,
        'requested_precision':policy['requested'],'precision_policy':policy['policy'],
        'autocast_dtype':policy['autocast_dtype_name'],'autocast_probe_dtype':policy['probe_dtype'],
        'bf16_supported':policy['bf16_supported'],'master_dtype':'float32',
        'optimizer':optimizer_policy['name'],'optimizer_implementation':optimizer_policy['implementation'],
        'fp8':fp8_policy,'fp8_probe':policy.get('fp8_probe'),
        'data_selector':t['data'],'dataset_manifest_sha256':dataset_manifest_sha256,
        'dataset_source_snapshot_sha256':dataset_source_snapshot_sha256,
        'dataset_tokenizer_sha256':dataset_tokenizer_sha256,
        'tokenizer_actual_vocab_size':(d.vocab_size if t['data'] in ('synthetic-shards-v2',STREAM_MODE,REAL_STREAM_MODE)
                                        else data.get('vocab_size') if t['data']=='pilot-blocks-v1' else None),
        'fp8_weight_reuse':reuse,
        'checkpoint_interval':interval,
        'tf32_enabled':bool(torch.backends.cuda.matmul.allow_tf32) if a.device=='cuda' else False,
        'deterministic_algorithms':(a.device!='mps'),
        'moe_dense_dispatch':os.environ.get('SPLOT_MOE_DENSE_DISPATCH','0')=='1',
        'mps_available':mps_available,
        'mps_fallback':os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}
    if stream_mode or real_mode:
        env.update({'stream_fixture':bool(stream_mode),
                    'stream_source_mode':REAL_STREAM_MODE if real_mode else STREAM_MODE,
                    'stream_sequence_length':stream_identity['sequence_length'],
                    'stream_vocab_size':stream_identity['vocab_size'],
                    'stream_tokenizer_artifact_sha256':dataset_tokenizer_artifact_sha256,
                    'stream_tokenizer_table_sha256':stream_identity['tokenizer_binding']['table_sha256'],
                    'stream_dataset_table_sha256':stream_identity['tokenizer_binding']['dataset_table_sha256'],
                    'stream_source_registry_sha256':stream_identity['source_registry_sha256'],
                    'stream_document_metadata_sha256':stream_identity['document_metadata_sha256'],
                    'stream_logical_sha256':stream_identity['logical_sha256'],
                    'stream_test_blocks_audited':stream_test_audit['test_blocks_audited'],
                    'stream_test_exposed':False})
        if real_mode:
            env['provenance_sha256']=real_provenance['sha256']
            env['corpus_id']=real_provenance['corpus_id']
    if family=='dense-ntp': env['model_family']='dense-ntp'
    explicit_gdn = family=='splot' and 'gdn_algorithm' in c.get('recurrence', {})
    if explicit_gdn: env['gdn_algorithm']=rc.gdn_algorithm
    if qat_policy is not None: env['qat']=qat_policy
    identity={'schema':1,'commit':commit,'config_sha256':digest(c),'data_sha256':digest(data),
              'packed_sha256':digest(packed),'environment':env,'settings':t,
              'checkpoint_interval':interval,'fp8_weight_reuse':reuse,
              'dataset_source_snapshot_sha256':dataset_source_snapshot_sha256}
    if family=='dense-ntp':
        identity['model_family']='dense-ntp'
        identity['dense_parameter_count']=actual
    if explicit_gdn:
        identity['gdn_algorithm']=rc.gdn_algorithm
    if qat_policy is not None:
        identity['qat']=qat_policy
    if stream_mode or real_mode:
        identity['stream']=stream_identity
    if family=='dense-ntp':
        objective=dense_ntp_objective
    else:
        objective=lambda m,x,y:training_objective(m,x,y,mode=t['mode'],loops=t['loops'],depth_weight=t['depth_weight'],offset_weight=t['offset_weight'],balance_weight=t['balance_weight'])
    post_update_check = t['precision']=='fp8' or optimizer_policy['name']=='muon'
    checkpoint_stats={}
    try:
        history=train(model,opt,(None if (stream_mode or real_mode) else packed['train']),objective,identity,a.out,steps=a.steps,batch_size=t['batch_size'],seed=t['seed'],device=a.device,resume=a.resume,autocast_dtype=policy['autocast_dtype'],post_update_check=post_update_check,checkpoint_interval=interval,checkpoint_stats=checkpoint_stats,qat_controller=qat_controller,batch_loader=stream_loader)
    finally:
        if qat_controller is not None:
            qat_controller.finish()
    optimizer_state_before_deploy=optimizer_state_inventory(opt)
    stream_master_before=(parameter_digest(model) if (stream_mode or real_mode) else None)
    validation_started=time.perf_counter()
    if family=='dense-ntp':
        predict=lambda m,x:m(*x)[0]
    else:
        predict=lambda m,x:m(*x,loops=t['loops']).logits[t['loops']]
    master_evaluation = None
    deployed_evaluation = None
    stream_after = None
    bounded_evaluation = None
    if stream_mode or real_mode:
        if real_mode:
            from pilot_stream_real import evaluate_bounded, summary_from_bounded
            bounded_evaluation=evaluate_bounded(
                model,stream_adapter,'validation',predict,batch_size=t['batch_size'],
                seed=t['seed'],device=a.device,autocast_dtype=policy['autocast_dtype'])
            if not bounded_evaluation['oracle']['passed']:
                p.error('independent validation oracle failed')
            val=summary_from_bounded(bounded_evaluation)
        else:
            from synthetic_stream_cli import (evaluate_stream_targets,
                                               summary_from_evaluation)
            master_evaluation=evaluate_stream_targets(
                model,stream_adapter,'validation',predict,batch_size=t['batch_size'],
                seed=t['seed'],device=a.device,autocast_dtype=policy['autocast_dtype'])
            val=summary_from_evaluation(master_evaluation)
    else:
        val=evaluate(model,packed['validation'],predict,batch_size=t['batch_size'],device=a.device,autocast_dtype=policy['autocast_dtype'])
    qat_complete = (qat_controller is not None
                    and len(history) == qat_schedule.total_updates)
    qat_packed = qat_controller.pack() if qat_complete else None
    deployed_val = None
    if qat_packed is not None:
        with deployed_state(model, qat_controller.state, qat_packed[0]):
            if stream_mode or real_mode:
                if real_mode:
                    deployed_evaluation=evaluate_bounded(
                        model,stream_adapter,'validation',predict,
                        batch_size=t['batch_size'],seed=t['seed'],device=a.device,
                        autocast_dtype=policy['autocast_dtype'])
                    deployed_val=summary_from_bounded(deployed_evaluation)
                else:
                    deployed_evaluation=evaluate_stream_targets(
                        model,stream_adapter,'validation',predict,
                        batch_size=t['batch_size'],seed=t['seed'],device=a.device,
                        autocast_dtype=policy['autocast_dtype'])
                    deployed_val=summary_from_evaluation(deployed_evaluation)
            else:
                deployed_val=evaluate(model,packed['validation'],predict,batch_size=t['batch_size'],device=a.device,autocast_dtype=policy['autocast_dtype'])
    validation_seconds=time.perf_counter()-validation_started
    evaluation_fp8_audit=val.pop('fp8_audit',None)
    if stream_mode or real_mode:
        from synthetic_stream_cli import stream_integrity
        stream_after=stream_integrity(stream_adapter,a.tokenizer_artifact)
        if stream_after['aggregate_sha256'] != stream_before['aggregate_sha256']:
            p.error('stream source bytes changed during training')
        stream_master_after=parameter_digest(model)
        if stream_master_after != stream_master_before:
            p.error('stream master parameters changed during deployed evaluation')
    if family=='dense-ntp':
        dense_shape=DenseShape(vocab=d.vocab_size,width=d.width,layers=d.layers,
                               q_heads=d.q_heads,kv_heads=d.kv_heads,head=d.head_dim,
                               dense=d.intermediate)
        count_document=lambda n:dense_account(dense_shape,context=n)['prefill_all_logits_macs']
    else:
        shape=Shape(d=d.width,vocab=d.vocab_size,q_heads=d.q_heads,kv_heads=d.kv_heads,head=d.head_dim,
                    gdn_heads=d.q_heads,dense=d.intermediate,expert=c['expert_intermediate'])
        readouts=1 if t['mode']=='A0' else t['loops']
        offsets=min(2,t['loops']) if t['mode']=='A2' else 0
        count_document=lambda n:account(shape,loops=t['loops'],context=n,readouts=readouts,offsets=offsets)['prefill_all_logits_macs']
    macs=(None if (stream_mode or real_mode) else
          sum(logical_macs(packed['train'],r['batch_indices'],count_document) for r in history))
    precision_policy={'requested':policy['requested'],'policy':policy['policy'],
                      'autocast_dtype':policy['autocast_dtype_name'],'probe_dtype':policy['probe_dtype'],
                      'bf16_supported':policy['bf16_supported'],'fp8_probe':policy.get('fp8_probe')}
    optimizer_state=optimizer_state_inventory(opt)
    fp8_diag=aggregate_fp8_diagnostics([row.get('audit') for row in history]) if fp8_policy else None
    if t['data']=='synthetic-shards-v2':
        tokenizer_vocab = data.get('tokenizer', {}).get('actual_vocab_size')
    elif t['data']=='pilot-blocks-v1':
        tokenizer_vocab = data.get('vocab_size')
    elif stream_mode or real_mode:
        tokenizer_vocab = stream_identity['vocab_size']
    else:
        tokenizer_vocab = None
    data_policy = {
        'mode': t['data'],
        'manifest_sha256': dataset_manifest_sha256,
        'source_snapshot_sha256': dataset_source_snapshot_sha256,
        'tokenizer_sha256': (stream_identity['tokenizer_sha256'] if (stream_mode or real_mode) else
                             data.get('tokenizer_sha256',
                                      data.get('tokenizer', {}).get('artifact_sha256'))),
        'tokenizer_actual_vocab_size': tokenizer_vocab,
        'model_vocab_size': d.vocab_size,
        'unused_token_id_count': (d.vocab_size - tokenizer_vocab
                                  if tokenizer_vocab is not None else None),
        'unused_token_id_ranges': data.get('unused_token_id_ranges'),
        'logical_digest': (stream_identity['logical_sha256'] if (stream_mode or real_mode) else
                           data.get('logical_sha256', data.get('logical_digest'))),
        'packed_logical_digest': data.get('packed_logical_digest'),
        'test_used_for_training': False,
        'test_validated_only': (stream_mode or real_mode or data.get('test_validated_only', False)),
    }
    if stream_mode or real_mode:
        data_policy.update({
            'fixture_marker':bool(stream_mode),
            'source_mode':REAL_STREAM_MODE if real_mode else STREAM_MODE,
            'sequence_length':stream_identity['sequence_length'],
            'vocab_size':stream_identity['vocab_size'],
            'tokenizer_artifact_sha256':dataset_tokenizer_artifact_sha256,
            'tokenizer_artifact_bytes':stream_identity['tokenizer_binding']['artifact_bytes'],
            'tokenizer_table_sha256':stream_identity['tokenizer_binding']['table_sha256'],
            'dataset_tokenizer_table_sha256':stream_identity['tokenizer_binding']['dataset_table_sha256'],
            'source_registry_sha256':stream_identity['source_registry_sha256'],
            'document_metadata_sha256':stream_identity['document_metadata_sha256'],
            'counts':stream_identity['counts'],
            'test_blocks_audited':stream_test_audit['test_blocks_audited'],
            'test_blocks_exposed':False,
            'train_split':'train','validation_split':'validation',
            'seed':t['seed'],'batch_size':t['batch_size'],
            'integrity_before_sha256':stream_before['aggregate_sha256'],
            'integrity_after_sha256':stream_after['aggregate_sha256'],
            'source_bytes_unchanged':(stream_before['aggregate_sha256']==
                                      stream_after['aggregate_sha256']),
            'full_split_materialization':False,
            'batch_access':'one bounded batch per step; canonical validation order',
            'per_target_nll_retained':False,
        })
        if real_mode:
            data_policy.update({
                'provenance_sha256':real_provenance['sha256'],
                'provenance_bytes':real_provenance['bytes'],
                'corpus_id':real_provenance['corpus_id'],
                'provider_url':real_provenance['provider_url'],
                'archive_sha256':real_provenance['archive_sha256'],
                'archive_bytes':real_provenance['archive_bytes'],
                'extraction_version':real_provenance['extraction_version'],
                'rights_text':real_provenance['rights_text'],
                'rights_annotations':real_provenance['rights_annotations'],
                'attribution':real_provenance['attribution'],
                'rights_exclusions':real_provenance['exclusions'],
                'provenance_verified':True,
                'held_test_used':False,
            })
    checkpoint_policy = {
        'interval': interval,
        'default': 1,
        'final_step_always_saved': True,
        'atomic_replace': True,
        'retention_service': False,
    }
    invocation = {
        'mode': 'resume' if a.resume else 'fresh',
        'initial_history_steps': checkpoint_stats.get('initial_history_steps'),
        'final_history_steps': checkpoint_stats.get('final_history_steps'),
        'invocation_history_steps': (checkpoint_stats.get('final_history_steps', 0)
                                     - checkpoint_stats.get('initial_history_steps', 0)),
    }
    limitations=(['Polish parliamentary sample only; no broad language-quality claim',
                  'Bounded real-stream pilot; no quality-cost superiority or device comparison']
                 if real_mode else ['synthetic byte fixture; no production tokenizer',
                                    'template overlap across splits'])
    limitations += [
                 ('BF16 autocast with FP32 master weights/state; not optimized' if t['precision']=='bf16' else
                  ('Native FP8 selected projections with BF16 residual; not optimized' if t['precision']=='fp8' else 'FP32 reference, not optimized')),
                 'step timing excludes checkpoint I/O and validation',
                 'MAC estimate counts ideal unpadded contractions, not backward, padding or actual hardware FLOPs']
    if optimizer_policy['name']=='muon':
        limitations.append('Muon/AdamW hybrid correctness only; no optimizer superiority or convergence claim.')
    if t['precision']=='fp8':
        limitations.append('FP8 first-order projection integration only; no pretraining, throughput, convergence or quality claim.')
    if t['precision']=='fp8' and optimizer_policy['name']=='muon':
        limitations.append('Combined FP8 + Muon correctness only; no interaction, convergence or optimizer-superiority claim.')
    if t['data']=='synthetic-shards-v2':
        limitations.append('Verified synthetic v2 shard ingestion only; no real-source approval, production dataset or test evaluation.')
    if t['data']=='pilot-blocks-v1':
        limitations.append('Bounded pilot-blocks-v1 ingestion only; the source snapshot must be separately verified against reviewed T0016 pins; test data is integrity-checked only.')
    if stream_mode:
        limitations.extend([
            'Synthetic splot-pilot-stream-v1 CLI fixture only; no real corpus, rights approval, transfer, test evaluation or production streaming claim.',
            'Training/validation blocks are read one bounded batch at a time; validation target records are retained only for the bounded synthetic accounting report.',
            'Analytical MAC estimate is not computed in stream mode; no throughput or cost claim.',
        ])
    if real_mode:
        limitations.extend([
            'Real-stream splot-pilot-stream-v1 ingestion from the official PPC sample; public-domain parliamentary text only, no broad-domain or production claim.',
            'Validation accounting is incremental (running sums, no per-target NLL list) with an independent float64 oracle on sampled targets.',
            'Analytical MAC estimate is not computed in real-stream mode; no throughput or cost claim.',
            'Apple MPS FP32 path is a correctness-qualified pilot device; no CUDA equivalence, device ranking or default-adoption claim.',
        ])
    if reuse:
        limitations.append('FP8 weight reuse is per-update only; no persistent cache or second-order claim.')
    if family=='splot' and rc.gdn_algorithm=='chunk64':
        limitations.append('Opt-in FP32 chunk64 experimental reference only; no BF16/FP8, production, speed or equivalence claim.')
    if qat_policy is not None:
        limitations.append('Expert-only W4A32 fake quantization is an experimental correctness path; no native INT4 kernel, deployed memory, throughput or learning claim.')
    if interval > 1:
        limitations.append('Checkpoint interval reduces durable write frequency; interruption can lose up to interval-1 updates since the prior checkpoint under the trusted single-writer assumption.')
    qat_report = None
    if qat_controller is not None:
        qat_report=qat_controller.report(actual,packed=qat_packed,
                                         include_packed=qat_packed is not None)
        qat_report['schedule']['completed_updates']=len(history)
        qat_report['schedule']['complete']=bool(qat_complete)
        qat_report['schedule']['qat_applied_steps']=[row['step'] for row in history
                                                     if row.get('qat_applied')]
        qat_report['schedule']['quantized_update_count']=sum(
            1 for row in history if row.get('qat_applied'))
        if deployed_val is not None:
            qat_report['deployment']={
                'payload_sha256':qat_packed[1]['sha256'],
                'payload_bytes':len(qat_packed[0]),
                'decoder':'strict independent stdlib qat_codec.unpack_packed',
                'validation_master':val,
                'validation_deployed':deployed_val,
                'master_weights_preserved':True,
                'loss_acceptance_gate':None,
                'note':('Master FP32 validation and post-export deployed-representation '
                        'validation are diagnostic; no cross-mode loss acceptance, '
                        'deployed-memory, speed or learning claim.'),
            }
            if stream_mode:
                qat_report['deployment']['evaluation_master']=master_evaluation
                qat_report['deployment']['evaluation_deployed']=deployed_evaluation
                qat_report['deployment']['master_state_unchanged']=(
                    stream_master_after==stream_master_before)
                qat_report['deployment']['optimizer_state_unchanged']=(
                    optimizer_state_inventory(opt)==optimizer_state_before_deploy)
        else:
            qat_report['deployment']=None
    report={'identity':identity,'config':c,'data_manifest':data,'data_policy':data_policy,
            'parameters':actual,'history':history,'validation':val,'validation_seconds':validation_seconds,
            'checkpoint_policy':checkpoint_policy,'checkpoint_stats':checkpoint_stats,'invocation':invocation,
            'precision_policy':precision_policy,'optimizer_policy':optimizer_policy,'optimizer_state':optimizer_state,
            'fp8_policy':fp8_policy,'fp8_diagnostics':fp8_diag,
            'fp8_evaluation_diagnostics':evaluation_fp8_audit,
            'total_valid_tokens':sum(r['valid_tokens'] for r in history),'total_ntp_labels':sum(r['ntp_labels'] for r in history),
            'analytical_forward_macs':macs,'measured_flops':None,'energy_joules':None,'limitations':limitations}
    if qat_report is not None:
        report['qat']=qat_report
    if stream_mode or real_mode:
        report['stream']={
            'identity':stream_identity,
            'integrity_before':stream_before,
            'integrity_after':stream_after,
            'source_bytes_unchanged':(stream_before['aggregate_sha256']==
                                      stream_after['aggregate_sha256']),
            'test_audit':stream_test_audit,
            'memory_accounting':stream_memory,
            'validation_accounting':master_evaluation,
            'model_initial_sha256':stream_identity['model_initial_sha256'],
            'optimizer_plan_sha256':stream_identity['optimizer_plan_sha256'],
            'master_state_unchanged':(stream_master_after==stream_master_before),
            'optimizer_state_preserved':(
                optimizer_state_inventory(opt)==optimizer_state_before_deploy),
            'no_full_split_materialization':True,
            'fixture_marker':bool(stream_mode),
            'per_target_nll_retained':False,
            'bounded_validation':bounded_evaluation,
            'provenance':(real_provenance if real_mode else None),
        }
    if family=='dense-ntp':
        report['model_family']='dense-ntp'
        report['dense_shape']={'vocab_size':d.vocab_size,'width':d.width,'layers':d.layers,
                               'q_heads':d.q_heads,'kv_heads':d.kv_heads,'head_dim':d.head_dim,
                               'intermediate':d.intermediate}
        limitations.append('Dense NTP-only comparator; no recurrence, MTP, auxiliary objective or FP8 path.')
    if 'model_family' in c:
        report['parameter_inventory']=parameter_inventory(model)
    atomic_save(report,a.out/'run.json'); print(json.dumps({k:report[k] for k in ('parameters','total_valid_tokens','total_ntp_labels','validation')},indent=2))


if __name__=='__main__': main()
