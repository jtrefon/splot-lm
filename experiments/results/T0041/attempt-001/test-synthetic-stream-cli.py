"""Synthetic stream-v1 CLI, accounting and matched schedule tests (CPU only)."""
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import pilot_stream_training as adapter_mod
import synthetic_stream_cli as fixture_mod
from experiment import evaluate
from splot import DenseConfig, RecurrentConfig, SPLOTLM

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs/experiments'
PYTHONPATH = os.pathsep.join(str(ROOT / part) for part in ('src', 'tools', 'tools/rep'))
CONFIGS = {
    'ptq': CFG / 'splot-stream-synthetic-qat-ptq.json',
    'from-start': CFG / 'splot-stream-synthetic-qat-from-start.json',
    'late': CFG / 'splot-stream-synthetic-qat-late.json',
}


def load(path):
    return json.loads(Path(path).read_text())


def write(directory, name, value):
    path = Path(directory) / name
    path.write_text(json.dumps(value, indent=2) + '\n')
    return path


def run_cli(config, out, steps, *, dataset, manifest, artifact, resume=False, expect=0):
    env = dict(os.environ, PYTHONPATH=PYTHONPATH, CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUTF8='1')
    command = [sys.executable, str(ROOT / 'tools/experiment.py'),
               '--config', str(config), '--out', str(out), '--steps', str(steps),
               '--device', 'cpu', '--dataset-root', str(dataset),
               '--manifest-sha256', manifest, '--tokenizer-artifact', str(artifact)]
    if resume:
        command.append('--resume')
    proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=180)
    if expect == 0 and proc.returncode != 0:
        raise AssertionError(f'CLI failed: {proc.stdout}\n{proc.stderr}')
    if expect != 0 and proc.returncode == 0:
        raise AssertionError(f'CLI unexpectedly passed: {proc.stdout}\n{proc.stderr}')
    return proc


def checkpoint(path):
    return torch.load(Path(path) / 'checkpoint.pt', map_location='cpu',
                      weights_only=True)


def run_json(path):
    return load(Path(path) / 'run.json')


def equal(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def history_without_timing(rows):
    ignore = {'step_seconds', 'peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes'}
    return [{key: value for key, value in row.items() if key not in ignore}
            for row in rows]


def tiny_model():
    torch.manual_seed(42)
    dense = DenseConfig(vocab_size=264, width=32, layers=8, q_heads=4,
                        kv_heads=2, head_dim=8, intermediate=64)
    return SPLOTLM(RecurrentConfig(dense=dense, gdn_algorithm='chunk64'),
                   expert_intermediate=32)


class StreamCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='splot-t0041-')
        cls.root = Path(cls.tmp.name)
        cls.fixture = fixture_mod.build_fixture(cls.root)
        cls.dataset = Path(cls.fixture['dataset'])
        cls.manifest = cls.fixture['manifest_sha256']
        cls.artifact = Path(cls.fixture['artifact']['path'])
        cls.adapter = fixture_mod.open_adapter(
            cls.dataset, cls.manifest, cls.artifact, 264)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_identity_bounds_and_integrity(self):
        identity = fixture_mod.identity_dict(self.adapter)
        self.assertEqual(identity['sequence_length'], 12)
        self.assertEqual(identity['vocab_size'], 264)
        self.assertEqual(identity['train_blocks'], 4)
        self.assertEqual(identity['validation_blocks'], 2)
        self.assertEqual(identity['test_blocks'], 1)
        self.assertEqual(identity['counts']['blocks'], 7)
        binding = identity['tokenizer_binding']
        self.assertTrue(binding['matches_dataset'])
        self.assertEqual(binding['artifact_sha256'], self.fixture['artifact']['sha256'])
        self.assertEqual(binding['vocab_size'], 264)
        self.assertEqual(binding['table_sha256'], binding['dataset_table_sha256'])
        before = fixture_mod.stream_integrity(self.adapter, self.artifact)
        after = fixture_mod.stream_integrity(self.adapter, self.artifact)
        self.assertEqual(before, after)
        self.assertEqual(before['files']['tokenizer-artifact.json']['sha256'],
                         binding['artifact_sha256'])
        audit = self.adapter.test_audit()
        self.assertEqual(audit['test_blocks_audited'], 1)
        self.assertFalse(audit['test_blocks_exposed'])
        self.assertFalse(self.adapter.memory_accounting(3)['full_block_materialization'])

    def test_bounded_batches_final_partial_and_resume_identity(self):
        loader = fixture_mod.StreamBatchLoader(self.adapter, 'train', 3, 42)
        indices0, blocks0 = loader(0)
        indices1, blocks1 = loader(1)
        self.assertEqual(indices0, self.adapter.batch_indices('train', 3, 0, 42))
        self.assertEqual(indices1, self.adapter.batch_indices('train', 3, 1, 42))
        self.assertEqual(len(blocks0), 3)
        self.assertEqual(len(blocks1), 1)  # final partial batch
        indices2, blocks2 = loader(2)  # next epoch
        self.assertEqual(indices2, self.adapter.batch_indices('train', 3, 2, 42))
        self.assertEqual(len(blocks2), 3)
        self.assertEqual([index for index, _ in self.adapter.iter_blocks(
            'train', shuffle=False)], [0, 1, 2, 3])
        state = self.adapter.resume_state('train', 3, 2, 42)
        self.adapter.validate_resume(state, 'train', 3, 42)
        for split, batch, seed in (('train', 2, 42), ('train', 3, 43),
                                   ('validation', 3, 42)):
            with self.assertRaises(adapter_mod.AdapterError):
                self.adapter.validate_resume(state, split, batch, seed)
        with self.assertRaises(adapter_mod.AdapterError):
            list(self.adapter.iter_blocks('test'))
        with self.assertRaises(adapter_mod.AdapterError):
            list(self.adapter.iter_targets('test'))

    def test_target_order_accounting_and_existing_evaluator(self):
        targets = list(self.adapter.iter_targets('validation'))
        self.assertEqual(len(targets), 12)
        self.assertEqual([target['kind'] for target in targets],
                         ['content'] * 5 + ['eos'] + ['content'] * 5 + ['eos'])
        self.assertEqual({target['language'] for target in targets}, {'en', 'pl'})
        self.assertEqual(len({target['family_id'] for target in targets}), 2)
        recorded = [dict(target, nll=0.1 * (index + 1)) for index, target in enumerate(targets)]
        aggregate = self.adapter.aggregate_bpb('validation', iter(recorded))
        self.assertEqual(aggregate['content_labels'], 10)
        self.assertEqual(aggregate['content_bytes'], 10)
        self.assertEqual(aggregate['eos_labels'], 2)
        self.assertAlmostEqual(aggregate['content_nll_sum'], 6.0)
        self.assertAlmostEqual(aggregate['eos_nll_sum'], 1.8)
        self.assertAlmostEqual(aggregate['ordinary_ntp_nll_sum'], 7.8)
        self.assertAlmostEqual(aggregate['content_bpb'], 6.0 / (math.log(2) * 10))
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.aggregate_bpb('validation', iter(list(reversed(recorded))))
        forged = copy.deepcopy(recorded)
        forged[0]['byte_length'] += 1
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.aggregate_bpb('validation', iter(forged))
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.aggregate_bpb('validation', iter(recorded[:-1]))
        with self.assertRaises(adapter_mod.AdapterError):
            self.adapter.aggregate_bpb('validation', iter(recorded + [recorded[-1]]))

        model = tiny_model()
        blocks = [block for _, block in self.adapter.iter_blocks(
            'validation', shuffle=False)]
        predict = lambda m, x: m(*x, loops=2).logits[2]
        legacy = evaluate(model, blocks, predict, batch_size=2, device='cpu')
        stream = fixture_mod.evaluate_stream_targets(
            model, self.adapter, 'validation', predict, batch_size=2, seed=42,
            device='cpu')
        self.assertEqual(legacy['ntp_labels'],
                         stream['aggregate']['ordinary_ntp_labels'])
        self.assertAlmostEqual(legacy['nll_sum'],
                               stream['aggregate']['ordinary_ntp_nll_sum'],
                               places=5)
        self.assertAlmostEqual(
            fixture_mod.summary_from_evaluation(stream)['mean_nll'],
            legacy['mean_nll'], places=6)
        self.assertEqual(len(stream['targets']), 12)
        identities = [{key: value for key, value in target.items() if key != 'nll'}
                      for target in stream['targets']]
        self.assertEqual(stream['target_order_sha256'],
                         hashlib.sha256(json.dumps(
                             identities, sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest())
        self.assertEqual(stream['target_nll_sha256'],
                         hashlib.sha256(json.dumps(
                             stream['targets'], sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest())
        self.assertEqual(set(stream['by_language']), {'en', 'pl'})
        self.assertEqual(len(stream['by_family']), 2)
        for group in list(stream['by_language'].values()) + list(stream['by_family'].values()):
            self.assertGreater(group['content_labels'], 0)
            self.assertGreater(group['content_bytes'], 0)
            self.assertGreaterEqual(group['content_bpb'], 0)
            self.assertGreater(group['ordinary_ntp_mean_nll'], 0)

    def test_three_matched_cli_arms_and_exact_resume(self):
        runs = {}
        with tempfile.TemporaryDirectory(prefix='splot-t0041-runs-') as tmp:
            for label, config in CONFIGS.items():
                out = Path(tmp) / label
                run_cli(config, out, 10, dataset=self.dataset,
                        manifest=self.manifest, artifact=self.artifact)
                runs[label] = run_json(out)

            for label, run in runs.items():
                stream = run['stream']
                identity = stream['identity']
                self.assertEqual(identity['dataset_manifest_sha256'], self.manifest)
                self.assertEqual(identity['tokenizer_binding']['artifact_sha256'],
                                 self.fixture['artifact']['sha256'])
                self.assertEqual(identity['sequence_length'], 12)
                self.assertEqual(identity['vocab_size'], 264)
                self.assertTrue(stream['source_bytes_unchanged'])
                self.assertTrue(stream['no_full_split_materialization'])
                self.assertFalse(stream['test_audit']['test_blocks_exposed'])
                self.assertEqual(stream['validation_accounting']['target_count'], 12)
                self.assertEqual(len(stream['validation_accounting']['targets']), 12)
                self.assertEqual(
                    stream['validation_accounting']['target_order_sha256'],
                    run['qat']['deployment']['evaluation_deployed']['target_order_sha256'])
                self.assertIn('en', stream['validation_accounting']['by_language'])
                self.assertIn('pl', stream['validation_accounting']['by_language'])
                self.assertEqual(run['data_policy']['fixture_marker'], True)
                self.assertFalse(run['data_policy']['test_blocks_exposed'])
                self.assertEqual(run['qat']['schedule']['total_updates'], 10)
                self.assertEqual(run['qat']['packed']['total_bytes'],
                                 run['qat']['deployment']['payload_bytes'])
                self.assertTrue(run['qat']['deployment']['master_state_unchanged'])
                self.assertTrue(run['qat']['deployment']['optimizer_state_unchanged'])
                self.assertEqual(
                    run['qat']['deployment']['evaluation_deployed']['target_count'], 12)

            expected = {
                'ptq': ('ptq', 10, 0),
                'from-start': ('from_start', 0, 10),
                'late': ('late', 9, 1),
            }
            for label, (mode, switch, quantized) in expected.items():
                schedule = runs[label]['qat']['schedule']
                self.assertEqual(schedule['mode'], mode)
                self.assertEqual(schedule['switch_update'], switch)
                self.assertEqual(schedule['quantized_update_count'], quantized)
                applied = [row['qat_applied'] for row in runs[label]['history']]
                self.assertEqual(sum(applied), quantized)

            init = {run['stream']['model_initial_sha256'] for run in runs.values()}
            plan = {run['stream']['optimizer_plan_sha256'] for run in runs.values()}
            labels = {run['total_ntp_labels'] for run in runs.values()}
            order = {json.dumps([row['batch_indices'] for row in run['history']])
                     for run in runs.values()}
            target_order = {run['stream']['validation_accounting']['target_order_sha256']
                            for run in runs.values()}
            deployed_order = {
                run['qat']['deployment']['evaluation_deployed']['target_order_sha256']
                for run in runs.values()}
            self.assertEqual(len(init), 1)
            self.assertEqual(len(plan), 1)
            self.assertEqual(len(labels), 1)
            self.assertEqual(len(order), 1)
            self.assertEqual(len(target_order), 1)
            self.assertEqual(len(deployed_order), 1)

            continuous = Path(tmp) / 'continuous'
            split = Path(tmp) / 'split'
            run_cli(CONFIGS['from-start'], continuous, 10, dataset=self.dataset,
                    manifest=self.manifest, artifact=self.artifact)
            run_cli(CONFIGS['from-start'], split, 5, dataset=self.dataset,
                    manifest=self.manifest, artifact=self.artifact)
            before = hashlib.sha256((split / 'checkpoint.pt').read_bytes()).hexdigest()
            run_cli(CONFIGS['from-start'], split, 10, dataset=self.dataset,
                    manifest=self.manifest, artifact=self.artifact, resume=True)
            after = hashlib.sha256((split / 'checkpoint.pt').read_bytes()).hexdigest()
            self.assertNotEqual(before, after)
            a, b = checkpoint(continuous), checkpoint(split)
            for key in ('model', 'optimizer', 'rng'):
                self.assertTrue(equal(a[key], b[key]), key)
            self.assertEqual(a['identity'], b['identity'])
            ja, jb = run_json(continuous), run_json(split)
            self.assertEqual(history_without_timing(ja['history']),
                             history_without_timing(jb['history']))
            self.assertEqual(ja['validation'], jb['validation'])
            self.assertEqual(ja['qat']['packed']['sha256'],
                             jb['qat']['packed']['sha256'])
            self.assertEqual(
                ja['qat']['deployment']['evaluation_deployed']['aggregate'],
                jb['qat']['deployment']['evaluation_deployed']['aggregate'])

            # Cross-identity resume is rejected before checkpoint mutation.
            changed = load(CONFIGS['from-start'])
            changed['training']['seed'] = 43
            changed_path = write(tmp, 'changed-seed.json', changed)
            digest = hashlib.sha256((split / 'checkpoint.pt').read_bytes()).hexdigest()
            proc = run_cli(changed_path, split, 10, dataset=self.dataset,
                           manifest=self.manifest, artifact=self.artifact,
                           resume=True, expect=2)
            self.assertIn('identity mismatch', proc.stdout + proc.stderr)
            self.assertEqual(digest, hashlib.sha256(
                (split / 'checkpoint.pt').read_bytes()).hexdigest())

            changed_artifact = Path(tmp) / 'tokenizer-changed.json'
            artifact_value = load(self.artifact)
            artifact_value['note'] = 'different artifact bytes, same table'
            changed_artifact.write_text(json.dumps(artifact_value, sort_keys=True,
                                                   separators=(',', ':')) + '\n')
            proc = run_cli(CONFIGS['from-start'], split, 10, dataset=self.dataset,
                           manifest=self.manifest, artifact=changed_artifact,
                           resume=True, expect=2)
            self.assertIn('identity mismatch', proc.stdout + proc.stderr)
            self.assertEqual(digest, hashlib.sha256(
                (split / 'checkpoint.pt').read_bytes()).hexdigest())

            bad_manifest = run_cli(CONFIGS['from-start'], Path(tmp) / 'bad-manifest',
                                   1, dataset=self.dataset, manifest='0' * 64,
                                   artifact=self.artifact, expect=2)
            self.assertFalse((Path(tmp) / 'bad-manifest' / 'run.json').exists())

            wrong_sequence = load(CONFIGS['from-start'])
            wrong_sequence['training']['sequence_length'] = 16
            wrong_path = write(tmp, 'wrong-sequence.json', wrong_sequence)
            proc = run_cli(wrong_path, Path(tmp) / 'wrong-sequence', 1,
                           dataset=self.dataset, manifest=self.manifest,
                           artifact=self.artifact, expect=2)
            self.assertIn('sequence length', proc.stdout + proc.stderr)
            self.assertFalse((Path(tmp) / 'wrong-sequence' / 'run.json').exists())


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    unittest.main(verbosity=2)
