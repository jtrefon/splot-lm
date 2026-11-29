"""Real-stream provenance, fixture guard and bounded accounting tests (CPU only)."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import torch

import pilot_stream as stream
import pilot_stream_training as adapter_mod
import synthetic_stream_cli as fixture_mod
from pilot_stream_real import (RealStreamError, evaluate_bounded, verify_fixture,
                               verify_provenance)

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs/experiments'


class DummyModel(torch.nn.Module):
    def eval(self):
        return self


def payload(predict):
    class Predict:
        def __call__(self, model, inputs):
            return predict(inputs)
    return Predict()


def provenance_for(loaded, binding):
    return {
        'schema': 'splot-T0044-provenance-v1',
        'corpus_id': 'ppc-test-corpus',
        'manifest_sha256': loaded['manifest_sha256'],
        'corpus': {
            'corpus_id': 'ppc-test-corpus',
            'title': 'PPC test subset',
            'provider_url': 'https://clip.ipipan.waw.pl/PPC',
            'language': 'pl',
            'domain': 'parliamentary',
        },
        'rights': {
            'text': 'public-domain',
            'annotations': 'CC-BY',
            'evidence_url': 'https://clip.ipipan.waw.pl/PPC',
            'attribution': 'Polish Parliamentary Corpus, IPI PAN',
            'basis': 'provider licence statement',
            'exclusions': ['raw text excluded'],
        },
        'archive': {
            'url': 'https://clip.ipipan.waw.pl/PPC?action=AttachFile&do=get&target=ppc-sample.zip',
            'sha256': 'a' * 64,
            'bytes': 1234,
        },
        'extraction': {
            'version': 'ppc-utterance-orth-v1',
            'utterance_only': True,
            'raw_text_included': False,
        },
        'tokenizer': {
            'artifact_sha256': binding['artifact_sha256'],
            'table_sha256': binding['table_sha256'],
            'vocab_size': loaded['vocab_size'],
        },
        'counts': {split: {'blocks': loaded['counts']['by_split'][split]['blocks'],
                           'content_tokens': loaded['counts']['by_split'][split]['content_tokens']}
                   for split in stream.SPLIT_ORDER},
        'splits': {source['family_id']: source['split'] for source in loaded['sources']},
        'test_used_for_training': False,
    }


class RealStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='splot-real-stream-'))
        (cls.tmp / 'fixture').mkdir()
        built = fixture_mod.build_fixture(cls.tmp / 'fixture')
        cls.dataset = Path(built['dataset'])
        cls.manifest = built['manifest_sha256']
        cls.artifact = Path(built['artifact']['path'])
        cls.adapter = adapter_mod.StreamTrainingAdapter.open(
            cls.dataset, cls.manifest, tokenizer_artifact=cls.artifact,
            expected_vocab=264)
        cls.loaded = cls.adapter.loaded
        cls.binding = {
            'artifact_sha256': cls.adapter.identity.tokenizer_binding.artifact_sha256,
            'table_sha256': cls.adapter.identity.tokenizer_binding.table_sha256,
            'matches_dataset': True,
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def write_provenance(self, value, name='provenance.json'):
        path = self.tmp / name
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
        import hashlib
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_fixture_identity_is_exact(self):
        result = verify_fixture(self.loaded)
        self.assertTrue(result['verified'])
        tampered = dict(self.loaded)
        tampered['sources'] = [dict(source) for source in self.loaded['sources']]
        tampered['sources'][0]['content_sha256'] = '0' * 64
        with self.assertRaises(RealStreamError):
            verify_fixture(tampered)
        tampered = dict(self.loaded)
        tampered['sequence_length'] = 256
        with self.assertRaises(RealStreamError):
            verify_fixture(tampered)

    def test_provenance_accepts_exact_record(self):
        path, sha = self.write_provenance(provenance_for(self.loaded, self.binding))
        result = verify_provenance(path, sha, self.loaded, self.binding)
        self.assertTrue(result['verified'])
        self.assertEqual(result['rights_text'], 'public-domain')
        self.assertEqual(result['families'], len(self.loaded['sources']))

    def test_provenance_rejects_each_mismatch(self):
        base = provenance_for(self.loaded, self.binding)
        mutations = {
            'schema': lambda value: value.update(schema='other'),
            'manifest': lambda value: value.update(manifest_sha256='0' * 64),
            'corpus_id': lambda value: value.update(corpus_id='other'),
            'provider': lambda value: value['corpus'].update(
                provider_url='https://example.com/corpus'),
            'language': lambda value: value['corpus'].update(language='en'),
            'rights_text': lambda value: value['rights'].update(text='CC-BY-NC'),
            'annotations': lambda value: value['rights'].update(annotations='CC-BY-ND'),
            'annotations_sa': lambda value: value['rights'].update(annotations='CC-BY-SA'),
            'rights_host': lambda value: value['rights'].update(
                evidence_url='https://example.com/rights'),
            'archive_size': lambda value: value['archive'].update(bytes=999999999),
            'archive_host': lambda value: value['archive'].update(
                url='https://example.com/archive.zip'),
            'extraction': lambda value: value['extraction'].update(
                raw_text_included=True),
            'tokenizer': lambda value: value['tokenizer'].update(
                artifact_sha256='0' * 64),
            'counts': lambda value: value['counts']['train'].update(blocks=1),
            'splits': lambda value: value['splits'].__setitem__(
                next(key for key, split in value['splits'].items()
                     if split == 'train'), 'test'),
            'test_use': lambda value: value.update(test_used_for_training=True),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                value = json.loads(json.dumps(base))
                mutate(value)
                path, sha = self.write_provenance(value, f'{name}.json')
                with self.assertRaises(RealStreamError):
                    verify_provenance(path, sha, self.loaded, self.binding)
        path, sha = self.write_provenance(base, 'stable.json')
        with self.assertRaises(RealStreamError):
            verify_provenance(path, '0' * 64, self.loaded, self.binding)

    def official_loaded(self, archive_sha='a' * 64):
        loaded = {key: self.loaded[key]
                  for key in ('manifest_sha256', 'vocab_size', 'counts')}
        loaded['sources'] = [dict(source) for source in self.loaded['sources']]
        for source in loaded['sources']:
            source['revision'] = f'archive-sha256:{archive_sha}'
            source['source_url'] = 'https://clip.ipipan.waw.pl/PPC'
        return loaded

    def test_v2_provenance_requires_rights_evidence(self):
        value = provenance_for(self.loaded, self.binding)
        value['schema'] = 'splot-T0046-provenance-v1'
        loaded = self.official_loaded()
        path, sha = self.write_provenance(value, 'v2-missing.json')
        with self.assertRaises(RealStreamError):
            verify_provenance(path, sha, loaded, self.binding)
        value['rights']['evidence_sha256'] = 'b' * 64
        value['rights']['evidence_bytes'] = 4096
        path, sha = self.write_provenance(value, 'v2-ok.json')
        result = verify_provenance(path, sha, loaded, self.binding)
        self.assertEqual(result['schema'], 'splot-T0046-provenance-v1')

    def test_archive_pin_must_match_source_revision(self):
        value = provenance_for(self.loaded, self.binding)
        value['rights']['evidence_sha256'] = 'b' * 64
        value['rights']['evidence_bytes'] = 4096
        value['schema'] = 'splot-T0046-provenance-v1'
        path, sha = self.write_provenance(value, 'pin.json')
        loaded = self.official_loaded()
        loaded['sources'][0]['revision'] = 'archive-sha256:' + '0' * 64
        with self.assertRaises(RealStreamError):
            verify_provenance(path, sha, loaded, self.binding)

    def test_tampered_shard_is_rejected(self):
        tampered = self.tmp / 'tampered'
        shutil.copytree(self.dataset, tampered)
        shard = sorted(tampered.glob('train-*.jsonl'))[0]
        data = bytearray(shard.read_bytes())
        data[0] ^= 0x20
        shard.write_bytes(data)
        with self.assertRaises((ValueError, adapter_mod.AdapterError)):
            adapter_mod.StreamTrainingAdapter.open(tampered, self.manifest,
                                                   tokenizer_artifact=self.artifact,
                                                   expected_vocab=264)

    def test_bounded_accounting_matches_independent_oracle(self):
        def predict(inputs):
            ids = inputs[0]
            base = torch.arange(264, dtype=torch.float32) * 0.001
            return ids.unsqueeze(-1).float() * 0.01 + base

        result = evaluate_bounded(DummyModel(), self.adapter, 'validation',
                                  payload(predict), batch_size=2, seed=0,
                                  device='cpu')
        self.assertFalse(result['per_target_nll_retained'])
        self.assertNotIn('targets', result)
        self.assertTrue(result['oracle']['passed'])
        self.assertGreater(result['oracle']['checked'], 0)

        expected = {'content': 0.0, 'eos': 0.0, 'control': 0.0}
        labels_seen = 0
        for _, block in self.adapter.iter_blocks('validation', shuffle=False):
            ids = torch.tensor(block['input_ids'])
            logits = (ids.unsqueeze(-1).float() * 0.01
                      + torch.arange(264, dtype=torch.float32) * 0.001).unsqueeze(0)
            labels = torch.tensor(block['labels'][1])
            losses = torch.nn.functional.cross_entropy(
                logits[0], labels, ignore_index=-100, reduction='none')
            control = block['control_mask']
            for position, label in enumerate(block['labels'][1]):
                if label == -100:
                    continue
                kind = 'content' if not control[position + 1] else (
                    'eos' if block['input_ids'][position + 1] == 2 else 'control')
                expected[kind] += float(losses[position])
                labels_seen += 1
        aggregate = result['aggregate']
        self.assertEqual(aggregate['content_labels'] + aggregate['eos_labels']
                         + aggregate['control_labels'], labels_seen)
        self.assertAlmostEqual(aggregate['content_nll_sum'], expected['content'], places=5)
        self.assertAlmostEqual(aggregate['eos_nll_sum'], expected['eos'], places=5)
        self.assertAlmostEqual(aggregate['control_nll_sum'], expected['control'], places=5)
        bpb = expected['content'] / (
            __import__('math').log(2) * aggregate['content_bytes'])
        self.assertAlmostEqual(aggregate['content_bpb'], bpb, places=6)

    def test_held_test_split_is_refused(self):
        with self.assertRaises(adapter_mod.AdapterError):
            next(self.adapter.iter_steps('test', 1))
        with self.assertRaises(adapter_mod.AdapterError):
            evaluate_bounded(DummyModel(), self.adapter, 'test',
                             payload(lambda inputs: inputs[0]), batch_size=1,
                             seed=0, device='cpu')


class CliModeGatingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='splot-real-cli-'))
        config = json.loads((CFG / 'splot-stream-synthetic-qat-ptq.json').read_text())
        config['training']['data'] = 'real-stream-v1'
        config['training'].pop('synthetic_stream_fixture', None)
        self.config = self.tmp / 'real.json'
        self.config.write_text(json.dumps(config))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_main(self, argv):
        import experiment
        original = experiment.git_identity
        experiment.git_identity = lambda root: '0' * 40
        stderr = io.StringIO()
        code = 0
        try:
            with contextlib.redirect_stderr(stderr), \
                    unittest.mock.patch.object(sys, 'argv', argv):
                experiment.main()
        except SystemExit as exc:
            code = exc.code
        finally:
            experiment.git_identity = original
        return code, stderr.getvalue()

    def test_real_mode_requires_pinned_provenance(self):
        code, err = self.run_main([
            'experiment.py', '--config', str(self.config),
            '--out', str(self.tmp / 'out'), '--steps', '1',
            '--dataset-root', str(self.tmp), '--manifest-sha256', '0' * 64,
            '--tokenizer-artifact', str(self.tmp / 'tokenizer.json')])
        self.assertEqual(code, 2)
        self.assertIn('requires --provenance', err)

    def test_real_mode_rejects_synthetic_marker(self):
        config = json.loads(self.config.read_text())
        config['training']['synthetic_stream_fixture'] = True
        path = self.tmp / 'marked.json'
        path.write_text(json.dumps(config))
        code, err = self.run_main([
            'experiment.py', '--config', str(path),
            '--out', str(self.tmp / 'out2'), '--steps', '1',
            '--dataset-root', str(self.tmp), '--manifest-sha256', '0' * 64,
            '--tokenizer-artifact', str(self.tmp / 'tokenizer.json'),
            '--provenance', str(self.tmp / 'p.json'),
            '--provenance-sha256', '0' * 64])
        self.assertEqual(code, 2)
        self.assertIn('must not set synthetic_stream_fixture', err)

    def test_synthetic_mode_rejects_provenance(self):
        config = json.loads((CFG / 'splot-stream-synthetic-qat-ptq.json').read_text())
        path = self.tmp / 'synthetic.json'
        path.write_text(json.dumps(config))
        code, err = self.run_main([
            'experiment.py', '--config', str(path),
            '--out', str(self.tmp / 'out3'), '--steps', '1',
            '--dataset-root', str(self.tmp), '--manifest-sha256', '0' * 64,
            '--tokenizer-artifact', str(self.tmp / 'tokenizer.json'),
            '--provenance', str(self.tmp / 'p.json'),
            '--provenance-sha256', '0' * 64])
        self.assertEqual(code, 2)
        self.assertIn('only valid for real-stream-v1', err)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
