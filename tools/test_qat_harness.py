"""CLI QAT identity/resume and fail-closed tests for the opt-in config."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs/experiments'
PYTHONPATH = os.pathsep.join(str(ROOT / p) for p in ('src', 'tools', 'tools/rep'))


def load(name):
    return json.loads((CFG / name).read_text())


def write(directory, name, cfg):
    path = Path(directory) / name
    path.write_text(json.dumps(cfg, indent=2) + '\n')
    return path


def run_cli(config, out, steps, resume=False, expect=0):
    env = dict(os.environ, PYTHONPATH=PYTHONPATH, OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONUTF8='1')
    command = [sys.executable, str(ROOT / 'tools/experiment.py'), '--config', str(config),
               '--out', str(out), '--steps', str(steps), '--device', 'cpu']
    if resume:
        command.append('--resume')
    proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    if expect == 0 and proc.returncode != 0:
        raise AssertionError(f'CLI failed: {proc.stdout}\n{proc.stderr}')
    if expect != 0 and proc.returncode == 0:
        raise AssertionError(f'CLI unexpectedly passed: {proc.stdout}\n{proc.stderr}')
    return proc


def checkpoint(path):
    return torch.load(Path(path) / 'checkpoint.pt', map_location='cpu', weights_only=True)


def run_json(path):
    return json.loads((Path(path) / 'run.json').read_text())


def equal(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def history_without_timing(rows):
    ignore = {'step_seconds', 'peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes'}
    return [{k: v for k, v in row.items() if k not in ignore} for row in rows]


class QATHarnessTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_qat_cli_resume_exact_and_legacy_off(self):
        qat_cfg = load('splot-smoke-synthetic-fp32-chunk64-qat.json')
        plain_cfg = load('splot-smoke-synthetic-fp32-chunk64.json')
        with tempfile.TemporaryDirectory() as tmp:
            qat_path = write(tmp, 'qat.json', qat_cfg)
            cont = Path(tmp) / 'qat-cont'
            split = Path(tmp) / 'qat-split'
            run_cli(qat_path, cont, 4)
            run_cli(qat_path, split, 2)
            before = hashlib.sha256((split / 'checkpoint.pt').read_bytes()).hexdigest()
            run_cli(qat_path, split, 4, resume=True)
            a, b = checkpoint(cont), checkpoint(split)
            for key in ('model', 'optimizer', 'rng'):
                self.assertTrue(equal(a[key], b[key]))
            self.assertEqual(a['identity'], b['identity'])
            ja, jb = run_json(cont), run_json(split)
            self.assertEqual(ja['identity'], jb['identity'])
            self.assertEqual(history_without_timing(ja['history']),
                             history_without_timing(jb['history']))
            self.assertEqual(ja['validation'], jb['validation'])
            self.assertIn('qat', ja)
            self.assertEqual(ja['qat']['inventory']['tensor_count'], 96)
            self.assertNotEqual(before, hashlib.sha256((split / 'checkpoint.pt').read_bytes()).hexdigest())

            plain_path = write(tmp, 'plain.json', plain_cfg)
            plain_out = Path(tmp) / 'plain'
            run_cli(plain_path, plain_out, 2)
            plain_run = run_json(plain_out)
            self.assertNotIn('qat', plain_run)

            cross = Path(tmp) / 'cross'
            run_cli(qat_path, cross, 2)
            before = hashlib.sha256((cross / 'checkpoint.pt').read_bytes()).hexdigest()
            proc = run_cli(plain_path, cross, 4, resume=True, expect=2)
            self.assertIn('identity mismatch', proc.stderr + proc.stdout)
            self.assertEqual(before, hashlib.sha256((cross / 'checkpoint.pt').read_bytes()).hexdigest())

    def test_qat_unsupported_precision_and_algorithm_fail_closed(self):
        qat_cfg = load('splot-smoke-synthetic-fp32-chunk64-qat.json')
        with tempfile.TemporaryDirectory() as tmp:
            for label, mutate in (
                ('bf16', lambda c: c['training'].__setitem__('precision', 'bf16')),
                ('fp8', lambda c: c['training'].__setitem__('precision', 'fp8')),
                ('scan', lambda c: c['recurrence'].__setitem__('gdn_algorithm', 'scan')),
            ):
                cfg = copy.deepcopy(qat_cfg)
                mutate(cfg)
                path = write(tmp, f'{label}.json', cfg)
                out = Path(tmp) / label
                proc = run_cli(path, out, 1, expect=2)
                text = proc.stderr + proc.stdout
                self.assertIn('qat requires', text)
                self.assertFalse((out / 'checkpoint.pt').exists())
                self.assertFalse((out / 'run.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
