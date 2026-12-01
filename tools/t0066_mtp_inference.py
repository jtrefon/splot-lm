"""T0066 trained-checkpoint D0/D1/D2 exact benchmark on the A2 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0052_pretraining as t52
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from splot.dense import segments
from splot.speculative import ModelRunner, generate
from speculation_trace import TraceCollector, run_d0, summarize


def tree_close(a, b, *, atol=1e-4, rtol=1e-5):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape:
            return False, None
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            return False, None
        diff = float((a - b).abs().max())
        return bool(torch.allclose(a, b, atol=atol, rtol=rtol)), diff
    if isinstance(a, (tuple, list)):
        if not isinstance(b, (tuple, list)) or len(a) != len(b):
            return False, None
        values = [tree_close(x, y, atol=atol, rtol=rtol)
                  for x, y in zip(a, b)]
        return all(ok for ok, _ in values), max(
            (diff for _, diff in values if diff is not None), default=0.0)
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return False, None
        values = [tree_close(a[key], b[key], atol=atol, rtol=rtol)
                  for key in a]
        return all(ok for ok, _ in values), max(
            (diff for _, diff in values if diff is not None), default=0.0)
    if a is None or b is None:
        return a is b, 0.0
    return a == b, 0.0


def cache_close(a, b, *, atol=1e-4, rtol=1e-5):
    if a is None or b is None:
        return a is b, None
    if (a.owner is not b.owner or a.rows != b.rows or a.loops != b.loops
            or a.readouts != b.readouts or a.algorithm != b.algorithm):
        return False, None
    return tree_close(a.states, b.states, atol=atol, rtol=rtol)


def prompt_sha(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()


def select_prompts(dataset, panel, contexts):
    candidates = []
    for block_id in panel['block_ids']:
        block = dataset.read_block(block_id)
        inputs, _ = t52.collate([block], 'cpu')
        plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
        runs = sorted(((len(ix), ix) for ix, _ in plans[0]), reverse=True)
        if not runs:
            continue
        length, ix = runs[0]
        if length < max(contexts):
            continue
        candidates.append({
            'block_id': block_id, 'domain': block['domain'],
            'language': block['language'], 'length': length,
            'tokens': [block['input_ids'][p] for p in ix],
        })

    def pick(language, count):
        pool = [row for row in candidates if row['language'] == language]
        pool.sort(key=lambda row: (row['domain'], prompt_sha(row['tokens'])))
        chosen = []
        seen = set()
        for row in pool:
            if row['domain'] not in seen:
                chosen.append(row)
                seen.add(row['domain'])
            if len(chosen) >= count:
                break
        if len(chosen) < count:
            used = {row['block_id'] for row in chosen}
            for row in pool:
                if row['block_id'] not in used:
                    chosen.append(row)
                if len(chosen) >= count:
                    break
        return chosen

    selected = pick('pl', 4) + pick('en', 4)
    if len(selected) < 8:
        raise RuntimeError('insufficient 512-token validation prompts')
    result = []
    for row in selected:
        result.append((row['domain'], row['language'], row))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--contexts', default='128,512')
    parser.add_argument('--prompts', type=int, default=8)
    parser.add_argument('--generate', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--liveness', type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('output must be empty')
    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()

    def stage(phase, **extra):
        if args.stage is not None:
            payload = {'updated_monotonic': time.monotonic(), 'phase': phase}
            payload.update(extra)
            mtp.write_atomic(args.stage, payload)

    stage('start')
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = mtp.load(args.config)
    panel = mtp.load(args.panel)
    contexts = [int(value) for value in args.contexts.split(',')]
    model, _, _, _ = mtp.build(config, args.device, args.checkpoint)
    model.eval()
    selected = select_prompts(dataset, panel, contexts)
    prompts = []
    for index, (domain, language, row) in enumerate(selected[:args.prompts]):
        prompts.append({
            'id': index,
            'block_id': row['block_id'],
            'domain': domain,
            'language': language,
            'run_length': row['length'],
            'tokens': row['tokens'],
        })
    target = ModelRunner(model, 2, offset2=False)
    shallow_d1 = ModelRunner(model, 1, offset2=False)
    shallow_d2 = ModelRunner(model, 1, offset2=True)

    def sync_clock():
        torch.cuda.synchronize(args.device)
        return time.monotonic_ns()

    def run_system(system, prompt, context):
        tokens = prompt['tokens'][:context]
        collector = TraceCollector()
        torch.cuda.synchronize(args.device)
        started = time.perf_counter()
        if system == 'D0':
            result = run_d0(target, tokens, args.generate, greedy=True,
                            rng=torch.Generator().manual_seed(42),
                            observer=collector, clock=sync_clock)
        elif system == 'D1':
            result = generate(target, shallow_d1, tokens, args.generate,
                              strategy='D1', draft_length=2, greedy=True,
                              rng=torch.Generator().manual_seed(42),
                              observer=collector, clock=sync_clock)
        elif system == 'D2':
            result = generate(target, shallow_d2, tokens, args.generate,
                              strategy='D2', draft_length=2, greedy=True,
                              rng=torch.Generator().manual_seed(42),
                              observer=collector, clock=sync_clock)
        else:
            raise ValueError('unknown system')
        torch.cuda.synchronize(args.device)
        wall = time.perf_counter() - started
        return result, wall, summarize(collector.events)

    # Warm each system on the first prompt/context once.
    stage('warmup')
    for system in ('D0', 'D1', 'D2'):
        run_system(system, prompts[0], contexts[0])
    stage('benchmark')
    torch.cuda.reset_peak_memory_stats(args.device)
    runs = []
    paired = defaultdict(lambda: defaultdict(list))
    exact_failures = 0
    for repeat in range(args.repeats):
        order = ('D0', 'D1', 'D2') if repeat % 3 == 0 else (
            ('D1', 'D2', 'D0') if repeat % 3 == 1 else ('D2', 'D0', 'D1'))
        for prompt in prompts:
            for context in contexts:
                d0_tokens = None
                for system in order:
                    result, wall, trace = run_system(system, prompt, context)
                    tokens = result.tokens
                    exact = d0_tokens is None or tokens == d0_tokens
                    if system == 'D0':
                        d0_tokens = tokens
                    fresh, _ = target.advance(None, prompt['tokens'][:context] + list(tokens))
                    target_cache, target_cache_max = cache_close(
                        result.target.cache, fresh.cache)
                    target_logits, target_logits_max = tree_close(
                        result.target.next_logits, fresh.next_logits)
                    if system == 'D0':
                        shallow = shallow_d1
                        shallow_result = None
                        shallow_cache, shallow_cache_max = True, 0.0
                        shallow_logits, shallow_logits_max = True, 0.0
                    else:
                        shallow = shallow_d2 if system == 'D2' else shallow_d1
                        shallow_result = result.shallow
                        fresh_s, _ = shallow.advance(
                            None, prompt['tokens'][:context] + list(tokens))
                        shallow_cache, shallow_cache_max = cache_close(
                            shallow_result.cache, fresh_s.cache)
                        shallow_logits, shallow_logits_max = tree_close(
                            shallow_result.next_logits, fresh_s.next_logits)
                    if system == 'D2':
                        shallow_offset2, shallow_offset2_max = tree_close(
                            shallow_result.offset2_logits,
                            fresh_s.offset2_logits)
                    else:
                        shallow_offset2, shallow_offset2_max = True, 0.0
                    if not exact or not target_cache or not target_logits \
                            or not shallow_cache or not shallow_logits \
                            or not shallow_offset2:
                        exact_failures += 1
                    row = {
                        'repeat': repeat, 'system': system,
                        'prompt_id': prompt['id'], 'context': context,
                        'tokens_sha256': prompt_sha(list(tokens)),
                        'exact_equal_d0': exact,
                        'target_cache_equal': target_cache,
                        'target_cache_max_abs': target_cache_max,
                        'target_logits_equal': target_logits,
                        'target_logits_max_abs': target_logits_max,
                        'shallow_cache_equal': shallow_cache,
                        'shallow_cache_max_abs': shallow_cache_max,
                        'shallow_logits_equal': shallow_logits,
                        'shallow_logits_max_abs': shallow_logits_max,
                        'shallow_offset2_equal': shallow_offset2,
                        'shallow_offset2_max_abs': shallow_offset2_max,
                        'wall_total_seconds': wall,
                        'trace': trace,
                    }
                    runs.append(row)
                    key = (prompt['id'], context)
                    paired[key][system].append(trace['timing']['decode_seconds'])
    # Paired medians against D0.
    comparisons = {}
    for system in ('D1', 'D2'):
        ratios = []
        totals = []
        for key, systems in paired.items():
            if not systems.get('D0') or not systems.get(system):
                continue
            ratios.append(statistics.median(systems[system])
                          / statistics.median(systems['D0']))
            totals.append(sum(systems[system]) / sum(systems['D0']))
        comparisons[system] = {
            'paired_median_decode_ratio': statistics.median(ratios)
            if ratios else None,
            'paired_median_decode_reduction': 1 - statistics.median(ratios)
            if ratios else None,
            'paired_sum_total_ratio': statistics.median(totals)
            if totals else None,
            'pairs': len(ratios),
        }
    # Aggregate per system/context.
    aggregate = {}
    for system in ('D0', 'D1', 'D2'):
        for context in contexts:
            rows = [row for row in runs
                    if row['system'] == system and row['context'] == context]
            if not rows:
                continue
            aggregate[f'{system}-{context}'] = {
                'runs': len(rows),
                'median_decode_seconds': statistics.median(
                    row['trace']['timing']['decode_seconds'] for row in rows),
                'median_total_seconds': statistics.median(
                    row['trace']['timing']['total_seconds'] for row in rows),
                'median_committed_tokens_per_decode_second': statistics.median(
                    row['trace']['timing']['committed_tokens_per_decode_second']
                    for row in rows
                    if row['trace']['timing']['committed_tokens_per_decode_second'] is not None),
                'acceptance_per_verified': statistics.median(
                    row['trace']['acceptance_per_verified'] for row in rows
                    if row['trace']['acceptance_per_verified'] is not None)
                if any(row['trace']['acceptance_per_verified'] is not None
                       for row in rows) else None,
                'target_calls': statistics.median(
                    row['trace']['work']['target_calls'] for row in rows),
                'shallow_calls': statistics.median(
                    row['trace']['work']['shallow_calls'] for row in rows),
                'exact_equal_d0_all': all(row['exact_equal_d0'] for row in rows),
                'cache_logits_all': all(
                    row['target_cache_equal'] and row['target_logits_equal']
                    and row['shallow_cache_equal'] and row['shallow_logits_equal']
                    and row['shallow_offset2_equal'] for row in rows),
            }
    # One bounded stochastic D2 run; no seed-identical token claim.
    stochastic = None
    try:
        collector = TraceCollector()
        result = generate(target, shallow_d2, prompts[0]['tokens'][:contexts[0]],
                          args.generate, strategy='D2', draft_length=2,
                          greedy=False, temperature=1.0,
                          rng=torch.Generator().manual_seed(2026),
                          observer=collector, clock=sync_clock)
        stochastic = {
            'tokens': len(result.tokens),
            'trace': summarize(collector.events),
            'finite_probability_path': True,
        }
    except Exception as exc:
        stochastic = {'error': f'{type(exc).__name__}: {exc}'}
    free, total = torch.cuda.mem_get_info(args.device)
    result = {
        'schema': 'splot-t0066-mtp-inference-v1',
        'checkpoint_sha256': mtp.sha_file(args.checkpoint),
        'checkpoint_bytes': args.checkpoint.stat().st_size,
        'config_sha256': mtp.sha(config),
        'manifest_sha256': dataset.manifest_sha256,
        'panel_sha256': mtp.sha(panel),
        'contexts': contexts,
        'prompts': [{
            'id': prompt['id'], 'block_id': prompt['block_id'],
            'domain': prompt['domain'], 'language': prompt['language'],
            'run_length': prompt['run_length'],
            'token_sha256': prompt_sha(prompt['tokens'][:max(contexts)]),
        } for prompt in prompts],
        'generated_tokens': args.generate,
        'repeats': args.repeats,
        'runs': runs,
        'aggregate': aggregate,
        'comparisons': comparisons,
        'stochastic_d2': stochastic,
        'exact_failures': exact_failures,
        'cache_tolerance': {'atol': 1e-4, 'rtol': 1e-5},
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(args.device),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(args.device),
        'gpu_free_end_bytes': free,
        'gpu_total_bytes': total,
        'target_10pct_decode_reduction': {
            system: (comparisons[system]['paired_median_decode_reduction'] is not None
                     and comparisons[system]['paired_median_decode_reduction'] >= .10)
            for system in ('D1', 'D2')},
        'test_blocks_read': False,
    }
    result['passed'] = (exact_failures == 0
                        and all(row['exact_equal_d0'] for row in runs)
                        and all(row['target_cache_equal'] and row['target_logits_equal']
                                and row['shallow_cache_equal']
                                and row['shallow_logits_equal']
                                and row['shallow_offset2_equal'] for row in runs)
                        and isinstance(stochastic, dict)
                        and 'trace' in stochastic)
    mtp.write(out / 'inference.json', result)
    if heartbeat is not None:
        heartbeat.stop()
    stage('done')
    print(json.dumps({key: result[key] for key in
                      ('contexts', 'prompts', 'aggregate', 'comparisons',
                       'stochastic_d2', 'exact_failures',
                       'target_10pct_decode_reduction', 'peak_cuda_allocated_bytes',
                       'peak_cuda_reserved_bytes', 'passed')}, indent=2)[:12000])
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
