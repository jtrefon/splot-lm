"""T0066 analysis: MTP learning guardrail, cost, graph hardening and D0/D1/D2."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + '\n')


def supervisor(path):
    samples = 0
    min_gpu = min_host = None
    max_gpu = max_rss = max_swap = 0
    elapsed = None
    status = None
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get('event') == 'sample':
            samples += 1
            if row.get('gpu_free') is not None:
                min_gpu = row['gpu_free'] if min_gpu is None else min(min_gpu, row['gpu_free'])
            min_host = row['host_available'] if min_host is None else min(min_host, row['host_available'])
            max_gpu = max(max_gpu, row.get('own_gpu') or 0)
            max_rss = max(max_rss, row.get('rss') or 0)
            max_swap = max(max_swap, row.get('swap') or 0)
        elif row.get('event') == 'stop':
            elapsed = row.get('elapsed_s')
            status = row.get('status')
    return {'samples': samples, 'min_gpu_free_bytes': min_gpu,
            'min_host_available_bytes': min_host,
            'max_owned_gpu_bytes': max_gpu,
            'max_owned_rss_bytes': max_rss,
            'max_swap_used_bytes': max_swap,
            'elapsed_s': elapsed, 'status': status}


def phase_medians(inference, system, context):
    rows = [row for row in inference['runs']
            if row['system'] == system and row['context'] == context]
    phases = {}
    for row in rows:
        for key, value in row['trace']['timing']['phase_seconds'].items():
            phases.setdefault(key, []).append(value)
    return {key: statistics.median(values) for key, values in sorted(phases.items())}


def max_cache_delta(inference):
    values = []
    for row in inference['runs']:
        for key in ('target_cache_max_abs', 'target_logits_max_abs',
                    'shallow_cache_max_abs', 'shallow_logits_max_abs',
                    'shallow_offset2_max_abs'):
            if row.get(key) is not None:
                values.append(row[key])
    return max(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a0', required=True, type=Path)
    parser.add_argument('--a2', required=True, type=Path)
    parser.add_argument('--panel-a0', type=Path)
    parser.add_argument('--panel-a2', type=Path)
    parser.add_argument('--preflight', required=True, type=Path)
    parser.add_argument('--inference', required=True, type=Path)
    parser.add_argument('--graph-check', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--a0-supervisor', required=True, type=Path)
    parser.add_argument('--a2-supervisor', required=True, type=Path)
    parser.add_argument('--inference-supervisor', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    a0 = load(args.a0)
    a2 = load(args.a2)
    preflight = load(args.preflight)
    inference = load(args.inference)
    graph = load(args.graph_check)
    profile = load(args.profile)
    a0_panel = load(args.panel_a0) if args.panel_a0 else a0['final_panel']
    a2_panel = load(args.panel_a2) if args.panel_a2 else a2['final_panel']

    def depth_mean(panel, key):
        values = [panel['offset2_depth'][str(depth)][key] for depth in (1, 2)]
        return statistics.mean(values)

    a0_offset_accuracy = depth_mean(a0_panel, 'accuracy')
    a2_offset_accuracy = depth_mean(a2_panel, 'accuracy')
    a2_offset_nll = depth_mean(a2_panel, 'nll')
    a2_offset_bpb = (a2_offset_nll * a2_panel['offset2_labels']
                     / (__import__('math').log(2)
                        * a2_panel['offset2_content_bytes'])
                     if a2_panel['offset2_content_bytes'] else None)
    ntp_regression = (a2_panel['ntp_bpb'] - a0_panel['ntp_bpb']) / a0_panel['ntp_bpb']
    val_regression = (a2['full_validation']['total']['content_bpb']
                      - a0['full_validation']['total']['content_bpb']) / a0['full_validation']['total']['content_bpb']
    a2_steps = a2['history']
    grad_steps = {
        'steps': len(a2_steps),
        'offset_tensors_all_2': all(row['grads']['offset_tensors'] == 2 for row in a2_steps),
        'offset_finite_all': all(row['grads']['offset_finite'] for row in a2_steps),
        'other_finite_all': all(row['grads']['other_finite'] for row in a2_steps),
        'offset_norm_sum_first': a2_steps[0]['grads']['offset_norm_sum'],
        'offset_norm_sum_last': a2_steps[-1]['grads']['offset_norm_sum'],
    }
    a0_steps = a0['history']
    a0_inactive = all(row['grads']['offset_tensors'] == 0 for row in a0_steps)
    phases = {}
    for system in ('D0', 'D1', 'D2'):
        for context in (128, 512):
            phases[f'{system}-{context}'] = phase_medians(inference, system, context)
    top = {}
    for key, values in phases.items():
        if values:
            name, seconds = max(values.items(), key=lambda item: item[1])
            top[key] = {'phase': name, 'seconds': seconds}
    comparisons = inference['comparisons']
    resource = {
        'A0': supervisor(args.a0_supervisor),
        'A2': supervisor(args.a2_supervisor),
        'inference': supervisor(args.inference_supervisor),
    }
    result = {
        'schema': 'splot-t0066-analysis-v1',
        'plan': a0['plan'],
        'a0_a2_identity': {
            'same_plan': a0['plan'] == a2['plan'],
            'same_panel': a0['panel_sha256'] == a2['panel_sha256'],
            'same_config': a0['config_sha256'] == a2['config_sha256'],
            'same_start_step': a0['start_step'] == a2['start_step'] == 1344,
            'initial_model_digest_equal': a0['initial_model_digest'] == a2['initial_model_digest'],
            'initial_optimizer_digest_equal': a0['initial_optimizer_digest'] == a2['initial_optimizer_digest'],
        },
        'mtp_objective': {
            'a0_offset_inactive_all_steps': a0_inactive,
            'a2_grads': grad_steps,
            'a2_offset2_labels_total': sum(row['offset2_labels'] for row in a2_steps),
            'a0_offset2_labels_total': sum(row['offset2_labels'] for row in a0_steps),
            'a2_offset2_loss_first': a2_steps[0]['offset2'],
            'a2_offset2_loss_last': a2_steps[-1]['offset2'],
            'a2_final_offset2_depth': a2_panel['offset2_depth'],
            'a2_offset2_accuracy': a2_offset_accuracy,
            'a2_offset2_nll': a2_offset_nll,
            'a2_offset2_bpb': a2_offset_bpb,
            'offset2_metric_definition': 'mean over readout depths 1 and 2; raw harness combined fields sum two depths and are not used',
            'a2_offset2_depth2_ece': a2_panel['offset2_depth2_ece'],
            'a0_untrained_offset2_accuracy': a0_offset_accuracy,
            'a2_early_ntp_accuracy': a2_panel['early_ntp_accuracy'],
            'a2_final_ntp_accuracy': a2_panel['ntp_accuracy'],
            'offset_label_integrity': preflight['labels'],
        },
        'matched_learning': {
            'a0_panel_ntp_bpb': a0_panel['ntp_bpb'],
            'a2_panel_ntp_bpb': a2_panel['ntp_bpb'],
            'ntp_relative_regression': ntp_regression,
            'ntp_guardrail_2pct': abs(ntp_regression) <= 0.02 and ntp_regression <= 0.02,
            'a0_full_validation_bpb': a0['full_validation']['total']['content_bpb'],
            'a2_full_validation_bpb': a2['full_validation']['total']['content_bpb'],
            'full_validation_relative_regression': val_regression,
            'a2_training_seconds': a2['training_seconds'],
            'a0_training_seconds': a0['training_seconds'],
            'training_ratio': a2['training_seconds'] / a0['training_seconds'],
            'a2_full_wall_seconds': a2['full_wall_seconds'],
            'a0_full_wall_seconds': a0['full_wall_seconds'],
            'a2_steady_median_seconds': a2['steady_step_seconds']['median'],
            'a0_steady_median_seconds': a0['steady_step_seconds']['median'],
            'a2_peak_allocated_bytes': a2['peak_cuda_allocated_bytes'],
            'a0_peak_allocated_bytes': a0['peak_cuda_allocated_bytes'],
            'a2_peak_reserved_bytes': a2['peak_cuda_reserved_bytes'],
            'a0_peak_reserved_bytes': a0['peak_cuda_reserved_bytes'],
            'routing_equal': a0['routing'] == a2['routing'],
            'routing_invariant': a0['routing']['assignment_invariant'] and a2['routing']['assignment_invariant'],
        },
        'graph_hardening': {
            'passed': graph['passed'],
            'checks': {key: graph[key].get('passed') for key in
                       ('cpu_oracle', 'guards', 'one_step_full',
                        'mixed_fallback', 'slot_reuse', 'checkpoint_resume')},
            'guards': graph['guards'],
            'one_step_full': graph['one_step_full'],
            'mixed_fallback': graph['mixed_fallback'],
        },
        'integrity_resume': {
            'preflight_passed': preflight['passed'],
            'a0_resume': preflight['resume_a0'],
            'a2_resume': preflight['resume_a2'],
            'plan': preflight['plan'],
        },
        'mtp_inference': {
            'passed': inference['passed'],
            'exact_failures': inference['exact_failures'],
            'cache_tolerance': inference['cache_tolerance'],
            'max_cache_logit_delta': max_cache_delta(inference),
            'contexts': inference['contexts'],
            'prompt_count': len(inference['prompts']),
            'generated_tokens': inference['generated_tokens'],
            'repeats': inference['repeats'],
            'aggregate': inference['aggregate'],
            'comparisons': comparisons,
            'target_10pct_decode_reduction': inference['target_10pct_decode_reduction'],
            'phase_medians': phases,
            'top_phase': top,
            'stochastic_d2': {
                'tokens': inference['stochastic_d2'].get('tokens'),
                'acceptance_per_verified': inference['stochastic_d2'].get('trace', {}).get('acceptance_per_verified'),
                'trace_validated': 'trace' in inference['stochastic_d2'],
            },
            'cpu_logit_transfer_bytes_estimate': {
                key: (inference['aggregate'][key]['target_calls']
                      + inference['aggregate'][key]['shallow_calls'])
                * 16384 * 8
                for key in inference['aggregate']},
        },
        'resource': resource,
        'profile': profile,
        'test_blocks_read': False,
    }
    result['gates'] = {
        'graph_hardening': result['graph_hardening']['passed'],
        'mtp_objective': (result['mtp_objective']['a0_offset_inactive_all_steps']
                          and result['mtp_objective']['a2_grads']['offset_tensors_all_2']
                          and result['mtp_objective']['a2_grads']['offset_finite_all']
                          and result['mtp_objective']['a2_offset2_labels_total'] > 0
                          and result['mtp_objective']['offset_label_integrity']['passed']),
        'integrity_resume': result['integrity_resume']['preflight_passed'],
        'matched_learning_guardrail': result['matched_learning']['ntp_guardrail_2pct'],
        'mtp_inference_exact': result['mtp_inference']['passed'],
        'a0_a2_identity': all(result['a0_a2_identity'].values()),
    }
    result['decode_target'] = {
        'd1_10pct': comparisons['D1']['paired_median_decode_reduction'] is not None
        and comparisons['D1']['paired_median_decode_reduction'] >= .10,
        'd2_10pct': comparisons['D2']['paired_median_decode_reduction'] is not None
        and comparisons['D2']['paired_median_decode_reduction'] >= .10,
        'd1_reduction': comparisons['D1']['paired_median_decode_reduction'],
        'd2_reduction': comparisons['D2']['paired_median_decode_reduction'],
        'note': 'Target, not a correctness gate. Negative result preserved; exact target outputs required.',
    }
    result['next_bottleneck'] = {
        'phase_rank': top,
        'mechanism': ('D1 pays serial shallow draft plus committed replay; D2 at 512 '
                      'reduces target calls but target verify/bonus and shallow replay '
                      'still consume the gain. Device-resident greedy verification and '
                      'reusing the shallow verified-prefix cache are the next bounded fixes.'),
    }
    result['passed'] = all(result['gates'].values())
    write(args.out, result)
    print(json.dumps({key: result[key] for key in
                      ('a0_a2_identity', 'mtp_objective', 'matched_learning',
                       'graph_hardening', 'integrity_resume', 'mtp_inference',
                       'resource', 'gates', 'decode_target', 'next_bottleneck',
                       'passed')}, indent=2)[:16000])


if __name__ == '__main__':
    main()
