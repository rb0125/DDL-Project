#!/usr/bin/env python3
"""Summarize PyTorch CPU/CUDA phase traces or the matched TF32 timing reports."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path

from summarize_pipeline_nsys import duration, within_steps


def summarize_trace(path):
    events = json.loads(path.read_text(encoding='utf-8'))['traceEvents']
    spans = [event for event in events if event.get('ph') == 'X' and event.get('dur', 0) > 0]
    markers = [event for event in spans if event.get('cat') == 'user_annotation' and
               event['name'].startswith('mtr.step.rank.')]
    if not markers:
        raise ValueError(f'{path}: no marked training steps')
    rank = int(markers[0]['name'].split('.')[3])
    stage = 'encoder' if rank % 2 == 0 else 'decoder'
    thread = (markers[0]['pid'], markers[0]['tid'])
    steps = [(event['ts'], event['ts'] + event['dur']) for event in markers]
    phases = sorted(
        (event['ts'], event['ts'] + event['dur'], event['name'][4:])
        for event in spans if event.get('cat') == 'user_annotation'
        and (event['pid'], event['tid']) == thread
        and event['name'].startswith('mtr.') and not event['name'].startswith('mtr.step.rank.')
    )
    bounds = [start for start, _, _ in phases]
    launches = {event.get('args', {}).get('correlation'): event['ts'] for event in spans
                if event.get('cat') in ('cuda_runtime', 'cuda_driver')
                and (event['pid'], event['tid']) == thread
                and 'correlation' in event.get('args', {})}
    kernels = [event for event in spans if event.get('cat') == 'kernel']
    if not kernels:
        raise ValueError(f'{path}: no CUDA kernel activity')

    host = defaultdict(list)
    gpu = defaultdict(list)
    top_kernels = defaultdict(list)
    compute, nccl, copies = [], [], []
    for start, end, name in phases:
        host[name].append((start, end))
    for event in kernels:
        span = (event['ts'], event['ts'] + event['dur'])
        (nccl if 'nccl' in event['name'].lower() else compute).append(span)
        top_kernels[event['name']].append(span)
        launch = launches.get(event.get('args', {}).get('correlation'))
        if launch is not None:
            index = bisect_right(bounds, launch) - 1
            if index >= 0 and launch < phases[index][1]:
                gpu[phases[index][2]].append(span)
    for event in spans:
        if event.get('cat') in ('gpu_memcpy', 'gpu_memset'):
            copies.append((event['ts'], event['ts'] + event['dur']))

    scale = len(steps) * 1000  # Chrome trace timestamps are microseconds.
    wall = duration(steps)
    busy = duration(within_steps(compute + nccl + copies, steps))
    print(f'Rank {rank} {stage}: {len(steps)} traced steps, {wall / scale:.1f} ms/step')
    print(f'  Compute kernels {duration(within_steps(compute, steps)) / scale:.1f}, '
          f'NCCL kernels {duration(within_steps(nccl, steps)) / scale:.1f}, '
          f'no traced GPU activity {(wall - busy) / scale:.1f} ms/step')
    for name, ranges in sorted(host.items()):
        kernel_ms = (f'{duration(within_steps(gpu[name], steps)) / scale:.1f}' if gpu[name] else 'unmatched')
        print(f'  {name:30} host {duration(within_steps(ranges, steps)) / scale:7.1f}  GPU {kernel_ms:>9} ms/step')
    totals = sorted(((duration(within_steps(ranges, steps)), name) for name, ranges in top_kernels.items()),
                    reverse=True)
    for elapsed, name in totals[:5]:
        print(f'  GPU kernel {elapsed / scale:7.1f} ms/step {name[:180]}')


def summarize_comparison(root, reference_ms, budget):
    off = json.loads((root / 'tf32_off.json').read_text())
    on = json.loads((root / 'tf32_on.json').read_text())
    for key, expected in {'gpu_count': 16, 'node_count': 4, 'nominal_global_batch_size': 80,
                          'start_step': 40, 'target_steps': 65, 'measured_steps': 20,
                          'decoder_metrics_enabled': True, 'torch_profiled': False}.items():
        if off[key] != expected or on[key] != expected:
            raise ValueError(f'Unexpected matched timing value for {key}')
    for key in ('logical_parameter_count', 'dataset_scenario_count', 'steps_per_epoch', 'cudnn_tf32'):
        if off[key] != on[key]:
            raise ValueError(f'TF32 timing reports disagree on {key}')
    if off['matmul_tf32'] or not on['matmul_tf32']:
        raise ValueError('TF32 flags do not match the requested experiment')
    if [r['hostname'] for r in off['gpu_memory_by_rank']] != [r['hostname'] for r in on['gpu_memory_by_rank']]:
        raise ValueError('TF32 comparison had different rank placement')

    before, after = off['average_loop_step_ms'], on['average_loop_step_ms']
    delta = before - after
    print(f'TF32 off {before:.2f}; TF32 on {after:.2f}; difference {delta:.2f} ms/step ({delta / before:.1%})')
    for label, report in (('TF32 off', off), ('TF32 on', on)):
        wait = max(rank['average_batch_preparation_ms'] for rank in report['gpu_memory_by_rank'])
        print(f'{label}: slowest rank averaged {wait:.2f} ms/step preparing batches')

    # Use the observed pair difference with the previous unprofiled reference.
    checkpoint_seconds = 4.4
    steps_per_epoch = off['steps_per_epoch']
    starting_step = off['start_step']
    print(f'Projections from {reference_ms:.2f} ms/step and {budget:.2f} available GPU node-hours')
    for label, rate in (('Reference', reference_ms), ('TF32 adjusted', reference_ms - delta)):
        if rate <= 0:
            raise ValueError('The measured difference exceeds the reference step time')
        for epochs in (6, 20):
            steps = epochs * steps_per_epoch - starting_step
            hours = (steps * rate / 1000 + epochs * checkpoint_seconds) / 3600
            charged = hours + 6 * math.ceil(hours / 48)
            print(f'{label}, epoch {epochs}: {hours:.2f} wall hours, {charged:.2f} charged preempt node-hours')
        affordable = []
        for starts in (1, 2):
            hours = min(48, max(0, budget - 6 * starts))
            affordable.append(math.floor((hours * 3600 + starting_step * rate / 1000) /
                                         (steps_per_epoch * rate / 1000 + checkpoint_seconds)))
        print(f'{label}: {affordable[0]} / {affordable[1]} full epochs affordable without / with one restart')
    print('Budget assumes 4 nodes, no queue/startup/replay time, and the 25% rate after each full-rate window.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='*')
    parser.add_argument('--comparison-dir', type=Path)
    parser.add_argument('--reference-ms', type=float, default=2592.24)
    parser.add_argument('--budget-node-hours', type=float, default=39.0)
    args = parser.parse_args()
    if not args.traces and args.comparison_dir is None:
        parser.error('Provide trace files or --comparison-dir')
    try:
        if args.comparison_dir:
            summarize_comparison(args.comparison_dir, args.reference_ms, args.budget_node_hours)
        if args.traces:
            print('Host phases include waits; GPU phases include kernels matched to launches.')
            print('Overlapping GPU intervals are merged within each category. Categories can overlap.')
            for path in args.traces:
                summarize_trace(path)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
