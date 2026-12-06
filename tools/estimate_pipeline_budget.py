#!/usr/bin/env python3
"""Project the remaining 20-epoch runtime from both 16-GPU pilot segments."""

import argparse
import json
import math
from pathlib import Path


def read_segment(path, start, end):
    with path.open() as stream:
        result = json.load(stream)
    expected = {
        'start_step': start, 'target_steps': end, 'gpu_count': 16, 'node_count': 4,
        'pipeline_stages': 2, 'pipeline_replicas': 8, 'nominal_global_batch_size': 80,
        'microbatches_per_replica': 2, 'target_epochs': 20,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f'{path}: expected {key}={value}, got {result.get(key)}')
    for key in ('training_wall_seconds', 'final_checkpoint_wall_seconds'):
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f'{path}: invalid {key}')
    if result['measured_steps'] + result['warmup_steps'] != end - start:
        raise ValueError(f'{path}: inconsistent benchmark step count')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot_dir', type=Path)
    args = parser.parse_args()
    try:
        first = read_segment(args.pilot_dir / 'pilot.json', 0, 20)
        second = read_segment(args.pilot_dir / 'resume.json', 20, 40)
        for key in ('steps_per_epoch', 'dataset_scenario_count', 'logical_parameter_count'):
            if first[key] != second[key]:
                raise ValueError(f'Pilot segments disagree on {key}')
        steps = first['steps_per_epoch']
        if steps <= 40 or steps != first['dataset_scenario_count'] // 80:
            raise ValueError('Expected a full-data epoch with both pilot segments before its first checkpoint')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    remaining = 20 * steps - 40
    loop_seconds = [part['training_wall_seconds'] / 20 for part in (first, second)]
    checkpoint_seconds = [part['final_checkpoint_wall_seconds'] for part in (first, second)]
    elapsed = sum(loop_seconds) / 2 * remaining + sum(checkpoint_seconds) / 2 * 20
    upper = max(loop_seconds) * remaining + max(checkpoint_seconds) * 20
    print(f'{steps:,} steps per epoch; {remaining:,} steps left after the pilot')
    print(f'Pilot loop seconds per step: {loop_seconds[0]:.3f}, {loop_seconds[1]:.3f}')
    print(f'Pilot checkpoint seconds: {checkpoint_seconds[0]:.1f}, {checkpoint_seconds[1]:.1f}')
    for label, seconds in [('Mean observed rates', elapsed), ('Slower observed rates', upper)]:
        hours = seconds / 3600
        print(f'{label}: {hours:.2f} wall hours, {hours * 16:.1f} GPU-hours, {hours * 4:.1f} GPU node-hours')
    print('Projection includes data loading and 20 epoch checkpoints. Add job startup and walltime margin.')


if __name__ == '__main__':
    main()
