#!/usr/bin/env python3
"""Prepare a small, separate Waymo subset for MTR smoke tests."""

import argparse
import os
import pickle
import sys
from pathlib import Path

import tensorflow as tf

# The existing preprocessing script imports its neighboring waymo_types module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mtr' / 'datasets' / 'waymo'))
from data_preprocess import process_waymo_data_with_scenario_proto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-shard', required=True, type=Path)
    parser.add_argument('--validation-shard', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path,
                        help='New directory; existing directories are never overwritten')
    parser.add_argument('--train-count', type=int, default=16)
    parser.add_argument('--validation-count', type=int, default=2)
    args = parser.parse_args()
    if args.train_count < 1 or args.validation_count < 1:
        parser.error('Record counts must be positive')
    for shard in (args.training_shard, args.validation_shard):
        if not shard.is_file():
            parser.error(f'Shard not found: {shard}')

    # Creating a fresh directory protects both the raw dataset and earlier runs.
    args.output.mkdir(parents=True, exist_ok=False)
    for label, source, count, directory, info_file in (
        ('training', args.training_shard, args.train_count,
         'processed_scenarios_training', 'processed_scenarios_training_infos.pkl'),
        ('validation', args.validation_shard, args.validation_count,
         'processed_scenarios_validation', 'processed_scenarios_val_infos.pkl'),
    ):
        dest = args.output / directory
        dest.mkdir()
        subset_file = args.output / f'{label}_subset.tfrecord'
        written = 0
        # Writing a bounded copy lets the existing transformation remain unchanged.
        with tf.io.TFRecordWriter(str(subset_file)) as writer:
            for record in tf.data.TFRecordDataset(str(source)).take(count):
                writer.write(record.numpy())
                written += 1
        if written != count:
            raise RuntimeError(f'{source} contains only {written} records; requested {count}')
        print(f'Processing {written} {label} scenarios...', flush=True)
        infos = process_waymo_data_with_scenario_proto(str(subset_file), output_path=str(dest))
        if len(infos) != count:
            raise RuntimeError(f'Expected {count} {label} scenarios, got {len(infos)}')
        with (args.output / info_file).open('wb') as stream:
            pickle.dump(infos, stream)
        print(f'Wrote {len(infos)} {label} samples to {dest}', flush=True)
    print(f'Subset ready at {args.output}', flush=True)


if __name__ == '__main__':
    # This preprocessing task is CPU-only, including on a GPU allocation.
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    main()
