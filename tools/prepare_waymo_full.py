#!/usr/bin/env python3
"""Build MTR inputs from the complete Waymo Motion v1.3.1 Scenario splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from time import monotonic


SPLITS = {'training': (1000, 'training'), 'validation': (150, 'val')}


def fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def write_pickle(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_pickle(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def sample_name(info):
    return f"sample_{info['scenario_id']}.pkl"


def process_shard(source, samples, marker):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mtr/datasets/waymo'))
    from data_preprocess import process_waymo_data_with_scenario_proto

    start = monotonic()
    source_stat = fingerprint(source)
    # The split index stays unpublished until every shard has a completion
    # marker. Retrying an unmarked shard rewrites its samples in place, avoiding
    # a cross-directory Lustre rename and lock acquisition for every scenario.
    infos = process_waymo_data_with_scenario_proto(str(source), str(samples), private_threadpool_size=1)
    names = {sample_name(info) for info in infos}
    if not infos or len(names) != len(infos) or source_stat != fingerprint(source):
        raise RuntimeError(f'Empty shard, duplicate scenario IDs, or input changed: {source}')
    write_pickle(marker, (source_stat, infos))
    return source.name, len(infos), monotonic() - start


def prepare_split(raw_root, output, split, workers, max_shards):
    count, info_split = SPLITS[split]
    sources = [raw_root / split / f'{split}.tfrecord-{i:05d}-of-{count:05d}' for i in range(count)]
    available = [source for source in sources if source.is_file()]
    if not available or (len(available) != count and max_shards is None):
        raise RuntimeError(f'{split}: found {len(available)}/{count} expected shards in {raw_root / split}')

    samples = output / f'processed_scenarios_{split}'
    progress = output / '.shards' / split
    index = output / f'processed_scenarios_{info_split}_infos.pkl'
    samples.mkdir(exist_ok=True)
    progress.mkdir(parents=True, exist_ok=True)
    markers = {source: progress / f'{source.name}.pkl' for source in sources}
    pending = [source for source in available if not markers[source].is_file()]
    if index.exists() and (pending or len(available) != count):
        raise RuntimeError(f'{index} already exists but the input or shard state is incomplete. Check the paths.')
    for source in available:
        marker = markers[source]
        if marker.is_file() and load_pickle(marker)[0] != fingerprint(source):
            raise RuntimeError(f'Completed shard changed: {source}. Restore the input or use a fresh output root.')

    selected = pending[:max_shards]
    if selected:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(process_shard, source, samples, markers[source]) for source in selected]
            for future in as_completed(futures):
                name, scenarios, seconds = future.result()
                print(f'{name}: {scenarios} scenarios in {seconds:.1f}s', flush=True)

    complete = sum(marker.is_file() for marker in markers.values())
    if complete != count or len(available) != count:
        print(f'{split}: {complete}/{count} shards complete. The full split index will be written after all shards are ready.')
        return

    infos = []
    for source in sources:
        recorded_stat, shard_infos = load_pickle(markers[source])
        if recorded_stat != fingerprint(source):
            raise RuntimeError(f'Input changed: {source}')
        infos.extend(shard_infos)
    names = {sample_name(info) for info in infos}
    if len(names) != len(infos):
        raise RuntimeError(f'{split}: duplicate scenario IDs across the raw shards')
    existing = {entry.name for entry in os.scandir(samples) if entry.is_file()}
    if existing != names:
        raise RuntimeError(f'{split}: {len(names - existing)} missing and {len(existing - names)} unexpected sample files')
    write_pickle(index, infos)
    print(f'{split}: {count} shards, {len(infos)} scenarios. MTR index ready at {index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', required=True, choices=(*SPLITS, 'both'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--max-shards', type=int, help='Process up to this many unfinished shards for a trial')
    args = parser.parse_args()
    if args.workers < 1 or (args.max_shards is not None and args.max_shards < 1):
        parser.error('Workers and max-shards must be positive')

    # Hold the split lock across worker execution and publication of the index.
    import fcntl

    cpus = len(os.sched_getaffinity(0))
    if args.workers > cpus:
        parser.error(f'Requested {args.workers} workers but the job step can use only {cpus} logical CPUs')
    print(f'Preprocessing with {args.workers} CPU workers on {cpus} allowed logical CPUs', flush=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='', TF_NUM_INTEROP_THREADS='1',
                      TF_NUM_INTRAOP_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    args.output.mkdir(parents=True, exist_ok=True)
    splits = SPLITS if args.split == 'both' else (args.split,)
    for split in splits:
        with (args.output / f'.{split}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare_split(args.raw_root, args.output, split, args.workers, args.max_shards)


if __name__ == '__main__':
    main()
