#!/usr/bin/env python3
"""Summarize marked MTR steps from an Nsight Systems SQLite export."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3


def duration(ranges):
    total = end = 0
    for start, stop in sorted(ranges):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def within_steps(events, steps):
    return [(max(start, left), min(stop, right)) for start, stop in events
            for left, right in steps if start < right and stop > left]


def summarize_rank(db, tables, rank, pid, steps, phases):
    # Nsight serializes PID and TID in 24-bit fields of globalPid/globalTid.
    pid_field = '((globalPid >> 24) & 16777215)'
    kernels = db.execute(f'''
        SELECT k.start, k.end, k.deviceId, k.correlationId, COALESCE(s.value, '')
        FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.demangledName
        WHERE {pid_field} = ?
    ''', (pid,)).fetchall()
    stage = 'encoder' if rank % 2 == 0 else 'decoder'
    count = len(steps)
    scale = count * 1_000_000
    wall = duration(steps)
    print(f'Rank {rank} {stage}: {count} steps, {wall / scale:.1f} ms/step')
    if not kernels:
        print('  No CUDA kernel events for this process; activity and idle time unavailable')
    else:
        compute = within_steps([(start, end) for start, end, _, _, name in kernels if 'nccl' not in name.lower()], steps)
        nccl = within_steps([(start, end) for start, end, _, _, name in kernels if 'nccl' in name.lower()], steps)
        copies = []
        for table in ('CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET'):
            if table in tables:
                copies.extend(db.execute(f'SELECT start, end FROM {table} WHERE {pid_field} = ?', (pid,)))
        busy = duration(compute + nccl + within_steps(copies, steps))
        devices = sorted({device for _, _, device, _, _ in kernels})
        print(f'  Devices {devices}; compute kernels {duration(compute) / scale:.1f}, '
              f'NCCL kernels {duration(nccl) / scale:.1f}, no traced GPU activity {(wall - busy) / scale:.1f} ms/step')
    launch_times = {}
    if 'CUPTI_ACTIVITY_KIND_RUNTIME' in tables:
        launch_times.update(db.execute('''
            SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME
            WHERE ((globalTid >> 24) & 16777215) = ? ORDER BY start
        ''', (pid,)))
    phases.sort()
    phase_starts = [start for start, _, _ in phases]
    phase_host = defaultdict(list)
    phase_kernels = defaultdict(list)
    for start, end, name in phases:
        phase_host[name].append((start, end))
    for start, end, _, correlation, _ in kernels:
        launch = launch_times.get(correlation)
        if launch is not None:
            index = bisect_right(phase_starts, launch) - 1
            if index >= 0 and launch < phases[index][1]:
                phase_kernels[phases[index][2]].append((start, end))
    for name, ranges in sorted(phase_host.items()):
        gpu = duration(within_steps(phase_kernels[name], steps)) / scale
        projected = f'{gpu:7.1f}' if phase_kernels[name] else '      —'
        print(f'  {name:30} host {duration(within_steps(ranges, steps)) / scale:7.1f}  GPU {projected} ms/step')


def summarize(path):
    print(f'\n{path.name}')
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {'NVTX_EVENTS', 'StringIds', 'CUPTI_ACTIVITY_KIND_KERNEL'} <= tables:
            raise ValueError('The export is missing NVTX ranges or CUDA kernel events')
        steps = defaultdict(list)
        phases = defaultdict(list)
        for start, end, pid, name in db.execute('''
            SELECT n.start, n.end, ((n.globalTid >> 24) & 16777215), COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end > n.start AND COALESCE(n.text, s.value) LIKE 'mtr.%'
        '''):
            if name.startswith('mtr.step.rank.'):
                rank = int(name.split('.')[3])
                steps[(rank, pid)].append((start, end))
            else:
                phases[pid].append((start, end, name.removeprefix('mtr.')))
        if not steps:
            raise ValueError('The export contains no marked MTR steps')
        if len(steps) != 4 or any(len(windows) != 8 for windows in steps.values()):
            print('  Partial trace: expected four ranks with eight recorded steps each')
        for (rank, pid), windows in sorted(steps.items()):
            summarize_rank(db, tables, rank, pid, windows, phases[pid])
        if {'GPU_METRICS', 'TARGET_INFO_GPU_METRICS'} <= tables:
            start = min(left for windows in steps.values() for left, _ in windows)
            end = max(right for windows in steps.values() for _, right in windows)
            sampled = db.execute('''
                SELECT g.typeId, m.metricName, AVG(g.value), COUNT(*)
                FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS m USING (typeId, metricId)
                WHERE g.timestamp BETWEEN ? AND ?
                  AND (LOWER(m.metricName) LIKE '%tensor%active%' OR LOWER(m.metricName) LIKE 'sm% active')
                GROUP BY g.typeId, m.metricName ORDER BY g.typeId, m.metricName
            ''', (start, end)).fetchall()
        else:
            sampled = []
        for source, metric, average, count in sampled:
            print(f'  GPU counter source 0x{source:x}: {metric} averaged {average:.2f} ({count} samples)')
        if not sampled:
            print('  Tensor/SM active counter samples unavailable in this export')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports', nargs='+', type=Path)
    args = parser.parse_args()
    print('Host phases include calls and waits. GPU phases include kernels matched to launches.')
    print('Concurrent CUDA activity can overlap. These columns do not add up to step time.')
    for path in args.exports:
        try:
            summarize(path)
        except (ValueError, sqlite3.Error) as exc:
            parser.error(f'{path}: {exc}')


if __name__ == '__main__':
    main()
