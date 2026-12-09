"""Plan or submit one budgeted 16-GPU production allocation at a time."""

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path
import re
import shlex
import subprocess

from pp_budget import (
    NODES, OVERHEAD_RESERVE, VALIDATION_RESERVE,
    PRODUCTION_BATCH_SIZE, PRODUCTION_DATASET_SIZES, PRODUCTION_EPOCHS,
    PRODUCTION_SAMPLE_INTERVALS, charge, production_dataset_size, wall_minutes,
)
from pp_checkpoints import check_files, checkpoint_step, latest_checkpoint


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'tools/cfgs/waymo/mtr_24e24d_full.yaml'
LAUNCHER = ROOT / 'tools/scripts/slurm_train_pipeline_16gpu.sh'
TERMINAL = {'BOOT_FAIL', 'CANCELLED', 'COMPLETED', 'DEADLINE', 'FAILED',
            'NODE_FAIL', 'OUT_OF_MEMORY', 'PREEMPTED', 'REVOKED', 'TIMEOUT'}


def past_charge(job_id):
    output = subprocess.check_output(
        ['sacct', '-X', '-n', '-P', '-j', job_id, '-o', 'JobIDRaw,State%40,ElapsedRaw,AllocNodes,QOS,Start'],
        text=True,
    )
    records = [line.split('|') for line in output.splitlines() if line.split('|')[0] == job_id]
    if len(records) != 1:
        raise ValueError(f'Expected one accounting record for {job_id}; wait for Slurm accounting')
    _, state, elapsed, nodes, qos, start = records[0]
    if state.split()[0] not in TERMINAL:
        raise ValueError(f'Job {job_id} is still active ({state}); wait before submitting again')
    if start in ('Unknown', 'None', ''):
        return 0.0
    nodes = int(nodes)
    if nodes == 0 and int(elapsed) == 0:
        return 0.0
    if nodes != NODES:
        raise ValueError(f'Unexpected node count in job {job_id} accounting: {nodes}')
    return charge(int(elapsed), qos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--account', default='m4431_g')
    parser.add_argument('--qos', choices=('preempt', 'regular'), default='preempt')
    parser.add_argument('--data-percent', type=int, choices=PRODUCTION_DATASET_SIZES, default=100,
                        help='expected production cohort, selected by the processed data root')
    parser.add_argument('--sample-interval', type=int, choices=PRODUCTION_SAMPLE_INTERVALS, default=1,
                        help='set 5 with --data-percent 20 and the full data root to match TP')
    parser.add_argument('--available-node-hours', type=float, required=True,
                        help='current charged GPU node-hour balance from Iris')
    parser.add_argument('--max-hours', type=int, choices=range(2, 49), metavar='2-48',
                        help='optional walltime cap below the budget limit')
    parser.add_argument('--validation-reserve', type=float, default=VALIDATION_RESERVE)
    parser.add_argument('--overhead-reserve', type=float, default=OVERHEAD_RESERVE)
    parser.add_argument('--tf32', choices=('auto', 'on', 'off'), default='auto',
                        help='auto checks two batches against FP32 repeatability before enabling TF32')
    parser.add_argument('--bootstrap', type=Path, help='initial compatible PP pilot checkpoint')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--slurm-test', action='store_true',
                        help='run Slurm --test-only without reserving or releasing an allocation')
    args = parser.parse_args()
    if args.slurm_test:
        args.dry_run = True

    try:
        plan(args)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


def plan(args):
    dataset_size = production_dataset_size(args.data_percent, args.sample_interval)
    for value in (args.available_node_hours, args.validation_reserve, args.overhead_reserve):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Balance and reserves must be finite and nonnegative')
    data = args.data_root.resolve(strict=True)
    root = args.run_dir.resolve()
    bootstrap = str(args.bootstrap.resolve(strict=True)) if args.bootstrap else None
    if bootstrap:
        check_files(Path(bootstrap), 16)
    for split in ('training', 'val'):
        if (data / f'processed_scenarios_{split}_infos.pkl').stat().st_size <= 0:
            raise ValueError(f'Empty {split} scenario index')
    for split in ('training', 'validation'):
        if not (data / f'processed_scenarios_{split}').is_dir():
            raise ValueError(f'Missing processed {split} scenario directory under {data}')
    if (ROOT / 'data/waymo/cluster_64_center_dict.pkl').stat().st_size <= 0:
        raise ValueError('Empty MTR intention points file')
    identity = {'data': str(data), 'precision': args.tf32,
                'bootstrap': bootstrap, 'account': args.account}
    if args.sample_interval != 1:
        identity['sample_interval'] = args.sample_interval
    ledger_path = root / 'jobs.json'
    with (nullcontext() if args.dry_run else submission_lock(root)):
        ledger = (json.loads(ledger_path.read_text()) if ledger_path.exists()
                  else {'identity': identity, 'initial_balance': args.available_node_hours, 'jobs': []})
        if ledger['identity'] != identity:
            raise ValueError('Use the original dataset, sample interval, account, precision and bootstrap')
        used = sum(past_charge(job) for job in ledger['jobs'])
        balance = min(args.available_node_hours, ledger['initial_balance'] - used)
        reserves = args.validation_reserve + args.overhead_reserve
        checkpoints = root / 'checkpoints'
        latest = latest_checkpoint(checkpoints, 16)
        total_steps = PRODUCTION_EPOCHS * (dataset_size // PRODUCTION_BATCH_SIZE)
        if latest and checkpoint_step(latest) >= total_steps:
            print(f'20 epoch target reached in {latest}')
            return
        minutes = wall_minutes(balance - reserves, args.qos)
        if args.max_hours is not None:
            minutes = min(minutes, args.max_hours * 60)
        end = f'{minutes // 60:02d}:{minutes % 60:02d}:00'
        command = [
            'sbatch', '--export=ALL,MTR_PP_PRODUCTION=1', '--hold', '--parsable',
            '--account', args.account, f'--qos={args.qos}', '--constraint=gpu&hbm80g',
            '--no-requeue', '--time', end, '--open-mode=append',
            f'--output={root / "train-%j.log"}', f'--chdir={ROOT}', str(LAUNCHER), str(CONFIG),
            '--data-root', str(data), '--epochs', str(PRODUCTION_EPOCHS),
            '--batch-size', str(PRODUCTION_BATCH_SIZE),
            '--data-percent', str(args.data_percent),
            '--sample-interval', str(args.sample_interval),
            '--microbatches', '2', '--checkpoint-dir', str(checkpoints), '--auto-resume',
            '--checkpoint-every-steps', '250', '--log-every-steps', '25',
            '--matmul-tf32', args.tf32,
        ]
        if bootstrap:
            command += ['--resume', bootstrap]
        print(f'Already charged {used:.2f}; available {balance:.2f}; reserved {reserves:.2f} node-hours')
        if args.qos == 'preempt':
            print(f'A preempt restart requires at least {charge(0):.2f} charged node-hours after reserves.')
        print(f'This {args.qos} allocation is capped at {end} '
              f'or {charge(minutes * 60, args.qos):.2f} charged node-hours')
        print(f'Resume checkpoint: {latest or bootstrap or "fresh run"}')
        print(shlex.join(command))
        if args.slurm_test:
            subprocess.run(['sbatch', '--test-only', *(
                word for word in command[1:] if word not in ('--hold', '--parsable')
            )], check=True)
        if args.dry_run:
            return
        job = subprocess.check_output(command, text=True).strip().split(';')[0]
        if not re.fullmatch(r'\d+', job):
            raise ValueError(f'Unexpected held Slurm job ID: {job}')
        ledger['jobs'].append(job)
        pending = ledger_path.with_suffix('.tmp')
        pending.write_text(json.dumps(ledger, indent=2) + '\n')
        pending.replace(ledger_path)
        subprocess.run(['scontrol', 'release', job], check=True)
        print(f'Submitted production job {job}', flush=True)


def submission_lock(root):
    from contextlib import contextmanager
    import fcntl

    @contextmanager
    def locked():
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'submit.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    return locked()


if __name__ == '__main__':
    main()
