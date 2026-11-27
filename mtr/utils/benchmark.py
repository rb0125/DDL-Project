"""Measurements for the existing one-process-per-GPU training baseline."""

import json
import os
import socket
import time
from pathlib import Path

import torch
import torch.distributed as dist


class TrainingBenchmark:
    """Collect step timings and scenario throughput across a pure-DP job.

    All ranks must call the collective methods in the same order. Step timing
    includes only the work between start_step and end_step; wall time includes
    everything between start and finish, including warmup and evaluation.
    """

    def __init__(self, context, batch_size_per_replica, warmup_steps=0, start_epoch=0, target_epochs=None):
        if warmup_steps < 0 or batch_size_per_replica < 1:
            raise ValueError('Warmup must be nonnegative and batch size positive')
        self.context = context
        self.batch_size = batch_size_per_replica
        self.warmup_steps = warmup_steps
        self.start_epoch = start_epoch
        self.target_epochs = target_epochs
        self.steps = 0
        self.measured_steps = 0
        self.measured_seconds = 0.0
        self.measured_scenarios = 0
        self.loss_sum = 0.0
        self.loss_count = 0
        self.wall_start = None
        self.step_start = None

    def _reduce(self, values, operation):
        tensor = torch.tensor(values, dtype=torch.float64, device=torch.cuda.current_device())
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tensor, op=operation, group=self.context.dp_group)
        return tensor.tolist()

    def start(self):
        """Start wall time and reset GPU peak-memory statistics."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.wall_start = time.perf_counter()

    def start_step(self):
        # Synchronizing before and after the step includes queued GPU work.
        torch.cuda.synchronize()
        self.step_start = time.perf_counter()

    def end_step(self, scenarios, loss):
        """Record a step; scenarios counts input dataset items on this rank.

        Loss is the arithmetic mean of rank-local loss values, not a
        target-weighted mean: MTR scenarios can contain different target counts.
        """
        if self.step_start is None:
            raise RuntimeError('start_step must be called before end_step')
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.step_start
        self.step_start = None
        self.steps += 1
        if self.steps <= self.warmup_steps:
            return

        # Each synchronous step is limited by its slowest data-parallel rank.
        slowest = self._reduce([elapsed], dist.ReduceOp.MAX)[0]
        totals = self._reduce([scenarios, float(loss)], dist.ReduceOp.SUM)
        self.measured_steps += 1
        self.measured_seconds += slowest
        self.measured_scenarios += int(totals[0])
        self.loss_sum += totals[1]
        self.loss_count += self.context.dp_world_size

    def finish(self, validation_metrics=None):
        """Collect all ranks' memory and return a JSON-compatible result."""
        if self.wall_start is None:
            raise RuntimeError('start must be called before finish')
        torch.cuda.synchronize()
        wall_seconds = time.perf_counter() - self.wall_start
        # Wall time is determined by the last rank to finish.
        wall_seconds = self._reduce([wall_seconds], dist.ReduceOp.MAX)[0]
        memory = {
            'global_rank': self.context.global_rank,
            'hostname': socket.gethostname(),
            'allocated_bytes': torch.cuda.max_memory_allocated(),
            'reserved_bytes': torch.cuda.max_memory_reserved(),
        }
        if dist.is_available() and dist.is_initialized():
            memory_by_rank = [None] * self.context.dp_world_size
            dist.all_gather_object(memory_by_rank, memory, group=self.context.dp_group)
        else:
            memory_by_rank = [memory]
        return {
            'gpu_count': self.context.dp_world_size,
            'node_count': len({item['hostname'] for item in memory_by_rank}),
            'start_epoch': self.start_epoch,
            'target_epochs': self.target_epochs,
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'batch_size_per_gpu': self.batch_size,
            'nominal_global_batch_size': self.batch_size * self.context.dp_world_size,
            'warmup_steps': self.warmup_steps,
            'measured_steps': self.measured_steps,
            'average_optimizer_step_ms': (
                1000 * self.measured_seconds / self.measured_steps if self.measured_steps else None
            ),
            'training_wall_seconds': wall_seconds,
            'measured_scenarios': self.measured_scenarios,
            'training_throughput_scenarios_per_second': (
                self.measured_scenarios / self.measured_seconds if self.measured_seconds else None
            ),
            'mean_rank_local_training_loss': (
                self.loss_sum / self.loss_count if self.loss_count else None
            ),
            'gpu_memory_by_rank': memory_by_rank,
            'validation_metrics': validation_metrics or {},
        }

    @staticmethod
    def save_json(result, filename):
        """Write results on the designated writer rank only."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
