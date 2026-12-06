#!/usr/bin/env python3
"""Train MTR with two NCCL pipeline stages per replica on Perlmutter."""

import argparse
import faulthandler
import hashlib
import json
import logging
import os
import socket
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from mtr_pipeline_distributed_parity import (
    build_stage, check_transport, clip_pipeline_gradients, run_fill_drain,
)
from mtr_pipeline_parity import STAGES, scenario_microbatch_ranges
from mtr.config import cfg, cfg_from_yaml_file
from mtr.datasets import build_dataloader
from mtr.datasets.training_batches import training_batches
from mtr.utils.benchmark import TrainingBenchmark
from mtr.utils.distributed import get_distributed_context
from mtr.utils.pipeline_profiling import region, set_enabled
from train import build_optimizer, build_scheduler


@dataclass(frozen=True)
class Topology:
    rank: int
    world_size: int
    pipeline_group: object = None
    replica_group: object = None

    @property
    def stage(self):
        return self.rank % len(STAGES)

    @property
    def replica(self):
        return self.rank // len(STAGES)

    @property
    def first_rank(self):
        return self.rank - self.stage

    @property
    def replicas(self):
        return self.world_size // len(STAGES)


def create_topology(rank, world_size):
    current = Topology(rank, world_size)
    if current.replicas == 1:
        return current

    # All ranks create both families of groups in the same order. Pipeline
    # peers are adjacent, and matching stages belong to one replica group.
    pipelines = [dist.new_group([first, first + 1]) for first in range(0, world_size, 2)]
    replicas = [dist.new_group(list(range(stage, world_size, 2))) for stage in range(len(STAGES))]
    return Topology(rank, world_size, pipelines[current.replica], replicas[current.stage])


def validate_placement(placements, local_world_size):
    if len(placements) % local_world_size or local_world_size % len(STAGES):
        raise ValueError('The launch must place whole two-stage pipelines on each node')
    hosts = []
    for first in range(0, len(placements), local_world_size):
        block = placements[first:first + local_world_size]
        hostnames, devices = zip(*block)
        if len(set(hostnames)) != 1 or list(devices) != list(range(local_world_size)):
            raise RuntimeError(f'Unexpected worker placement for ranks {first}–{first + local_world_size - 1}: {block}')
        hosts.append(hostnames[0])
    if len(set(hosts)) != len(hosts):
        raise RuntimeError(f'Expected a different host per torchrun agent, got {hosts}')
    return hosts


def check_replica_transport(topology, device):
    if topology.replicas == 1:
        return
    peers = range(topology.stage, topology.world_size, len(STAGES))
    expected = sum(rank + 1 for rank in peers)
    print(f'Rank {topology.rank}: checking NCCL all-reduce for {STAGES[topology.stage]} replicas', flush=True)
    for dtype in (torch.float32, torch.int32):
        value = torch.tensor(topology.rank + 1, dtype=dtype, device=device)
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=topology.replica_group)
        if value.item() != expected:
            raise RuntimeError(f'Unexpected replica reduction on rank {topology.rank}: {value.item()}')
    print(f'Rank {topology.rank}: NCCL replica all-reduce OK', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4, help='global scenarios per optimizer step')
    parser.add_argument('--microbatches', type=int, default=2)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument('--steps', type=int,
                          help='total optimizer steps using the fixed learning rate')
    duration.add_argument('--epochs', type=int,
                          help='total epochs using the config learning-rate schedule')
    parser.add_argument('--stop-after-step', type=int,
                        help='stop an epoch-based run at this absolute step, preserving its training schedule')
    parser.add_argument('--checkpoint-every-steps', type=int, default=0,
                        help='save at this step interval, in addition to epoch and segment boundaries')
    parser.add_argument('--log-every-steps', type=int, default=1)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='complete step directory from an earlier run')
    parser.add_argument('--benchmark-output', type=Path, help='write timing and memory statistics as JSON')
    parser.add_argument('--benchmark-warmup-steps', type=int, default=0)
    parser.add_argument('--benchmark-loop-only', action='store_true',
                        help='time the post-warmup loop without per-step benchmark synchronization')
    parser.add_argument('--skip-decoder-metrics', action='store_true',
                        help='skip decoder diagnostics that the pipeline does not report')
    parser.add_argument('--profile-nsys', action='store_true',
                        help='capture NVTX ranges in the post-warmup loop under the Nsight launcher')
    args = parser.parse_args()
    if not 1 <= args.microbatches <= args.batch_size:
        parser.error('--microbatches must be between 1 and --batch-size')
    duration_count = args.epochs if args.epochs is not None else args.steps
    if duration_count < 1 or args.seed < 0:
        parser.error('Training duration must be positive and --seed must be nonnegative')
    if args.stop_after_step is not None and (args.epochs is None or args.stop_after_step < 1):
        parser.error('--stop-after-step needs --epochs and a positive step number')
    if args.checkpoint_every_steps < 0 or args.log_every_steps < 1:
        parser.error('Checkpoint interval must be nonnegative and log interval must be positive')
    if args.benchmark_warmup_steps < 0:
        parser.error('--benchmark-warmup-steps must be nonnegative')
    if args.benchmark_loop_only and args.benchmark_output is None:
        parser.error('--benchmark-loop-only requires --benchmark-output')
    if args.profile_nsys and not args.benchmark_loop_only:
        parser.error('--profile-nsys requires --benchmark-loop-only')
    return args


def prepare_microbatches(dataset, indices, count):
    samples = [dataset[index] for index in indices]
    return [
        dataset.collate_batch([samples[index] for index in positions])
        for positions in scenario_microbatch_ranges(len(samples), count)
    ]


def segment_end_step(args, steps_per_epoch):
    if args.epochs is None:
        return args.steps
    total_steps = args.epochs * steps_per_epoch
    if args.stop_after_step is None:
        return total_steps
    if args.stop_after_step > total_steps:
        raise ValueError('--stop-after-step exceeds the configured epoch total')
    return args.stop_after_step


def checkpoint_spec(args, dataset_size, topology):
    config = {key: cfg[key] for key in ('MODEL', 'DATA_CONFIG', 'OPTIMIZATION')}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    spec = {
        'config_sha256': config_hash, 'dataset_size': dataset_size,
        'batch_size': args.batch_size, 'microbatches': args.microbatches, 'seed': args.seed,
    }
    if topology.replicas > 1:
        spec['pipeline_replicas'] = topology.replicas
    if args.epochs is not None:
        spec['target_epochs'] = args.epochs
    return spec


def checkpoint_filename(rank, world_size):
    stage = STAGES[rank % len(STAGES)]
    if world_size == len(STAGES):
        return f'{stage}.pt'
    return f'replica-{rank // len(STAGES)}-{stage}.pt'


def save_checkpoint(root, topology, device, completed_steps, spec, stage, optimizer, scheduler=None):
    root = root.resolve()
    dest = root / f'step-{completed_steps:06d}'
    staging = [None]
    if topology.rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(f'Checkpoint already exists: {dest}')
        staging[0] = tempfile.mkdtemp(prefix=f'.{dest.name}-', dir=root)
    dist.broadcast_object_list(staging, src=0)
    pending = Path(staging[0])
    state = {
        'version': 1, 'stage': STAGES[topology.stage], 'completed_steps': completed_steps, 'spec': spec,
        'model': stage.state_dict(), 'optimizer': optimizer.state_dict(),
        'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device),
    }
    if scheduler is not None:
        state['scheduler'] = scheduler.state_dict()
    torch.save(state, pending / checkpoint_filename(topology.rank, topology.world_size))
    dist.barrier(device_ids=[device.index])
    if topology.rank == 0:
        # Publish only after both ranks have closed their files, on the same filesystem.
        pending.rename(dest)
        print(f'Checkpoint saved: {dest}', flush=True)
    dist.barrier(device_ids=[device.index])


def load_checkpoint(path, topology, device, spec, stage, optimizer, scheduler=None):
    for rank in range(topology.world_size):
        if not (path / checkpoint_filename(rank, topology.world_size)).is_file():
            raise ValueError(f'Incomplete pipeline checkpoint: {path}')
    state = torch.load(path / checkpoint_filename(topology.rank, topology.world_size),
                       map_location='cpu', weights_only=True)
    if state['version'] != 1 or state['stage'] != STAGES[topology.stage] or state['spec'] != spec:
        raise ValueError(f'Checkpoint stage or training configuration does not match: {path}')
    completed_steps = state['completed_steps']
    counters = [None] * topology.world_size
    dist.all_gather_object(counters, completed_steps)
    if completed_steps < 1 or len(set(counters)) != 1:
        raise ValueError(f'Invalid checkpoint step counters: {counters}')
    stage.load_state_dict(state['model'], strict=True)
    if scheduler is not None:
        if 'scheduler' not in state:
            raise ValueError(f'Missing scheduler state in {path}')
        scheduler.load_state_dict(state['scheduler'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu_rng'])
    torch.cuda.set_rng_state(state['cuda_rng'], device=device)
    return completed_steps


def parameter_buckets(parameters, max_elements=8 * 1024 * 1024):
    bucket, elements = [], 0
    for parameter in parameters:
        if bucket and elements + parameter.numel() > max_elements:
            yield bucket
            bucket, elements = [], 0
        bucket.append(parameter)
        elements += parameter.numel()
    if bucket:
        yield bucket


def average_stage_gradients(parameters, topology, device):
    # All replicas participate even if some parameters did not receive a local gradient.
    present = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=device)
    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=topology.replica_group)
    used = [p for p, available in zip(parameters, present.tolist()) if available]
    for bucket in parameter_buckets(used):
        flat = torch.cat([
            (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in bucket
        ])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=topology.replica_group)
        flat.div_(topology.replicas)
        for parameter, gradient in zip(bucket, flat.split([p.numel() for p in bucket])):
            if parameter.grad is None:
                parameter.grad = gradient.reshape_as(parameter).clone()
            else:
                parameter.grad.copy_(gradient.reshape_as(parameter))


def verify_stage_replicas(parameters, topology, device):
    mismatch = torch.zeros((), dtype=torch.int32, device=device)
    for bucket in parameter_buckets(parameters):
        actual = torch.cat([p.detach().reshape(-1) for p in bucket])
        expected = actual.clone()
        dist.broadcast(expected, src=topology.stage, group=topology.replica_group)
        mismatch = torch.maximum(mismatch, (actual != expected).any().to(torch.int32))
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
    if mismatch.item():
        raise RuntimeError('Matching stage replicas disagree after optimizer updates')
    if topology.rank == 0:
        print('PASS: matching pipeline replica parameters are identical', flush=True)


def finish_benchmark(benchmark, args, topology, start_step, parameters, dataset_size, steps_per_epoch):
    result = benchmark.finish()
    counts = [None] * topology.world_size
    dist.all_gather_object(counts, sum(p.numel() for p in parameters))
    for gpu in result['gpu_memory_by_rank']:
        rank = gpu['global_rank']
        gpu['pipeline_stage'] = STAGES[rank % len(STAGES)]
        gpu['pipeline_replica'] = rank // len(STAGES)
        gpu['parameter_count'] = counts[rank]
    # The DP benchmark assumes one complete model on each GPU. In this job,
    # the same scenario batch goes through both stages of its replica.
    result.pop('batch_size_per_gpu')
    result.update(
        parallelism='pipeline_data_parallel',
        pipeline_stages=len(STAGES),
        pipeline_replicas=topology.replicas,
        microbatches_per_replica=args.microbatches,
        batch_size_per_replica=args.batch_size // topology.replicas,
        nominal_global_batch_size=args.batch_size,
        logical_parameter_count=sum(counts[:len(STAGES)]),
        dataset_scenario_count=dataset_size,
        steps_per_epoch=steps_per_epoch,
        start_step=start_step,
        target_steps=args.steps,
        training_wall_scope='loop only; excludes replica verification and final checkpoint',
        decoder_metrics_enabled=not args.skip_decoder_metrics,
        nsight_profiled=args.profile_nsys,
    )
    if args.benchmark_loop_only:
        measured_steps = args.steps - start_step - args.benchmark_warmup_steps
        measured_scenarios = measured_steps * args.batch_size
        result.update(
            measured_steps=measured_steps,
            measured_scenarios=measured_scenarios,
            average_loop_step_ms=1000 * result['training_wall_seconds'] / measured_steps,
            training_throughput_scenarios_per_second=measured_scenarios / result['training_wall_seconds'],
            training_wall_scope='post-warmup loop; excludes replica verification and final checkpoint',
        )
    return result


def train(args, topology, device):
    rank = topology.rank
    if args.batch_size % topology.replicas or args.batch_size // topology.replicas < args.microbatches:
        raise ValueError('Global batch size must divide across replicas with at least one scenario per microbatch')
    local_batch_size = args.batch_size // topology.replicas
    torch.set_num_threads(2)
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.DATA_CONFIG.DATA_ROOT = str(args.data_root.resolve())
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING)
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, batch_size=args.batch_size, dist=False, workers=0,
        logger=logging.getLogger('train_pipeline'), training=True,
    )
    steps_per_epoch = len(dataset) // args.batch_size
    if not steps_per_epoch:
        raise ValueError('The dataset must contain at least one complete logical batch')
    args.steps = segment_end_step(args, steps_per_epoch)
    if rank == 0:
        print(f'Training scenarios={len(dataset)}, steps_per_epoch={steps_per_epoch}, '
              f'partial_batch_dropped={len(dataset) % args.batch_size}, segment_end_step={args.steps}', flush=True)
    spec = checkpoint_spec(args, len(dataset), topology)
    peer_specs = [None] * topology.world_size
    dist.all_gather_object(peer_specs, spec)
    if any(peer_spec != spec for peer_spec in peer_specs):
        raise ValueError('Pipeline ranks have different training configurations')

    stage = build_stage(topology.stage, device, args.seed,
                        first_rank=topology.first_rank, group=topology.pipeline_group)
    if topology.replicas > 1:
        torch.cuda.manual_seed(args.seed + rank)
    parameters = list(stage.parameters())
    optimizer = build_optimizer(stage, cfg.OPTIMIZATION)
    scheduler = None
    if args.epochs is not None:
        scheduler = build_scheduler(optimizer, range(steps_per_epoch), cfg.OPTIMIZATION,
                                    total_epochs=args.epochs, total_iters_each_epoch=steps_per_epoch,
                                    last_epoch=-1)
    start_step = 0
    if args.resume:
        start_step = load_checkpoint(args.resume, topology, device, spec, stage, optimizer, scheduler)
        if rank == 0:
            print(f'Resumed checkpoint at step {start_step}, lr={optimizer.param_groups[0]["lr"]:.6g}', flush=True)
    if args.steps <= start_step:
        raise ValueError(f'Segment end must exceed the checkpoint step ({start_step})')
    print(f'Rank {rank}: replica={topology.replica}, stage={STAGES[topology.stage]}, '
          f'local_batch_size={local_batch_size}', flush=True)

    benchmark = None
    measure_steps = args.benchmark_output is not None and not args.benchmark_loop_only
    first_measured_step = start_step + args.benchmark_warmup_steps + 1
    batch_preparation_seconds = 0.0
    trace_node = args.profile_nsys and os.environ.get('MTR_NSYS_NODE') == '1'
    trace_controller = trace_node and int(os.environ['LOCAL_RANK']) == 0
    if args.profile_nsys and rank == 0:
        print(f'Profile precision: CUDA matmul TF32={torch.backends.cuda.matmul.allow_tf32}, '
              f'cuDNN TF32={torch.backends.cudnn.allow_tf32}, '
              f'matmul precision={torch.get_float32_matmul_precision()}, '
              f'decoder metrics={not args.skip_decoder_metrics}', flush=True)
    if args.benchmark_output is not None:
        if args.benchmark_warmup_steps >= args.steps - start_step:
            raise ValueError('The benchmark needs at least one post-warmup step')
        benchmark = TrainingBenchmark(get_distributed_context(), local_batch_size,
                                      warmup_steps=args.benchmark_warmup_steps,
                                      start_epoch=start_step // steps_per_epoch, target_epochs=args.epochs)
        if measure_steps:
            dist.barrier(device_ids=[device.index])
            benchmark.start()

    for step, epoch, indices in training_batches(len(dataset), args.batch_size, args.seed, start_step, args.steps):
        time_batch_preparation = args.benchmark_loop_only and step >= first_measured_step
        if args.benchmark_loop_only and step == first_measured_step:
            dist.barrier(device_ids=[device.index])
            if args.profile_nsys:
                if trace_controller:
                    torch.cuda.profiler.start()
                dist.barrier(device_ids=[device.index])
                set_enabled(trace_node)
            benchmark.start()
        with region(f'step.rank.{rank}.{step}'):
            start = topology.replica * local_batch_size
            local_indices = indices[start:start + local_batch_size]
            if time_batch_preparation:
                batch_start = time.perf_counter()
            with region('batch.prepare'):
                microbatches = prepare_microbatches(dataset, local_indices, args.microbatches)
            if time_batch_preparation:
                batch_preparation_seconds += time.perf_counter() - batch_start
            with region('pipeline.batch_signature'):
                signatures = [None, None]
                signature = [batch['input_dict']['scenario_id'].tolist() for batch in microbatches]
                dist.all_gather_object(signatures, signature, group=topology.pipeline_group)
                if signatures[0] != signatures[1]:
                    raise RuntimeError(f'Pipeline ranks loaded different scenarios at step {step}')

            if measure_steps:
                benchmark.start_step()
            optimizer.zero_grad(set_to_none=True)
            trace = benchmark is None and args.epochs is None
            lr = optimizer.param_groups[0]['lr']
            loss = run_fill_drain(topology.stage, stage, device, microbatches,
                                  first_rank=topology.first_rank, group=topology.pipeline_group,
                                  trace=trace, collect_decoder_metrics=not args.skip_decoder_metrics)
            with region('pipeline.loss_sync'):
                if topology.replicas > 1 and topology.stage == 1:
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM, group=topology.replica_group)
                    loss.div_(topology.replicas)
                dist.broadcast(loss, src=topology.first_rank + 1, group=topology.pipeline_group)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite pipeline loss at step {step}')
            if topology.replicas > 1:
                with region('replicas.gradient_sync'):
                    average_stage_gradients(parameters, topology, device)
            with region('pipeline.gradient_clip'):
                norm = clip_pipeline_gradients([p.grad for p in parameters if p.grad is not None],
                                               group=topology.pipeline_group)
            with region('optimizer.step'):
                optimizer.step()
            if measure_steps:
                # Count each replica's scenarios once, but time all physical ranks.
                benchmark.end_step(local_batch_size if topology.stage == 0 else 0, loss.item())
            if scheduler is not None:
                scheduler.step()
            if rank == 0 and (step == start_step + 1 or step == args.steps or step % args.log_every_steps == 0):
                batch_info = ''
                if args.epochs is None:
                    replica_batches = [indices[i:i + local_batch_size] for i in range(0, len(indices), local_batch_size)]
                    batch_info = f', replica_indices={replica_batches}'
                print(f'Step {step}/{args.steps}: epoch={epoch}{batch_info}, '
                      f'loss={loss.item():.6f}, gradient_norm={norm.item():.6f}, lr={lr:.6g}', flush=True)
        at_epoch_end = args.epochs is not None and step % steps_per_epoch == 0
        at_interval = args.checkpoint_every_steps and step % args.checkpoint_every_steps == 0
        if step < args.steps and (at_epoch_end or at_interval):
            save_checkpoint(args.checkpoint_dir, topology, device, step, spec, stage, optimizer, scheduler)

    result = None
    if benchmark is not None:
        result = finish_benchmark(benchmark, args, topology, start_step, parameters, len(dataset), steps_per_epoch)
    if args.profile_nsys:
        set_enabled(False)
        dist.barrier(device_ids=[device.index])
        if trace_controller:
            torch.cuda.profiler.stop()
    if args.benchmark_loop_only:
        preparation_by_rank = [None] * topology.world_size
        dist.all_gather_object(preparation_by_rank, 1000 * batch_preparation_seconds / result['measured_steps'])
        for gpu in result['gpu_memory_by_rank']:
            gpu['average_batch_preparation_ms'] = preparation_by_rank[gpu['global_rank']]
    if topology.replicas > 1:
        verify_stage_replicas(parameters, topology, device)
    checkpoint_start = time.perf_counter()
    save_checkpoint(args.checkpoint_dir, topology, device, args.steps, spec, stage, optimizer, scheduler)
    if rank == 0:
        if result is not None:
            result['final_checkpoint_wall_seconds'] = time.perf_counter() - checkpoint_start
            TrainingBenchmark.save_json(result, args.benchmark_output)
            print(f'Benchmark saved: {args.benchmark_output}', flush=True)
        print(f'PASS: pipeline training, completed_steps={args.steps}, resumed_from={start_step}, '
              f'pipeline_replicas={topology.replicas}', flush=True)


def main():
    faulthandler.enable()
    args = parse_args()
    world_size = int(os.environ.get('WORLD_SIZE', '0'))
    local_world_size = int(os.environ.get('LOCAL_WORLD_SIZE', '0'))
    if (world_size, local_world_size) not in ((2, 2), (4, 4), (8, 4), (16, 4)):
        raise RuntimeError('Launch with 2 or 4 workers on one node, or 4 workers per node on two or four nodes')
    if torch.cuda.device_count() < local_world_size:
        raise RuntimeError(f'Pipeline training needs {local_world_size} visible CUDA GPUs per node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    if world_size == len(STAGES):
        dist.init_process_group('nccl', device_id=device)
    else:
        # In PyTorch 2.6 a bound device enables ncclCommSplit for subgroups.
        # Initialize the replica and pipeline communicators independently.
        dist.init_process_group('nccl')
    try:
        topology = create_topology(dist.get_rank(), world_size)
        placements = [None] * world_size
        dist.all_gather_object(placements, (socket.gethostname(), device.index))
        hosts = validate_placement(placements, local_world_size)
        if topology.rank == 0:
            print(f'Pipeline placement: nodes={len(hosts)}, gpus={world_size}, '
                  f'pipeline_replicas={topology.replicas}, hosts={hosts}', flush=True)
        check_transport(topology.stage, device, first_rank=topology.first_rank, group=topology.pipeline_group)
        check_replica_transport(topology, device)
        train(args, topology, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
