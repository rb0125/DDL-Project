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
from math import ceil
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
from mtr.utils.pipeline_profiling import region, set_backend
from pp_budget import (
    PRODUCTION_BATCH_SIZE, PRODUCTION_DATASET_SIZES, PRODUCTION_EPOCHS,
    PRODUCTION_SAMPLE_INTERVALS, production_dataset_size,
)
from pp_checkpoints import (
    check_files, check_state, checkpoint_filename, latest_checkpoint, qualification_record,
)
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
    parser.add_argument('--auto-resume', action='store_true',
                        help='use the latest complete checkpoint in --checkpoint-dir before --resume')
    parser.add_argument('--production-deadline', type=int,
                        help='Unix timestamp by which to finish training and begin the final checkpoint')
    parser.add_argument('--data-percent', type=int, choices=PRODUCTION_DATASET_SIZES, default=100,
                        help='expected production cohort, selected by the processed data root')
    parser.add_argument('--sample-interval', type=int, choices=PRODUCTION_SAMPLE_INTERVALS,
                        help='override the YAML training sample interval')
    parser.add_argument('--benchmark-output', type=Path, help='write timing and memory statistics as JSON')
    parser.add_argument('--benchmark-warmup-steps', type=int, default=0)
    parser.add_argument('--benchmark-loop-only', action='store_true',
                        help='time the post-warmup loop without per-step benchmark synchronization')
    parser.add_argument('--skip-decoder-metrics', action='store_true',
                        help='skip decoder diagnostics that the pipeline does not report')
    profiling = parser.add_mutually_exclusive_group()
    profiling.add_argument('--profile-nsys', action='store_true',
                           help='capture NVTX ranges in the post-warmup loop under the Nsight launcher')
    profiling.add_argument('--torch-profile-dir', type=Path,
                           help='write post-warmup CPU/CUDA traces for the first pipeline pair on each of two nodes')
    parser.add_argument('--matmul-tf32', choices=('on', 'off', 'auto'),
                        help='override CUDA matmul TF32 while retaining the cuDNN precision settings')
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
    if args.torch_profile_dir is not None and not args.benchmark_loop_only:
        parser.error('--torch-profile-dir requires --benchmark-loop-only')
    if args.production_deadline is not None:
        if args.epochs is None or args.benchmark_output is not None or args.matmul_tf32 is None:
            parser.error('Production requires --epochs and explicit --matmul-tf32, without a benchmark')
    elif args.matmul_tf32 == 'auto':
        parser.error('Automatic TF32 qualification is available only in production mode')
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


def save_checkpoint(root, topology, device, completed_steps, spec, stage, optimizer, scheduler=None,
                    precision=None):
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
    if precision is not None:
        state['matmul_tf32'] = precision
    torch.save(state, pending / checkpoint_filename(topology.rank, topology.world_size))
    dist.barrier(device_ids=[device.index])
    if topology.rank == 0:
        # Publish only after every rank has closed its shard.
        files = {checkpoint_filename(rank, topology.world_size)
                 for rank in range(topology.world_size)}
        manifest = {'step': completed_steps, 'files': {
            name: (pending / name).stat().st_size for name in sorted(files)
        }}
        (pending / 'manifest.json').write_text(json.dumps(manifest))
        pending.rename(dest)
        print(f'Checkpoint saved: {dest}', flush=True)
    dist.barrier(device_ids=[device.index])


def load_checkpoint(path, topology, device, spec, stage, optimizer, scheduler=None, precision=None):
    error = None
    try:
        completed_steps = check_files(path, topology.world_size)
        state = torch.load(path / checkpoint_filename(topology.rank, topology.world_size),
                           map_location='cpu', weights_only=True)
        check_state(state, path, topology.rank, topology.world_size, spec)
        saved_precision = state.get('matmul_tf32')
        if saved_precision not in (None, 'on', 'off'):
            raise ValueError('Invalid checkpoint CUDA matmul precision')
        if precision in ('on', 'off') and (saved_precision or 'off') != precision:
            raise ValueError('Checkpoint and production CUDA matmul precision differ')
        stage.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'], device=device)
    except Exception as exc:
        error = f'rank {topology.rank}: {exc}'
    statuses = [None] * topology.world_size
    dist.all_gather_object(statuses, (error, None if error else saved_precision))
    if any(message for message, _ in statuses):
        details = '\n'.join(message for message, _ in statuses if message)
        raise RuntimeError(f'Checkpoint restoration failed: {path}\n{details}')
    if len({mode for _, mode in statuses}) != 1:
        raise ValueError('Checkpoint ranks disagree on CUDA matmul precision')
    return completed_steps, saved_precision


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
        torch_profiled=args.torch_profile_dir is not None,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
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


def backward_step(stage, microbatches, parameters, topology, device, *, trace=False, metrics=True):
    loss = run_fill_drain(topology.stage, stage, device, microbatches,
                          first_rank=topology.first_rank, group=topology.pipeline_group,
                          trace=trace, collect_decoder_metrics=metrics)
    with region('pipeline.loss_sync'):
        if topology.replicas > 1 and topology.stage == 1:
            dist.all_reduce(loss, op=dist.ReduceOp.SUM, group=topology.replica_group)
            loss.div_(topology.replicas)
        dist.broadcast(loss, src=topology.first_rank + 1, group=topology.pipeline_group)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite pipeline loss')
    if topology.replicas > 1:
        with region('replicas.gradient_sync'):
            average_stage_gradients(parameters, topology, device)
    with region('pipeline.gradient_clip'):
        norm = clip_pipeline_gradients([p.grad for p in parameters if p.grad is not None],
                                       group=topology.pipeline_group)
    return loss, norm


def qualification_errors(candidate, reference):
    loss, norm, sample = candidate
    base_loss, base_norm, base_sample = reference
    return (
        abs(loss - base_loss) / max(abs(base_loss), 1e-12),
        abs(norm - base_norm) / max(abs(base_norm), 1e-12),
        ((sample - base_sample).norm() / base_sample.norm().clamp_min(1e-12)).item(),
    )


def sample_clipped_gradients(parameters):
    samples = []
    for parameter in parameters:
        stride = max(1, ceil(parameter.numel() / 32))
        gradient = parameter.grad
        samples.append(gradient.detach().reshape(-1)[::stride] if gradient is not None
                       else parameter.new_zeros(ceil(parameter.numel() / stride)))
    return torch.cat(samples)


def qualify_tf32(stage, dataset, parameters, optimizer, args, topology, device, start_step):
    # Repeat two upcoming training batches, with no optimizer or scheduler updates.
    # Restore the mutable model buffers and RNG before every pass and before training.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    buffers = [(value, value.detach().clone()) for value in stage.buffers()]
    local_size = args.batch_size // topology.replicas
    offset = topology.replica * local_size

    def restore():
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
        with torch.no_grad():
            for value, initial in buffers:
                value.copy_(initial)

    failed = torch.zeros((), dtype=torch.int32, device=device)
    try:
        batches = training_batches(len(dataset), args.batch_size, args.seed, start_step, start_step + 2)
        for step, _, indices in batches:
            runs = []
            for tf32 in (False, False, True):
                restore()
                torch.backends.cuda.matmul.allow_tf32 = tf32
                microbatches = prepare_microbatches(dataset, indices[offset:offset + local_size],
                                                    args.microbatches)
                loss, norm = backward_step(stage, microbatches, parameters, topology, device)
                # Bound extra memory by sampling up to 32 post-clip coordinates per tensor.
                runs.append((loss.item(), norm.item(), sample_clipped_gradients(parameters)))
            repeat = qualification_errors(runs[1], runs[0])
            candidate = qualification_errors(runs[2], runs[0])
            limits = tuple(max(floor, 3 * control)
                           for floor, control in zip((0.01, 0.10, 0.05), repeat))
            if any(not error <= limit for error, limit in zip(candidate, limits)):
                failed.fill_(1)
            if topology.rank < len(STAGES):
                print(f'TF32 check step={step} {STAGES[topology.stage]} '
                      f'FP32 norm={runs[0][1]:.6g} repeat={runs[1][1]:.6g} TF32 norm={runs[2][1]:.6g} '
                      f'relative errors (loss, norm, post-clip sample): '
                      f'FP32 repeat={repeat} TF32={candidate} limits={limits}', flush=True)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        return 'off' if failed.item() else 'on'
    finally:
        restore()


def production_precision(stage, dataset, parameters, optimizer, args, topology, device,
                         start_step, spec, saved_precision):
    status = [None, None]
    if topology.rank == 0:
        try:
            status[0] = qualification_record(args.checkpoint_dir, spec, saved_precision)
        except (OSError, ValueError) as exc:
            status[1] = str(exc)
    dist.broadcast_object_list(status, src=0)
    if status[1]:
        raise RuntimeError(status[1])
    if status[0] is not None:
        return status[0]
    precision = qualify_tf32(stage, dataset, parameters, optimizer, args, topology, device, start_step)
    if topology.rank == 0:
        try:
            qualification_record(args.checkpoint_dir, spec, precision)
        except (OSError, ValueError) as exc:
            status[1] = str(exc)
    dist.broadcast_object_list(status, src=0)
    if status[1]:
        raise RuntimeError(status[1])
    return precision


def train(args, topology, device):
    rank = topology.rank
    if args.batch_size % topology.replicas or args.batch_size // topology.replicas < args.microbatches:
        raise ValueError('Global batch size must divide across replicas with at least one scenario per microbatch')
    local_batch_size = args.batch_size // topology.replicas
    torch.set_num_threads(2)
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.DATA_CONFIG.DATA_ROOT = str(args.data_root.resolve())
    if args.sample_interval is not None:
        cfg.DATA_CONFIG.SAMPLE_INTERVAL.train = args.sample_interval
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING)
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, batch_size=args.batch_size, dist=False, workers=0,
        logger=logging.getLogger('train_pipeline'), training=True,
    )
    if args.production_deadline is not None:
        actual = (topology.world_size, len(dataset), args.batch_size, args.microbatches, args.epochs,
                  cfg.MODEL.CONTEXT_ENCODER.NUM_ATTN_LAYERS, cfg.MODEL.MOTION_DECODER.NUM_DECODER_LAYERS)
        sample_interval = args.sample_interval or 1
        expected = (16, production_dataset_size(args.data_percent, sample_interval),
                    PRODUCTION_BATCH_SIZE, 2, PRODUCTION_EPOCHS, 24, 24)
        if actual != expected or cfg.DATA_CONFIG.SAMPLE_INTERVAL.train != sample_interval:
            raise ValueError(f'Production workload mismatch: expected {expected}, got {actual}')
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
    if args.auto_resume:
        selected = [None, None]
        if rank == 0:
            try:
                selected[0] = latest_checkpoint(args.checkpoint_dir, topology.world_size) or args.resume
            except (OSError, ValueError) as exc:
                selected[1] = str(exc)
        dist.broadcast_object_list(selected, src=0)
        args.resume, resume_error = selected
        if resume_error:
            raise RuntimeError(resume_error)
    precision = args.matmul_tf32 if args.production_deadline is not None else None
    saved_precision = None
    if args.resume:
        start_step, saved_precision = load_checkpoint(
            args.resume, topology, device, spec, stage, optimizer, scheduler, precision,
        )
        if rank == 0:
            print(f'Resumed checkpoint at step {start_step}, lr={optimizer.param_groups[0]["lr"]:.6g}', flush=True)
    if args.steps <= start_step:
        raise ValueError(f'Segment end must exceed the checkpoint step ({start_step})')
    if precision == 'auto':
        precision = production_precision(
            stage, dataset, parameters, optimizer, args, topology, device, start_step, spec, saved_precision,
        )
        if rank == 0:
            print(f'Production CUDA matmul TF32: {precision}', flush=True)
    if precision is not None:
        torch.backends.cuda.matmul.allow_tf32 = precision == 'on'
    print(f'Rank {rank}: replica={topology.replica}, stage={STAGES[topology.stage]}, '
          f'local_batch_size={local_batch_size}', flush=True)

    benchmark = None
    measure_steps = args.benchmark_output is not None and not args.benchmark_loop_only
    first_measured_step = start_step + args.benchmark_warmup_steps + 1
    batch_preparation_seconds = 0.0
    trace_node = args.profile_nsys and os.environ.get('MTR_NSYS_NODE') == '1'
    trace_controller = trace_node and int(os.environ['LOCAL_RANK']) == 0
    torch_profile = None
    if args.torch_profile_dir is not None and rank in (0, 1, 4, 5):
        torch_profile = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        )
    if rank == 0 and (args.profile_nsys or args.torch_profile_dir is not None or args.matmul_tf32 is not None):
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

    window_start = time.monotonic()
    for step, epoch, indices in training_batches(len(dataset), args.batch_size, args.seed, start_step, args.steps):
        segment_progress = step - start_step
        throughput_due = args.production_deadline is not None and segment_progress % 250 == 0
        time_batch_preparation = args.benchmark_loop_only and step >= first_measured_step
        if args.benchmark_loop_only and step == first_measured_step:
            dist.barrier(device_ids=[device.index])
            if args.profile_nsys:
                if trace_controller:
                    torch.cuda.profiler.start()
                dist.barrier(device_ids=[device.index])
                set_backend('nsys' if trace_node else None)
            if args.torch_profile_dir is not None:
                if torch_profile is not None:
                    torch_profile.start()
                    set_backend('torch')
                dist.barrier(device_ids=[device.index])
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
            loss, norm = backward_step(
                stage, microbatches, parameters, topology, device,
                trace=trace, metrics=not args.skip_decoder_metrics,
            )
            with region('optimizer.step'):
                optimizer.step()
            if measure_steps:
                # Count each replica's scenarios once, but time all physical ranks.
                benchmark.end_step(local_batch_size if topology.stage == 0 else 0, loss.item())
            if scheduler is not None:
                scheduler.step()
            if rank == 0 and (step == start_step + 1 or step == args.steps
                              or step % args.log_every_steps == 0 or throughput_due):
                batch_info = ''
                if args.epochs is None:
                    replica_batches = [indices[i:i + local_batch_size] for i in range(0, len(indices), local_batch_size)]
                    batch_info = f', replica_indices={replica_batches}'
                print(f'Step {step}/{args.steps}: epoch={epoch}{batch_info}, '
                      f'loss={loss.item():.6f}, gradient_norm={norm.item():.6f}, lr={lr:.6g}', flush=True)
        at_epoch_end = args.epochs is not None and step % steps_per_epoch == 0
        at_interval = args.checkpoint_every_steps and step % args.checkpoint_every_steps == 0
        if args.production_deadline is not None:
            if rank == 0 and throughput_due:
                # The normal progress log above already reads CUDA loss and norm.
                now = time.monotonic()
                seconds_per_step = (now - window_start) / 250
                window_start = now
                print(f'Production throughput through step {step}: {seconds_per_step:.3f} seconds/step '
                      f'over the last 250 steps, including data and any interval checkpoints', flush=True)
            if step < args.steps and (segment_progress % 25 == 0 or at_epoch_end):
                stop = torch.zeros((), dtype=torch.int32, device=device)
                if rank == 0:
                    stop.fill_(time.time() >= args.production_deadline)
                dist.broadcast(stop, src=0)
                if stop.item():
                    args.steps = step
                    if rank == 0:
                        print(f'Production budget stop at step {step}, completed epochs '
                              f'{step // steps_per_epoch}', flush=True)
                    break
        if step < args.steps and (at_epoch_end or at_interval):
            save_checkpoint(args.checkpoint_dir, topology, device, step, spec, stage, optimizer,
                            scheduler, precision)

    result = None
    if benchmark is not None:
        result = finish_benchmark(benchmark, args, topology, start_step, parameters, len(dataset), steps_per_epoch)
    if args.profile_nsys:
        set_backend(None)
        dist.barrier(device_ids=[device.index])
        if trace_controller:
            torch.cuda.profiler.stop()
    if torch_profile is not None:
        set_backend(None)
        torch_profile.stop()
        args.torch_profile_dir.mkdir(parents=True, exist_ok=True)
        torch_profile.export_chrome_trace(str(args.torch_profile_dir / f'rank-{rank:02d}.json'))
    if args.benchmark_loop_only:
        preparation_by_rank = [None] * topology.world_size
        dist.all_gather_object(preparation_by_rank, 1000 * batch_preparation_seconds / result['measured_steps'])
        for gpu in result['gpu_memory_by_rank']:
            gpu['average_batch_preparation_ms'] = preparation_by_rank[gpu['global_rank']]
    if topology.replicas > 1:
        verify_stage_replicas(parameters, topology, device)
    checkpoint_start = time.perf_counter()
    save_checkpoint(args.checkpoint_dir, topology, device, args.steps, spec, stage, optimizer,
                    scheduler, precision)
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
    if args.matmul_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = args.matmul_tf32 == 'on'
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
