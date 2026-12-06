#!/usr/bin/env python3
"""Check one MTR training step with one NCCL process per model stage."""

import faulthandler
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist

from mtr_pipeline_parity import (
    FEATURE_KEYS, METADATA_KEYS, STAGES, check_repeatability, compare_steps,
    load_fixed_microbatches, parse_args, run_reference_controls, target_mean_weights,
)
from mtr.config import cfg
from mtr.models.context_encoder import build_context_encoder
from mtr.models.motion_decoder import build_motion_decoder
from mtr.utils.pipeline_profiling import region
from train import build_optimizer


# The smoke path runs FP32. A shape header lets each receiver allocate the
# exact tensor size for a batch of variable-length scenarios.
BOUNDARY_LAYOUT = (
    (2, torch.float32), (3, torch.float32), (3, torch.float32),
    (2, torch.bool), (2, torch.bool), (3, torch.float32), (3, torch.float32),
)
BOUNDARY_KEYS = FEATURE_KEYS + METADATA_KEYS


def transfer(tensors, operation, peer, group=None):
    requests = dist.batch_isend_irecv([
        dist.P2POp(operation, tensor, peer, group=group) for tensor in tensors
    ])
    for request in requests:
        request.wait()


def check_transport(rank, device, *, first_rank=0, group=None):
    # Exercise the same point-to-point API and dtypes as the model in both
    # directions before paying for the reference training runs.
    dist.barrier(group=group, device_ids=[device.index])
    expected = (
        torch.tensor([2, 3], device=device, dtype=torch.int64),
        torch.arange(32, device=device, dtype=torch.float32),
        torch.tensor([True, False], device=device),
    )
    received = tuple(torch.empty_like(tensor) for tensor in expected)
    print(f'Rank {first_rank + rank}: checking NCCL point-to-point transport', flush=True)
    if rank == 0:
        transfer(expected, dist.isend, first_rank + 1, group)
        transfer(received, dist.irecv, first_rank + 1, group)
    else:
        transfer(received, dist.irecv, first_rank, group)
        transfer(expected, dist.isend, first_rank, group)
    for actual, wanted in zip(received, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    print(f'Rank {first_rank + rank}: NCCL point-to-point transport OK', flush=True)


def build_stage(rank, device, seed, *, first_rank=0, group=None):
    torch.manual_seed(seed)
    # MotionTransformer constructs the encoder first. Reuse the CPU RNG state
    # after that constructor so rank 1 initializes the same decoder as the reference.
    if rank == 0:
        stage = build_context_encoder(cfg.MODEL.CONTEXT_ENCODER)
    cpu_rng = torch.get_rng_state().to(device)
    dist.broadcast(cpu_rng, src=first_rank, group=group)
    if rank == 1:
        torch.set_rng_state(cpu_rng.cpu())
        stage = build_motion_decoder(
            in_channels=cfg.MODEL.CONTEXT_ENCODER.D_MODEL,
            config=cfg.MODEL.MOTION_DECODER,
        )
    return stage.to(device).train()


def encoder_forward(stage, batch, device, index, first_rank, group, trace):
    with region('encoder.forward'):
        encoded = stage(dict(batch))
        torch.cuda.synchronize(device)
    if trace:
        print(f'Rank {first_rank}: microbatch {index} encoder forward complete; sending activations', flush=True)
    tensors = [encoded[key] for key in BOUNDARY_KEYS]
    sizes = []
    for key, tensor, (dimensions, dtype) in zip(BOUNDARY_KEYS, tensors, BOUNDARY_LAYOUT):
        if tensor.ndim != dimensions or tensor.dtype != dtype:
            raise RuntimeError(f'Unexpected pipeline boundary layout for {key}')
        sizes.extend(tensor.shape)
    header = torch.tensor(sizes, device=device, dtype=torch.int64)
    with region('pipeline.activation_send'):
        transfer([header], dist.isend, first_rank + 1, group)
        transfer([tensor.detach().contiguous() for tensor in tensors], dist.isend, first_rank + 1, group)
    return [encoded[key] for key in FEATURE_KEYS]


def encoder_backward(features, device, index, first_rank, group, trace):
    gradients = [torch.empty(tensor.shape, device=device, dtype=tensor.dtype) for tensor in features]
    with region('pipeline.gradient_receive'):
        transfer(gradients, dist.irecv, first_rank + 1, group)
    with region('encoder.backward'):
        torch.autograd.backward(features, gradients)
        torch.cuda.synchronize(device)
    if trace:
        print(f'Rank {first_rank}: microbatch {index} encoder backward complete', flush=True)


def decoder_forward(stage, batch, device, weight, index, first_rank, group, trace, collect_decoder_metrics):
    header = torch.empty(sum(dim for dim, _ in BOUNDARY_LAYOUT), device=device, dtype=torch.int64)
    with region('pipeline.header_receive'):
        transfer([header], dist.irecv, first_rank, group)
        sizes = iter(header.tolist())
    decoder_batch = dict(batch)
    received = []
    for dimensions, dtype in BOUNDARY_LAYOUT:
        shape = tuple(next(sizes) for _ in range(dimensions))
        received.append(torch.empty(shape, device=device, dtype=dtype))
    with region('pipeline.activation_receive'):
        transfer(received, dist.irecv, first_rank, group)
    for key, tensor in zip(BOUNDARY_KEYS, received):
        decoder_batch[key] = tensor.requires_grad_(key in FEATURE_KEYS)

    with region('decoder.forward'):
        stage(decoder_batch)
    with region('decoder.loss_and_metrics'):
        loss, _, _ = stage.get_loss(target_mean_weight=weight, collect_metrics=collect_decoder_metrics)
    if trace:
        print(f'Rank {first_rank + 1}: microbatch {index} decoder forward complete', flush=True)
    return loss, [decoder_batch[key] for key in FEATURE_KEYS]


def decoder_backward(loss, features, device, index, first_rank, group, trace):
    with region('decoder.backward'):
        loss.backward()
        torch.cuda.synchronize(device)
    if trace:
        print(f'Rank {first_rank + 1}: microbatch {index} decoder backward complete; sending gradients', flush=True)
    gradients = []
    for key, feature in zip(FEATURE_KEYS, features):
        gradient = feature.grad
        if gradient is None:
            raise RuntimeError(f'Decoder did not produce a gradient for {key}')
        gradients.append(gradient.contiguous())
    with region('pipeline.gradient_send'):
        transfer(gradients, dist.isend, first_rank, group)


def run_fill_drain(rank, stage, device, microbatches, *, first_rank=0, group=None, trace=True,
                   collect_decoder_metrics=True):
    weights = target_mean_weights(microbatches)
    indices = range(1, len(microbatches) + 1)
    if rank == 0:
        encoder_graphs = [
            encoder_forward(stage, batch, device, index, first_rank, group, trace)
            for index, batch in zip(indices, microbatches)
        ]
        for index, features in zip(reversed(indices), reversed(encoder_graphs)):
            encoder_backward(features, device, index, first_rank, group, trace)
        return torch.empty((), device=device)

    decoder_graphs = [
        decoder_forward(stage, batch, device, weight, index, first_rank, group, trace, collect_decoder_metrics)
        for index, batch, weight in zip(indices, microbatches, weights)
    ]
    for index, (loss, features) in zip(reversed(indices), reversed(decoder_graphs)):
        decoder_backward(loss, features, device, index, first_rank, group, trace)
    return sum(loss.detach() for loss, _ in decoder_graphs)


def clip_pipeline_gradients(gradients, group=None):
    local_norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(gradient) for gradient in gradients
    ]))
    norm_squared = local_norm.square()
    dist.all_reduce(norm_squared, op=dist.ReduceOp.SUM, group=group)
    norm = norm_squared.sqrt()
    if not torch.isfinite(norm):
        raise RuntimeError(f'Non-finite global gradient norm: {norm}')
    scale = (cfg.OPTIMIZATION.GRAD_NORM_CLIP / (norm + 1e-6)).clamp(max=1.0)
    for gradient in gradients:
        gradient.mul_(scale)
    return norm


def run_stage_step(rank, device, microbatches, seed):
    stage = build_stage(rank, device, seed)
    prefix = STAGES[rank]
    parameters = {f'{prefix}.{name}': param for name, param in stage.named_parameters()}
    initial = {name: param.detach().cpu() for name, param in parameters.items()}
    optimizer = build_optimizer(stage, cfg.OPTIMIZATION)
    optimizer.zero_grad()
    print(f'Rank {rank} on {device}: running {prefix}', flush=True)

    loss = run_fill_drain(rank, stage, device, microbatches)
    gradients = {
        name: param.grad.detach().cpu() for name, param in parameters.items() if param.grad is not None
    }
    norm = clip_pipeline_gradients([param.grad for param in parameters.values() if param.grad is not None])
    optimizer.step()
    dist.broadcast(loss, src=1)
    updates = {name: param.detach().cpu() - initial[name] for name, param in parameters.items()}
    return loss.cpu(), norm.cpu(), gradients, updates


def run_parity(args, rank, device):
    # This fixed-batch harness reads identical records on both ranks. Rank 1
    # needs their labels and target types, while activations travel over NCCL.
    microbatches = load_fixed_microbatches(args, args.microbatches)
    batches = [None, None]
    batch_signature = [
        (batch['input_dict']['scenario_id'].tolist(), batch['batch_sample_count'])
        for batch in microbatches
    ]
    dist.all_gather_object(batches, batch_signature)
    if batches[0] != batches[1]:
        raise RuntimeError('Pipeline ranks loaded different examples')
    if rank == 0:
        sizes = [batch['batch_size'] for batch in microbatches]
        targets = [sum(batch['batch_sample_count']) for batch in microbatches]
        print(f'Fill-drain microbatches: scenarios={sizes}, prediction_targets={targets}', flush=True)
        reference, controls = run_reference_controls(microbatches, device, args.seed)

    result = run_stage_step(rank, device, microbatches, args.seed)

    # Only parity diagnostics use files. Use shared scratch to avoid pickling
    # hundreds of MB through a NCCL object collective.
    with ExitStack() as cleanup:
        folder = [None]
        if rank == 0:
            folder[0] = cleanup.enter_context(tempfile.TemporaryDirectory(
                prefix='mtr-pp-parity-', dir=os.environ.get('SCRATCH'),
            ))
        dist.broadcast_object_list(folder, src=0)
        decoder_report = Path(folder[0]) / 'decoder.pt'
        if rank == 1:
            torch.save(result[2:], decoder_report)
        dist.barrier(device_ids=[device.index])
        if rank == 0:
            loss, norm, gradients, updates = result
            decoder_gradients, decoder_updates = torch.load(decoder_report, weights_only=True)
            gradients.update(decoder_gradients)
            updates.update(decoder_updates)
            errors = compare_steps(result, reference, 'NCCL pipeline vs reference')
            check_repeatability(errors, controls)
            print(f'PASS: NCCL pipeline, scenarios={args.batch_size}, microbatches={args.microbatches}, '
                  f'reference_loss={reference[0].item():.6f}, pipeline_loss={loss.item():.6f}, '
                  f'gradient_norm={norm.item():.6f}, gradients_checked={len(gradients)}, '
                  f'parameter_updates_checked={len(updates)}', flush=True)


def main():
    faulthandler.enable()
    args = parse_args(__doc__, allow_microbatches=True)
    if os.environ.get('WORLD_SIZE') != '2' or os.environ.get('LOCAL_WORLD_SIZE') != '2':
        raise RuntimeError('Launch with torchrun and exactly two workers on one node')
    if torch.cuda.device_count() < 2:
        raise RuntimeError('The distributed parity check needs two visible CUDA GPUs')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl', device_id=device)
    try:
        rank = dist.get_rank()
        check_transport(rank, device)
        run_parity(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
