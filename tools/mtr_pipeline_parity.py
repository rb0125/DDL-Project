#!/usr/bin/env python3
"""Compare one MTR training step on one GPU with an encoder/decoder split."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn.utils import clip_grad_norm_

from mtr.config import cfg, cfg_from_yaml_file
from mtr.datasets import build_dataloader
from mtr.models.model import MotionTransformer
from train import build_optimizer


FEATURE_KEYS = ('center_objects_feature', 'obj_feature', 'map_feature')
METADATA_KEYS = ('obj_mask', 'map_mask', 'obj_pos', 'map_pos')
STAGES = ('context_encoder', 'motion_decoder')
MAX_RELATIVE_ERROR = {'gradient': 1e-4, 'update': 0.10}


def split_forward_backward(model, batch, encoder_device, decoder_device):
    with torch.cuda.device(encoder_device):
        encoded = model.context_encoder(batch)

    # The decoder consumes the original CPU supervision and the encoded tensors.
    # Detach the copies so the two stages have independent autograd graphs.
    decoder_batch = dict(encoded)
    for key in FEATURE_KEYS + METADATA_KEYS:
        decoder_batch[key] = encoded[key].detach().to(decoder_device)

    with torch.cuda.device(decoder_device):
        for key in FEATURE_KEYS:
            decoder_batch[key].requires_grad_(True)
        model.motion_decoder(decoder_batch)
        loss, _, _ = model.get_loss()
        loss.backward()

    # Send activation gradients back explicitly, as a rank-local pipeline would.
    with torch.cuda.device(encoder_device):
        encoder_outputs = []
        boundary_grads = []
        for key in FEATURE_KEYS:
            gradient = decoder_batch[key].grad
            if gradient is None:
                raise RuntimeError(f'Decoder did not produce a gradient for {key}')
            encoder_outputs.append(encoded[key])
            boundary_grads.append(gradient.to(encoder_device))
        torch.autograd.backward(encoder_outputs, boundary_grads)
    return loss


def run_step(microbatches, encoder_device, decoder_device, seed, *, staged):
    torch.manual_seed(seed)
    # The decoder creates intention-point tensors on the current GPU. These
    # tensors live in a dict and are not moved by Module.to().
    with torch.cuda.device(decoder_device):
        model = MotionTransformer(config=cfg.MODEL).train()
    initial_weights = {name: param.detach().clone() for name, param in model.named_parameters()}
    model.context_encoder.to(encoder_device)
    model.motion_decoder.to(decoder_device)
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    optimizer.zero_grad()

    # The encoder adds entries to the top-level batch dict.
    if staged:
        (batch,) = microbatches
        loss = split_forward_backward(model, dict(batch), encoder_device, decoder_device)
    else:
        with torch.cuda.device(encoder_device):
            losses = []
            for batch, weight in zip(microbatches, target_mean_weights(microbatches)):
                if len(microbatches) == 1:
                    loss, _, _ = model(dict(batch))
                else:
                    encoded = model.context_encoder(dict(batch))
                    model.motion_decoder(encoded)
                    loss, _, _ = model.motion_decoder.get_loss(target_mean_weight=weight)
                losses.append(loss)
            for loss in reversed(losses):
                loss.backward()
            loss = sum(loss.detach() for loss in losses)

    gradients = {
        name: param.grad.detach().cpu()
        for name, param in model.named_parameters() if param.grad is not None
    }
    grad_norm = clip_grad_norm_(
        model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP, error_if_nonfinite=True
    )
    optimizer.step()
    updates = {
        name: param.detach().cpu() - initial_weights[name]
        for name, param in model.named_parameters()
    }
    return loss.detach().cpu(), grad_norm.cpu(), gradients, updates


def stage_relative_errors(actual, expected, label):
    if actual.keys() != expected.keys():
        raise AssertionError(f'{label} names differ: {sorted(actual.keys() ^ expected.keys())}')
    error_squared = dict.fromkeys(STAGES, 0.0)
    reference_squared = dict.fromkeys(STAGES, 0.0)
    actual_squared = dict.fromkeys(STAGES, 0.0)
    for name, tensor in actual.items():
        stage = name.split('.', 1)[0]
        reference = expected[name]
        if tensor.shape != reference.shape:
            raise AssertionError(f'{label} shape differs for {name}')
        difference = tensor - reference
        if not torch.isfinite(difference).all():
            raise AssertionError(f'{label} has non-finite values for {name}')
        error_squared[stage] += difference.square().sum(dtype=torch.float64).item()
        reference_squared[stage] += reference.square().sum(dtype=torch.float64).item()
        actual_squared[stage] += tensor.square().sum(dtype=torch.float64).item()
    errors = {}
    for stage in STAGES:
        if reference_squared[stage] == 0 or actual_squared[stage] == 0:
            raise AssertionError(f'{label} has no nonzero values in {stage}')
        errors[stage] = (error_squared[stage] / reference_squared[stage]) ** 0.5
        print(f'{label} {stage}: relative L2={errors[stage]:.3e}', flush=True)
    return errors


def compare_steps(actual, reference, label):
    loss, norm, gradients, updates = actual
    ref_loss, ref_norm, ref_gradients, ref_updates = reference
    print(f'{label}: loss={loss.item():.6f} vs {ref_loss.item():.6f}, '
          f'gradient norm={norm.item():.6f} vs {ref_norm.item():.6f}', flush=True)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(norm, ref_norm, rtol=1e-3, atol=1e-3)
    return {
        'gradient': stage_relative_errors(gradients, ref_gradients, f'{label} gradients'),
        'update': stage_relative_errors(updates, ref_updates, f'{label} optimizer updates'),
    }


def check_repeatability(split_errors, control_errors):
    failures = []
    for metric, maximum in MAX_RELATIVE_ERROR.items():
        for stage in STAGES:
            observed = max(control[metric][stage] for control in control_errors)
            # A small floor covers rounding in an otherwise repeatable control.
            # The hard cap prevents a noisy control from making the check vacuous.
            limit = min(maximum, max(1e-7, 2 * observed))
            actual = split_errors[metric][stage]
            print(f'{stage} {metric}: split={actual:.3e}, '
                  f'control max={observed:.3e}, limit={limit:.3e}', flush=True)
            if observed > maximum or actual > limit:
                failures.append(f'{stage} {metric}')
    if failures:
        raise AssertionError(f'Parity outside repeatability limits: {", ".join(failures)}')


def parse_args(description, *, allow_microbatches=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--cfg-file', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=666)
    if allow_microbatches:
        parser.add_argument('--microbatches', type=int, default=1,
                            help='number of scenario microbatches per optimizer step')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if allow_microbatches and not 1 <= args.microbatches <= args.batch_size:
        parser.error('--microbatches must be between 1 and --batch-size')
    return args


def scenario_microbatch_ranges(batch_size, count):
    size, extra = divmod(batch_size, count)
    start = 0
    for index in range(count):
        stop = start + size + (index < extra)
        yield range(start, stop)
        start = stop


def target_mean_weights(microbatches):
    counts = [sum(batch['batch_sample_count']) for batch in microbatches]
    if not counts or min(counts) < 1:
        raise ValueError('Each microbatch must contain at least one prediction target')
    total = sum(counts)
    return [count / total for count in counts]


def load_fixed_microbatches(args, count=1):
    torch.set_num_threads(2)
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.DATA_CONFIG.DATA_ROOT = str(args.data_root.resolve())
    # A fixed batch with dropout disabled isolates the stage boundary from the
    # different CUDA RNG streams. BatchNorm stays in training mode on both paths.
    cfg.MODEL.CONTEXT_ENCODER.DROPOUT_OF_ATTN = 0.0
    cfg.MODEL.MOTION_DECODER.DROPOUT_OF_ATTN = 0.0
    logging.basicConfig(level=logging.INFO)
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, batch_size=args.batch_size, dist=False, workers=0,
        logger=logging.getLogger('mtr_pipeline_parity'), training=True
    )
    if len(dataset) < args.batch_size:
        raise RuntimeError('Not enough scenarios in the processed subset')
    return [
        dataset.collate_batch([dataset[index] for index in indices])
        for indices in scenario_microbatch_ranges(args.batch_size, count)
    ]


def run_reference_controls(microbatches, device, seed):
    print('Running the one-GPU reference step', flush=True)
    reference = run_step(microbatches, device, device, seed, staged=False)
    control_errors = []
    for index in range(1, 3):
        print(f'Running one-GPU repeatability control {index}', flush=True)
        repeated = run_step(microbatches, device, device, seed, staged=False)
        control_errors.append(compare_steps(repeated, reference, f'control {index} vs reference'))
        del repeated
    return reference, control_errors


def main():
    args = parse_args(__doc__)
    if torch.cuda.device_count() < 2:
        raise RuntimeError('The parity check needs two visible CUDA GPUs')
    microbatches = load_fixed_microbatches(args)
    gpu0, gpu1 = torch.device('cuda:0'), torch.device('cuda:1')
    reference, control_errors = run_reference_controls(microbatches, gpu0, args.seed)
    ref_loss, _, ref_grads, ref_updates = reference
    print('Running the two-GPU split step', flush=True)
    split = run_step(microbatches, gpu0, gpu1, args.seed, staged=True)
    split_loss = split[0]

    split_errors = compare_steps(split, reference, 'two-GPU split vs reference')
    check_repeatability(split_errors, control_errors)
    print(f'PASS: scenarios={args.batch_size}, reference_loss={ref_loss.item():.6f}, '
          f'split_loss={split_loss.item():.6f}, gradients_checked={len(ref_grads)}, '
          f'parameter_updates_checked={len(ref_updates)}', flush=True)


if __name__ == '__main__':
    main()
