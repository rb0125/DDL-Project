#!/usr/bin/env python3
"""Run one real MTR optimizer step on an existing processed Waymo subset."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from mtr.config import cfg, cfg_from_yaml_file
from mtr.datasets import build_dataloader
from mtr.models.model import MotionTransformer
from train import build_optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-file', required=True)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('A visible CUDA GPU is required')
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.DATA_CONFIG.DATA_ROOT = str(args.data_root.resolve())
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger('mtr_single_gpu_smoke')

    # Use the existing loader, model and optimizer; only data root and batch size differ.
    dataset, loader, _ = build_dataloader(
        cfg.DATA_CONFIG, batch_size=args.batch_size, dist=False,
        workers=0, logger=logger, training=True
    )
    if len(dataset) < args.batch_size:
        raise RuntimeError('Not enough scenarios in the processed subset')
    batch = next(iter(loader))
    model = MotionTransformer(config=cfg.MODEL).cuda().train()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    optimizer.zero_grad()
    loss, _, _ = model(batch)
    if not torch.isfinite(loss).item():
        raise RuntimeError(f'Non-finite loss: {loss.item()}')
    loss.backward()
    parameters_with_grad = [(name, param) for name, param in model.named_parameters()
                            if param.grad is not None]
    if not parameters_with_grad:
        raise RuntimeError('No gradients were produced')
    for name, param in parameters_with_grad:
        if not torch.isfinite(param.grad).all().item():
            raise RuntimeError(f'Non-finite gradient: {name}')
    # Check that at least one parameter with a nonzero gradient changes.
    candidates = [(name, param) for name, param in parameters_with_grad
                  if torch.count_nonzero(param.grad).item() > 0]
    if not candidates:
        raise RuntimeError('All gradients are zero')
    name, parameter = candidates[0]
    before = parameter.detach().clone()
    optimizer.step()
    torch.cuda.synchronize()
    if torch.equal(before, parameter.detach()):
        raise RuntimeError(f'Optimizer did not change parameter: {name}')
    print(f'PASS: GPU={torch.cuda.get_device_name()}, scenarios={batch["batch_size"]}, '
          f'loss={loss.item():.6f}, parameters_with_grad={len(parameters_with_grad)}, '
          f'updated_parameter={name}', flush=True)


if __name__ == '__main__':
    main()
