#!/usr/bin/env python3
"""Run one real MTR DDP optimizer step on a small processed Waymo subset."""

import argparse
import logging
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_

from mtr.config import cfg, cfg_from_yaml_file
from mtr.datasets import build_dataloader
from mtr.models.model import MotionTransformer
from mtr.utils.common_utils import init_dist_pytorch
from mtr.utils.distributed import get_distributed_context
from train import build_optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-file', required=True)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--expected-world-size', type=int, default=8)
    parser.add_argument('--expected-nodes', type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')

    local_rank = int(os.environ['LOCAL_RANK'])
    init_dist_pytorch(0, local_rank, backend='nccl')
    try:
        context = get_distributed_context()
        if context.world_size != args.expected_world_size:
            raise RuntimeError(f'Expected {args.expected_world_size} ranks; got {context.world_size}')
        cfg_from_yaml_file(args.cfg_file, cfg)
        cfg.DATA_CONFIG.DATA_ROOT = str(args.data_root.resolve())
        logging.basicConfig(level=logging.INFO if context.global_rank == 0 else logging.WARNING)
        logger = logging.getLogger('mtr_ddp_smoke')
        dataset, loader, sampler = build_dataloader(
            cfg.DATA_CONFIG, batch_size=args.batch_size, dist=True, workers=0,
            logger=logger, training=True, dp_rank=context.dp_rank,
            dp_world_size=context.dp_world_size
        )
        if len(dataset) < args.batch_size * context.dp_world_size:
            raise RuntimeError('Not enough distinct scenarios for one batch per rank')
        sampler.set_epoch(0)
        # The loader creates a fresh iterator, so it sees the same deterministic indices.
        indices = list(iter(sampler))[:args.batch_size]
        placement = {'rank': context.global_rank, 'host': socket.gethostname(),
                     'local_rank': context.local_rank, 'indices': indices}
        placements = [None] * context.world_size
        dist.all_gather_object(placements, placement)
        if len({item['host'] for item in placements}) != args.expected_nodes:
            raise RuntimeError(f'Expected {args.expected_nodes} nodes: {placements}')
        if len({(item['host'], item['local_rank']) for item in placements}) != context.world_size:
            raise RuntimeError(f'Duplicate local GPU assignments: {placements}')
        all_indices = [index for item in placements for index in item['indices']]
        if len(set(all_indices)) != len(all_indices):
            raise RuntimeError(f'Duplicate scenarios in the first step: {placements}')

        batch = next(iter(loader))
        model = MotionTransformer(config=cfg.MODEL)
        # Match the training entry point's SyncBatchNorm and DDP defaults.
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.cuda().train()
        optimizer = build_optimizer(model, cfg.OPTIMIZATION)
        model = DistributedDataParallel(model, device_ids=[context.local_rank],
                                        process_group=context.dp_group,
                                        find_unused_parameters=True)
        optimizer.zero_grad()
        loss, _, _ = model(batch)
        # Coordinate finite-loss validation so no rank enters backward alone.
        finite_loss = torch.tensor(int(torch.isfinite(loss).item()), device='cuda')
        dist.all_reduce(finite_loss, op=dist.ReduceOp.MIN)
        if not finite_loss.item():
            raise RuntimeError('At least one rank has non-finite loss')
        loss.backward()
        grads = [(name, param) for name, param in model.module.named_parameters()
                 if param.grad is not None]
        if not grads:
            raise RuntimeError('No gradients were produced')
        finite_grads = torch.tensor(int(all(torch.isfinite(param.grad).all().item()
                                            for _, param in grads)), device='cuda')
        dist.all_reduce(finite_grads, op=dist.ReduceOp.MIN)
        if not finite_grads.item():
            raise RuntimeError('At least one rank has non-finite gradients')

        # Compare one complete gradient tensor across ranks, then its updated parameter.
        name, param = grads[0]
        gathered = [torch.empty_like(param.grad) for _ in range(context.world_size)]
        dist.all_gather(gathered, param.grad)
        if not all(torch.allclose(gathered[0], other, rtol=1e-5, atol=1e-6) for other in gathered[1:]):
            raise RuntimeError(f'Gradient differs across ranks: {name}')
        clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
        before = param.detach().clone()
        optimizer.step()
        torch.cuda.synchronize()
        weights = [torch.empty_like(param) for _ in range(context.world_size)]
        dist.all_gather(weights, param.detach())
        if not all(torch.allclose(weights[0], other, rtol=1e-5, atol=1e-6) for other in weights[1:]):
            raise RuntimeError(f'Parameters differ after optimizer step: {name}')
        if torch.equal(before, param.detach()):
            raise RuntimeError(f'Tested parameter did not update: {name}')
        losses = [None] * context.world_size
        dist.all_gather_object(losses, loss.item())
        if context.global_rank == 0:
            for placement, local_loss in zip(placements, losses):
                print(f'{placement}, loss={local_loss:.6f}', flush=True)
            print(f'PASS: MTR step on {context.world_size} GPUs; '
                  f'distinct scenarios and synchronized gradient/parameter: {name}', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
