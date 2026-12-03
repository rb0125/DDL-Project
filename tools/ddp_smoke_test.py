#!/usr/bin/env python3
"""Small NCCL/DDP check; run under torchrun, not as MTR training."""

import argparse
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

from mtr.utils.common_utils import init_dist_pytorch
from mtr.utils.distributed import get_distributed_context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-world-size', type=int, default=8)
    parser.add_argument('--expected-nodes', type=int, default=2)
    args = parser.parse_args()

    local_rank = int(os.environ['LOCAL_RANK'])
    init_dist_pytorch(0, local_rank, backend='nccl')
    try:
        context = get_distributed_context()
        if context.world_size != args.expected_world_size:
            raise RuntimeError(f'Expected {args.expected_world_size} ranks; got {context.world_size}')
        if context.dp_world_size != context.world_size:
            raise RuntimeError('This pure DDP test expects the full world as its DP group')

        # Use the same DP coordinates as the training dataloader. The number of
        # examples is divisible by the replica count, so padding is unnecessary.
        dataset = list(range(2 * context.dp_world_size))
        sampler = DistributedSampler(dataset, num_replicas=context.dp_world_size,
                                     rank=context.dp_rank, shuffle=False)
        indices = list(sampler)
        device = torch.device('cuda', context.local_rank)
        props = torch.cuda.get_device_properties(device)
        placement = {'rank': context.global_rank, 'host': socket.gethostname(),
                     'local_rank': context.local_rank, 'device': torch.cuda.current_device(),
                     'gpu_uuid': str(getattr(props, 'uuid', 'unavailable')),
                     'indices': indices}
        placements = [None] * context.world_size
        dist.all_gather_object(placements, placement)
        if len({item['host'] for item in placements}) != args.expected_nodes:
            raise RuntimeError(f'Expected {args.expected_nodes} nodes: {placements}')
        if len({(item['host'], item['device']) for item in placements}) != context.world_size:
            raise RuntimeError(f'Duplicate host/device assignments: {placements}')
        uuids = [item['gpu_uuid'] for item in placements]
        if all(value != 'unavailable' for value in uuids) and len(set(uuids)) != len(uuids):
            raise RuntimeError(f'Duplicate physical GPU UUIDs: {placements}')
        all_indices = [index for item in placements for index in item['indices']]
        if sorted(all_indices) != dataset:
            raise RuntimeError(f'Unexpected or duplicated sample indices: {placements}')

        # With weight=0 and target=x, the global mean gradient is -2*mean(x²).
        model = torch.nn.Linear(1, 1, bias=False, device=device)
        torch.nn.init.zeros_(model.weight)
        model = DistributedDataParallel(model, device_ids=[context.local_rank],
                                        process_group=context.dp_group)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        x = torch.tensor([i + 1 for i in indices], dtype=torch.float32, device=device).view(-1, 1)
        loss = ((model(x) - x) ** 2).mean()
        loss.backward()
        gradient = model.module.weight.grad.detach().clone()
        expected = -2 * sum((i + 1) ** 2 for i in dataset) / len(dataset)
        if not torch.allclose(gradient, torch.full_like(gradient, expected), rtol=1e-5, atol=1e-5):
            raise RuntimeError(f'Rank {context.global_rank}: gradient {gradient.item()} != {expected}')
        optimizer.step()
        weights = [torch.empty_like(model.module.weight) for _ in range(context.world_size)]
        dist.all_gather(weights, model.module.weight.detach())
        if not all(torch.allclose(weights[0], weight) for weight in weights[1:]):
            raise RuntimeError('Model weights diverged after the optimizer step')
        if context.global_rank == 0:
            for item in placements:
                print(item, flush=True)
            print(f'PASS: {context.world_size} ranks, {args.expected_nodes} nodes; '
                  f'distinct samples, synchronized gradient {expected:.3f}, equal updated weights', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
