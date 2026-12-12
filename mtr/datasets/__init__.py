# Motion Transformer (MTR): https://arxiv.org/abs/2209.13508
# Published at NeurIPS 2022
# Written by Shaoshuai Shi 
# All Rights Reserved


import numpy as np
import torch
from torch.utils.data import DataLoader
from mtr.utils import common_utils, tensor_parallel

from .waymo.waymo_dataset import WaymoDataset


__all__ = {
    'WaymoDataset': WaymoDataset,
}


def build_dataloader(dataset_cfg, batch_size, dist, workers=4,
                     logger=None, training=True, merge_all_iters_to_one_epoch=False, total_epochs=0, add_worker_init_fn=False,
                     dp_rank=None, dp_world_size=None):
    
    def worker_init_fn_(worker_id):
        torch_seed = torch.initial_seed()
        np_seed = torch_seed // 2 ** 32 - 1
        np.random.seed(np_seed)

    dataset = __all__[dataset_cfg.DATASET](
        dataset_cfg=dataset_cfg,
        training=training,
        logger=logger, 
    )

    if merge_all_iters_to_one_epoch:
        assert hasattr(dataset, 'merge_all_iters_to_one_epoch')
        dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)

    if (dp_rank is None) != (dp_world_size is None):
        raise ValueError('dp_rank and dp_world_size must be provided together')
    if dp_world_size is not None and (dp_world_size < 1 or not 0 <= dp_rank < dp_world_size):
        raise ValueError('DP rank must be in [0, dp_world_size)')

    if dist:
        if dp_rank is None:
            # Default to the data-parallel coordinates: the whole job without tensor
            # parallelism; with TP, all ranks of a TP group share indices.
            rank, world_size = tensor_parallel.get_dp_rank(), tensor_parallel.get_dp_world_size()
        else:
            # Model-parallel peers can share DP coordinates and sample the same indices.
            rank, world_size = dp_rank, dp_world_size
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=training
        )
    else:
        if dp_world_size is not None and (dp_rank != 0 or dp_world_size != 1):
            raise ValueError('Non-distributed loading requires DP rank 0 and size 1')
        sampler = None

    drop_last = dataset_cfg.get('DATALOADER_DROP_LAST', False) and training
    dataloader = DataLoader(
        dataset, batch_size=batch_size, pin_memory=True, num_workers=workers,
        shuffle=(sampler is None) and training, collate_fn=dataset.collate_batch,
        drop_last=drop_last, sampler=sampler, timeout=0, 
        worker_init_fn=worker_init_fn_ if add_worker_init_fn and training else None
    )

    return dataset, dataloader, sampler
