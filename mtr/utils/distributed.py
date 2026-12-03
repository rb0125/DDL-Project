"""Coordinates for the current process and its data-parallel group."""

import os
from dataclasses import dataclass

import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    """Describe a process without creating or owning process groups.

    Callers creating custom groups must do so consistently on all ranks and
    pass a group that contains the current process.
    """

    global_rank: int
    local_rank: int
    world_size: int
    dp_rank: int
    dp_world_size: int
    dp_group: object = None


def get_distributed_context(dp_group=None):
    """Return coordinates for an initialized group, or for one process.

    When distributed training is initialized, ``None`` selects PyTorch's
    default group, preserving the existing pure data-parallel behavior.
    """
    if not dist.is_available() or not dist.is_initialized():
        if dp_group is not None:
            raise ValueError('A DP group requires an initialized process group')
        return DistributedContext(0, 0, 1, 0, 1)

    # Global rank identifies the process; local rank identifies its GPU.
    global_rank = dist.get_rank()
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = dist.get_world_size()

    # DP coordinates can differ from global coordinates for model shards.
    dp_rank = dist.get_rank(group=dp_group)
    dp_world_size = dist.get_world_size(group=dp_group)
    if dp_rank < 0:
        raise ValueError('The current process is not a member of the DP group')
    return DistributedContext(
        global_rank=global_rank,
        local_rank=local_rank,
        world_size=world_size,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        dp_group=dp_group,
    )
