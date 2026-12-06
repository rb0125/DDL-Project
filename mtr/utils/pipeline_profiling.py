"""Opt-in phase ranges for Nsight Systems and the PyTorch profiler."""

from contextlib import nullcontext

import torch


_backend = None


def set_backend(backend):
    global _backend
    _backend = backend


def region(name):
    if _backend == 'nsys':
        return torch.cuda.nvtx.range(f'mtr.{name}')
    if _backend == 'torch':
        return torch.profiler.record_function(f'mtr.{name}')
    return nullcontext()
