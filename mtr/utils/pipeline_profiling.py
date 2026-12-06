"""Opt-in NVTX ranges for the pipeline's Nsight Systems capture window."""

from contextlib import nullcontext

import torch


_enabled = False


def set_enabled(enabled):
    global _enabled
    _enabled = enabled


def region(name):
    return torch.cuda.nvtx.range(f'mtr.{name}') if _enabled else nullcontext()
