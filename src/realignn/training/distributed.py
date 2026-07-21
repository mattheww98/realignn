"""Minimal distributed runtime helpers kept separate from core training."""

import os

import torch


def initialize_distributed() -> tuple[int, int]:
    if not torch.distributed.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo"
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return local_rank, torch.distributed.get_world_size()


def is_primary() -> bool:
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
