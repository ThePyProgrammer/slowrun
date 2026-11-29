"""Rank-aware utilities extracted from the Tiny Track runners.

Importing this module does not initialize a process group or select a GPU.
See THIRD_PARTY_NOTICES for upstream attribution.
"""

import os

import torch.distributed as dist


def get_dist_info():
    """Return (distributed, rank, local_rank, world_size), including torchrun env."""
    if dist.is_available() and dist.is_initialized():
        rank, world_size = dist.get_rank(), dist.get_world_size()
        return True, rank, int(os.environ.get("LOCAL_RANK", rank)), world_size
    if all(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        rank, local_rank, world_size = (int(os.environ[key]) for key in
                                        ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
        if world_size < 1 or not 0 <= rank < world_size or local_rank < 0:
            raise ValueError("Invalid distributed rank configuration")
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def print0(*args, **kwargs):
    """Print on rank zero, without requiring a process group."""
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else int(os.environ.get("RANK", 0))
    if rank == 0:
        print(*args, **kwargs)


def gradient_accumulation_steps(total_tokens, batch_size, sequence_len, world_size=1):
    """Require a whole number of microbatches per global optimizer update."""
    if min(total_tokens, batch_size, sequence_len, world_size) < 1:
        raise ValueError("Token budgets and batch dimensions must be positive")
    microbatch_tokens = batch_size * sequence_len * world_size
    steps, remainder = divmod(total_tokens, microbatch_tokens)
    if remainder:
        raise ValueError("Global token budget must divide into whole microbatches")
    return steps
