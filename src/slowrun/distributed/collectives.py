"""Bounded explicit process-group lifecycle and rank-consistent phase errors."""

from contextlib import contextmanager
from datetime import timedelta
import os

import torch
import torch.distributed as dist


class DistributedError(RuntimeError):
    pass


def control_device():
    return torch.device('cuda', torch.cuda.current_device()
                        ) if dist.get_backend() == 'nccl' else torch.device('cpu')


def all_equal(value, label):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    if any(item != values[0] for item in values):
        raise DistributedError(f'Ranks disagree on {label}')
    return values[0]


def phase(label, call):
    """Every live rank must enter once; hard process death relies on PG timeout."""
    result = None
    error = None
    try:
        result = call()
    except BaseException as caught:
        error = f'{type(caught).__name__}: {caught}'
    # A scalar MAX announces failure before any rank continues to the next phase.
    failed = torch.tensor(int(error is not None), device=control_device())
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        messages = [None] * dist.get_world_size()
        dist.all_gather_object(messages, error)
        detail = '; '.join(f'rank{i}: {msg}' for i, msg in enumerate(messages) if msg is not None)
        raise DistributedError(f'Distributed {label} failed: {detail}')
    return result


@contextmanager
def distributed_session(
    *,
    device='cpu',
    backend=None,
    rank=None,
    world_size=None,
    local_rank=None,
    init_method='env://',
    timeout_seconds=30
):
    """Initialize only on explicit entry; never destroy a caller-owned group."""
    if not dist.is_available():
        raise ValueError('PyTorch distributed support is required')
    names = ('RANK', 'WORLD_SIZE', 'LOCAL_RANK')
    supplied = [name in os.environ for name in names]
    if any(supplied) and not all(supplied):
        raise ValueError('Set RANK, WORLD_SIZE and LOCAL_RANK together')
    existing = dist.is_initialized()

    if all(supplied):
        env = tuple(int(os.environ[name]) for name in names)
        actual = (rank, world_size, local_rank)
        if any(value is not None and value != expected for value, expected in zip(actual, env)):
            raise ValueError('Explicit ranks disagree with torchrun environment')
        rank, world_size, local_rank = env
    elif existing:
        rank = dist.get_rank() if rank is None else rank
        world_size = dist.get_world_size() if world_size is None else world_size
        local_rank = rank if local_rank is None else local_rank
    if rank is None or world_size is None or local_rank is None:
        raise ValueError('Use torchrun or supply rank, world_size and local_rank explicitly')
    if (
        any(type(v) is not int for v in (rank, world_size, local_rank)) or world_size < 1
        or not 0 <= rank < world_size or local_rank < 0
    ):
        raise ValueError('Invalid rank/world/local rank configuration')
    # Resolve the rank-local device before creating or checking a process group.
    requested = torch.device(device)
    backend = backend or ('nccl' if requested.type == 'cuda' else 'gloo')
    if requested.type == 'cuda':
        if backend != 'nccl' or not dist.is_nccl_available() or not torch.cuda.is_available():
            raise ValueError('CUDA distributed execution requires available NCCL/CUDA')
        if local_rank >= torch.cuda.device_count() or requested.index not in (None, local_rank):
            raise ValueError('CUDA device must match LOCAL_RANK')
        torch.cuda.set_device(local_rank)
        resolved = torch.device('cuda', local_rank)
    elif requested.type == 'cpu' and backend == 'gloo' and dist.is_gloo_available():
        resolved = torch.device('cpu')
    else:
        raise ValueError('Supported process groups are CPU/Gloo or one CUDA device per rank/NCCL')
    if timeout_seconds <= 0:
        raise ValueError('Process-group timeout must be positive')
    if (
        existing and (
            dist.get_rank() != rank or dist.get_world_size() != world_size
            or dist.get_backend() != backend
        )
    ):
        raise ValueError('Existing process group differs from requested rank/world/backend')
    owned = not existing

    try:
        if owned:
            dist.init_process_group(
                backend,
                init_method=init_method,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=timeout_seconds)
            )
        yield resolved
    finally:
        if owned and dist.is_initialized():
            dist.destroy_process_group()
