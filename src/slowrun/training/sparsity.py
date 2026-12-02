"""Supported training scope for the post_polar_mask_v1 fixed topology adaptation."""

import os
import torch

from slowrun.models.sparsity import enabled


def validate_sparse_runtime(model_spec, training, runtime, *, soup=None):
    if not enabled(model_spec):
        return
    training.validate()
    objective = training.objective
    if (
        runtime.device != 'cpu' or runtime.precision != 'fp32' or runtime.compile
        or runtime.attention_backend != 'sdpa' or int(os.environ.get('WORLD_SIZE', '1')) != 1
        or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)
    ):
        raise ValueError('Fixed sparsity training requires single-device eager CPU FP32 SDPA')
    if (
        objective.kind != 'ce' or objective.backend != 'torch' or objective.mir is not None
        or objective.distillation is not None or training.meta.every
        or training.corruption is not None or training.attention_windows is not None
        or training.entropy_dropout is not None or training.step_strategy is not None
        or soup is not None
    ):
        raise ValueError(
            'Fixed sparsity training requires plain Torch CE without other policies or soup'
        )
