"""Validate a declarative model specification, then allocate a normal nn.Module."""

from slowrun.backends import resolve_backend

from .gpt import GPT


def build_gpt(spec, *, backend="sdpa", device=None, dtype=None):
    spec.validate()
    if spec.sparsity is not None and spec.sparsity.rate > 0:
        import torch
        if (
            (device is not None and torch.device(device).type not in ('cpu', 'meta'))
            or (dtype is not None and dtype != torch.float32)
        ):
            raise ValueError(
                'Fixed sparsity reference requires CPU FP32 (or metadata-only meta construction)'
            )
    if (
        spec.sparsity is not None and spec.sparsity.rate > 0 and device is not None
        and torch.device(device).type == 'meta'
    ):
        # Explicit metadata builds must not allocate CPU weights/masks first.
        with torch.device('meta'):
            model = GPT(spec, resolve_backend(backend))
    else:
        model = GPT(spec, resolve_backend(backend))
    if spec.sparsity is not None and spec.sparsity.rate > 0 and model.backend_name != 'sdpa':
        raise ValueError('Fixed sparsity reference requires SDPA')
    return model.to(
        device=device, dtype=dtype
    ) if device is not None or dtype is not None else model
