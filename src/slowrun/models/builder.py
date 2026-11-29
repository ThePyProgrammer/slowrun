"""Validate a declarative model specification, then allocate a normal nn.Module."""

from slowrun.backends import resolve_backend

from .gpt import GPT


def build_gpt(spec, *, backend="sdpa", device=None, dtype=None):
    spec.validate()
    model = GPT(spec, resolve_backend(backend))
    return model.to(device=device, dtype=dtype) if device is not None or dtype is not None else model
