"""Portable architecture-aware model checkpoints, loaded with weights_only=True."""

from pathlib import Path

import torch

from slowrun import specs as S

from . import build_gpt


def save_model(path, model, *, optimizer=None, metadata=None):
    from .sparsity import validate_fixed_masks
    validate_fixed_masks(model)
    if any(getattr(module, 'training_window', None) is not None for module in model.modules()):
        raise ValueError('Exit temporary attention-window scopes before saving a model checkpoint')
    if getattr(model, "_adapters_active", False):
        raise ValueError("Exit temporary adapter contexts before saving a model checkpoint")

    # Serialize only after temporary-policy and immutable-mask validation succeeds.
    payload = dict(
        format_version=1,
        spec=model.spec.to_dict(),
        state_dict=model.state_dict(),
        dtype=str(next(model.parameters()).dtype).removeprefix("torch."),
        metadata=metadata or {}
    )
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    with Path(path).open("wb") as file:
        torch.save(payload, file)


def load_model(path, *, backend="sdpa", device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unknown model checkpoint format")
    dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64
    }
    if payload.get("dtype", "float32") not in dtypes:
        raise ValueError("Unsupported model parameter dtype in checkpoint")

    # Rebuild declared structure/dtype before strict state loading validates tensor ownership.
    model = build_gpt(
        S.from_dict(payload["spec"]),
        backend=backend,
        device=device,
        dtype=dtypes[payload.get("dtype", "float32")]
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    return model
