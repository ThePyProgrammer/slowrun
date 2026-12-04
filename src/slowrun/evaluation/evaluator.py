"""Evaluate finite batches and restore the original model mode.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

from itertools import islice

import torch

from slowrun.runtime.device import amp_context

from .metrics import LossMetrics


@torch.no_grad()
def evaluate_batches(
    model,
    batches,
    byte_counts,
    *,
    device=None,
    dtype=torch.float32,
    max_batches=0,
    model_kwargs=None,
    loss_keyword="reduction",
    distributed=False
):
    """Evaluate finite batches and restore the original model training mode.

    Batches supply (inputs, targets), optionally followed by an epoch field.
    Use loss_keyword='loss_reduction' with the original upstream model API.
    """
    if max_batches < 0:
        raise ValueError("Maximum batches must be nonnegative")
    device = torch.device(device) if device is not None else next(model.parameters()).device
    kwargs = dict(model_kwargs or {})
    kwargs[loss_keyword] = "none"
    metrics = LossMetrics()
    byte_counts = byte_counts.to(device)
    was_training = model.training
    model.eval()
    try:
        selected_batches = islice(batches, max_batches) if max_batches else batches
        for batch in selected_batches:
            x, y = batch[:2]
            x, y = x.to(device), y.to(device)
            with amp_context(device, dtype):
                losses = model(x, y, **kwargs)
            metrics.update(losses, y, byte_counts)
    finally:
        model.train(was_training)
    return metrics.compute(distributed=distributed, device=device)


def evaluate(model, data, byte_counts, cfg, device, dtype, iterations):
    """Compatibility entry point for the portable Tiny Track recipe."""
    metrics = evaluate_batches(
        model,
        data.batches(),
        byte_counts,
        device=device,
        dtype=dtype,
        max_batches=cfg.eval_batches,
        model_kwargs={"iterations": iterations}
    )
    return dict(**metrics, iterations=iterations)
