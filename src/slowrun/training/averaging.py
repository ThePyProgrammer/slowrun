"""Parameter snapshots, bias-corrected EMA, and checkpoint averaging.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import torch

from slowrun.data.io import load_tensors


class ParameterEMA:

    def __init__(self, model, beta, device="cpu"):
        if not 0 <= beta < 1:
            raise ValueError("EMA beta must be in [0, 1)")
        self.beta, self.updates = beta, 0
        self.values = {
            n: torch.zeros_like(p, device=device, dtype=torch.float32)
            for n, p in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model):
        for name, p in model.named_parameters():
            value = self.values[name]
            value.lerp_(p.detach().to(value.device, torch.float32), 1 - self.beta)
        self.updates += 1

    def corrected(self):
        # Each named tensor keeps its parameter shape; correction uses actual EMA update count.
        if not self.updates:
            return None
        return {n: value / (1 - self.beta ** self.updates) for n, value in self.values.items()}


def parameter_snapshot(model):
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}


@torch.no_grad()
def load_parameters(model, values):
    """Load a parameter-only snapshot, checking compatibility before any writes."""
    parameters = dict(model.named_parameters())
    if (
        parameters.keys() != values.keys()
        or any(p.shape != values[n].shape for n, p in parameters.items())
    ):
        raise ValueError("Snapshot parameter names and shapes must match the model")
    from slowrun.models.sparsity import validate_fixed_masks
    validate_fixed_masks(model, values)

    for name, p in parameters.items():
        p.copy_(values[name].to(p.device, p.dtype))


def average_checkpoints(paths):
    """Average parameter-only checkpoints with increasing recency weights."""
    paths = list(paths)
    if not paths:
        raise ValueError("At least one checkpoint is required")
    weights = list(range(1, len(paths) + 1))
    average = None
    for path, weight in zip(paths, weights):
        state = load_tensors(path)
        if average is None:
            average = {n: p.float() * (weight / sum(weights)) for n, p in state.items()}
        else:
            if (
                state.keys() != average.keys()
                or any(state[n].shape != p.shape for n, p in average.items())
            ):
                raise ValueError("Checkpoint parameter names and shapes must match")
            for name in average:
                average[name].add_(state[name].float(), alpha=weight / sum(weights))
    return average
