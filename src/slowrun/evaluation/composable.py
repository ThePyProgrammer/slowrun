"""Validation for the building-block model API, with batch metadata intact."""

from itertools import islice

import torch

from slowrun.runtime import amp_context
from slowrun.training.objectives import CrossEntropy

from .metrics import LossMetrics


@torch.no_grad()
def evaluate_model(model, batches, byte_counts, *, device=None, dtype=torch.float32, max_batches=0):
    from slowrun.training.trainer import normalise_batch

    if byte_counts is None:
        raise ValueError("Supply tokenizer byte counts for CE/BPB evaluation")
    if max_batches < 0:
        raise ValueError("Maximum batches must be nonnegative")
    device = next(model.parameters()).device if device is None else torch.device(device)
    metrics, objective = LossMetrics(), CrossEntropy()
    was_training = model.training
    model.eval()
    try:
        for batch in islice(batches, max_batches) if max_batches else batches:
            batch = normalise_batch(batch)
            batch = {key: value.to(device) for key, value in batch.items() if value is not None}
            tokens, targets = batch.pop("tokens"), batch.pop("targets")
            mask = batch.pop("loss_mask", None)
            with amp_context(device, dtype):
                losses = objective.token_losses(model, tokens, targets, **batch)
            if mask is not None:
                targets = targets.masked_fill(~mask.bool(), -1)
            metrics.update(losses, targets, byte_counts)
    finally:
        model.train(was_training)
    return metrics.compute(device=device)
