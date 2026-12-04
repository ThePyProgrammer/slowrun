"""Probability-mixture scoring with exact restoration of the live model."""

import torch

from slowrun.training.averaging import load_parameters, parameter_snapshot
from slowrun.training.objectives import CrossEntropy

from .metrics import LossMetrics


@torch.no_grad()
def evaluate_soup(model, soup, batches, byte_counts):
    from slowrun.training.trainer import normalise_batch

    if not soup.done:
        raise ValueError("Finish the soup trajectory before mixture evaluation")
    batches = [normalise_batch(batch) for batch in batches]
    if not batches:
        raise ValueError("Mixture evaluation requires finite nonempty cached batches")
    device = next(model.parameters()).device
    live, was_training = parameter_snapshot(model), model.training
    model.eval()
    # Keep one [batch, time] correct-target log-probability matrix per cached batch.
    mixed = [None] * len(batches)
    normalizer = sum(soup.weights)
    objective, metrics = CrossEntropy(), LossMetrics()
    try:
        for member, weight in enumerate(soup.weights):
            if not weight:
                continue
            soup.load_member(member)
            log_weight = torch.tensor(weight / normalizer, device=device).log()
            for index, batch in enumerate(batches):
                batch = {key: value.to(device) for key, value in batch.items() if value is not None}
                tokens, targets = batch.pop("tokens"), batch.pop("targets")
                batch.pop("loss_mask", None)
                log_prob = log_weight - objective.token_losses(model, tokens, targets, **batch)
                mixed[index] = log_prob if mixed[index] is None else torch.logaddexp(
                    mixed[index], log_prob
                )

        # Combine member probabilities before applying target masks and metric reductions.
        for log_prob, batch in zip(mixed, batches):
            targets = batch["targets"].to(device)
            if batch.get("loss_mask") is not None:
                targets = targets.masked_fill(~batch["loss_mask"].to(device).bool(), -1)
            metrics.update(-log_prob, targets, byte_counts)
    finally:
        load_parameters(model, live)
        model.train(was_training)
    return dict(**metrics.compute(device=device), evaluation_mode="probability_mixture")
