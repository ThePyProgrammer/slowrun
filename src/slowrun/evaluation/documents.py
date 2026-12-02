"""Strided and document-independent prefix-only LoRA test-time training."""

import torch
from torch.nn import functional as F

from slowrun.experiment import EvaluationSpec
from slowrun.training.adapters import lora_adapters

from .metrics import LossMetrics


def evaluate_documents(model, documents, byte_counts, spec=None):
    """Score each non-initial token once, with explicit evaluation semantics.

    TTT updates only adapters using known prefix tokens before scoring the next
    chunk. Adapters reset for every document and base model weights never change.
    These metrics must be labeled separately from fixed-chunk standard validation.
    """
    spec = spec or EvaluationSpec(mode="strided")
    if spec.mode not in ("strided", "ttt") or not 1 <= spec.stride <= model.spec.context_length:
        raise ValueError(
            "Document evaluation requires strided/ttt mode and stride <= context length"
        )
    if spec.adaptation_steps < 0 or spec.adaptation_lr <= 0:
        raise ValueError("Invalid adaptation step count or learning rate")
    device = next(model.parameters()).device
    metrics, was_training = LossMetrics(), model.training
    model.eval()

    def score_document(tokens, optimizer=None):
        # start/end index the next unseen targets; adapter updates use only tokens before start.
        for start in range(1, tokens.numel(), spec.stride):
            if optimizer is not None and start > 1:
                prefix = tokens[max(0, start - model.spec.context_length):start]
                if prefix.numel() > 1:
                    for _ in range(spec.adaptation_steps):
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(prefix[:-1][None])
                        F.cross_entropy(logits.flatten(0, 1), prefix[1:]).backward()
                        optimizer.step()

            # Forward [1, context_time, vocab]; offset discards already scored overlap.
            end = min(tokens.numel(), start + spec.stride)
            window = max(0, end - 1 - model.spec.context_length)
            with torch.no_grad():
                logits = model(tokens[window:end - 1][None])
                targets = tokens[window + 1:end]
                losses = F.cross_entropy(logits.flatten(0, 1), targets, reduction="none")
                offset = start - window - 1
                metrics.update(losses[offset:], targets[offset:], byte_counts)

    try:
        for document in documents:
            tokens = document.to(device=device, dtype=torch.long).flatten()
            if tokens.numel() < 2:
                continue
            if spec.mode == "ttt":
                with lora_adapters(model, spec.lora_rank) as adapters:
                    optimizer = torch.optim.AdamW(adapters, lr=spec.adaptation_lr, weight_decay=0.0)
                    score_document(tokens, optimizer)
            else:
                score_document(tokens)
    finally:
        model.train(was_training)
    return dict(**metrics.compute(device=device), evaluation_mode=spec.mode)
