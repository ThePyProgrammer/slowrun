"""Accumulate token cross-entropy and bits-per-byte totals.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist


class LossMetrics:
    """CE and BPB totals, with explicit handling of ignored and BOS targets."""

    def __init__(self):
        self.loss_sum = self.nats = 0.0
        self.token_count = self.byte_count = 0

    def update(self, losses, targets, byte_counts, *, ignore_index=-1):
        # Flatten matching target axes; each valid token contributes once to CE totals.
        losses, targets = losses.detach().reshape(-1), targets.reshape(-1)
        if losses.numel() != targets.numel():
            raise ValueError("One loss per target token is required")
        valid = targets != ignore_index
        targets, losses = targets[valid], losses[valid]
        if targets.numel() and (targets.min() < 0 or targets.max() >= byte_counts.numel()):
            raise ValueError("Target token is outside the byte lookup table")

        # BPB excludes zero-byte special tokens from nats, while CE includes valid specials.
        counts = byte_counts.to(targets.device)[targets]
        self.loss_sum += losses.sum().item()
        self.token_count += targets.numel()
        self.nats += losses[counts > 0].sum().item()
        self.byte_count += counts.sum().item()

    def compute(self, *, distributed=False, device="cpu"):
        loss, tokens, nats, text_bytes = self.loss_sum, self.token_count, self.nats, self.byte_count
        if distributed and dist.is_available() and dist.is_initialized():
            totals = torch.tensor(
                [loss, tokens, nats, text_bytes], dtype=torch.float64, device=device
            )
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            loss, tokens, nats, text_bytes = totals.tolist()

        # Divide only after optional global sums, so uneven rank sizes stay correctly weighted.
        if tokens == 0 or text_bytes == 0:
            raise ValueError("Validation must contain nonempty text bytes")
        return dict(
            val_loss=loss / tokens,
            val_bpb=nats / (math.log(2) * text_bytes),
            evaluated_tokens=int(tokens),
            evaluated_bytes=int(text_bytes)
        )
