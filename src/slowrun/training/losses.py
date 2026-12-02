"""Shared-head multi-token prediction with the upstream flat-offset convention.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def shared_mtp_loss(logits, targets, weights, reduction="mean"):
    """Sum weighted flat-offset CE losses, padding missing tail predictions with zero.

    Offsets can cross batch-row boundaries, matching the upstream fused kernel.
    This helper expects valid vocabulary IDs, without ignored target positions.
    """
    if reduction not in ("mean", "none"):
        raise ValueError("Reduction must be mean or none")
    if logits.shape[:-1] != targets.shape or not targets.numel() or not len(weights):
        raise ValueError("Require nonempty matching logits/targets and MTP weights")
    # Merge every target axis (usually batch/time) into N tokens. flat is
    # [N, vocab], while target/lse/loss are [N]; offsets can cross batch rows.
    flat = logits.reshape(-1, logits.size(-1))
    target = targets.reshape(-1)
    lse = flat.logsumexp(-1)
    loss = torch.zeros_like(lse)

    for offset, weight in enumerate(weights):
        count = target.numel() - offset
        if count <= 0:
            break
        # [count, vocab] gather [count, 1] labels -> [count, 1] -> [count].
        selected = flat[:count].gather(1, target[offset:, None]).squeeze(1)
        loss = loss + F.pad((lse[:count] - selected) * weight, (0, offset))

    # Unreduced output is the flat [N] vector, not the original target layout.
    return loss if reduction == "none" else loss.mean()
