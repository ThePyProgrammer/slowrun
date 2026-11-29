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
    # Match the upstream kernel's flattened offset convention, including row boundaries.
    flat = logits.reshape(-1, logits.size(-1))
    target = targets.reshape(-1)
    lse = flat.logsumexp(-1)
    loss = torch.zeros_like(lse)
    for offset, weight in enumerate(weights):
        count = target.numel() - offset
        if count <= 0:
            break
        selected = flat[:count].gather(1, target[offset:, None]).squeeze(1)
        loss = loss + F.pad((lse[:count] - selected) * weight, (0, offset))
    return loss if reduction == "none" else loss.mean()
