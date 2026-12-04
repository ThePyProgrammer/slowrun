"""Support/query splitting and temporary gradient adaptation.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


def split_episode(batches):
    # Split the combined sequence/batch axis, preserving each row's time axis
    # and moving its input/target pair together. This is not a token-time split.
    total = sum(x.size(0) for x, _ in batches)
    cut, seen, support, query = total // 2, 0, [], []
    for x, y in batches:
        n = max(0, min(x.size(0), cut - seen))
        if n:
            support.append((x[:n], y[:n]))
        if n < x.size(0):
            query.append((x[n:], y[n:]))
        seen += x.size(0)

    return support, query


@contextmanager
def temporary_adaptation(params, distance):
    active = [p for p in params if p.grad is not None]
    if not active or distance == 0:
        yield False
        return

    # Each parameter contributes one scalar norm; the outer norm combines
    # those scalars into a single L2 length over all selected coordinates.
    length = torch.stack([p.grad.float().norm() for p in active]).norm()
    if not torch.isfinite(length) or length <= 1e-12:
        yield False
        return

    # Save exact FP32 weights so restores also remain exact when FP16 AMP overflows.
    originals = [p.detach().clone() for p in active]

    try:
        with torch.no_grad():
            for p in active:
                p.add_(p.grad, alpha=-distance / length.item())
        yield True
    finally:
        with torch.no_grad():
            for p, original in zip(active, originals):
                p.copy_(original)
