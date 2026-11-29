"""Portable attention in the upstream (batch, time, heads, dim) layout.

Adapted from scripts/current/train.py; see THIRD_PARTY_NOTICES. This SDPA
implementation supports grouped queries, local windows, and KV-cache lengths.
It does not load or download optional Flash Attention kernels.
"""

import torch
from torch.nn import functional as F


def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """SDPA implementation of the upstream Flash Attention call signature.

    Unequal query/key lengths align queries with the end of the key sequence.
    Window bounds count keys to the left/right; -1 means an unlimited bound.
    """
    if any(tensor.ndim != 4 for tensor in (q, k, v)):
        raise ValueError("Attention inputs must have shape (batch, time, heads, dim)")
    if q.size(0) != k.size(0) or k.shape[:3] != v.shape[:3] or q.size(-1) != k.size(-1):
        raise ValueError("Incompatible attention input shapes")
    if min(q.size(1), k.size(1), q.size(2), k.size(2)) < 1 or q.size(2) % k.size(2):
        raise ValueError("Query heads must be a positive multiple of key/value heads")
    left, right = window_size
    if left < -1 or right < -1:
        raise ValueError("Window bounds must be -1 or nonnegative")
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    tq, tk = q.size(2), k.size(2)
    gqa = q.size(1) != k.size(1)
    if window_size == (-1, -1) and (not causal or tq == tk):
        result = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
    else:
        rows = tk - tq + torch.arange(tq, device=q.device)[:, None]
        columns = torch.arange(tk, device=q.device)[None, :]
        mask = torch.ones((tq, tk), dtype=torch.bool, device=q.device)
        if causal:
            mask &= columns <= rows
        if left >= 0:
            mask &= columns >= rows - left
        if right >= 0:
            mask &= columns <= rows + right
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
    return result.transpose(1, 2)
