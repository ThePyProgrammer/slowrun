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
    # Input q: [batch, query_time, query_heads, key_width]; k/v use
    # [batch, key_time, kv_heads, key_or_value_width]. SDPA swaps time/heads.
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    tq, tk = q.size(2), k.size(2)
    gqa = q.size(1) != k.size(1)
    # GQA broadcasts KV groups to query heads inside SDPA, not along time.
    # Only square causal attention can use SDPA's built-in causal alignment.
    if window_size == (-1, -1) and (not causal or tq == tk):
        result = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
    else:
        # Right-align queries to the end of the key sequence (cached decoding).
        # [query_time, 1] versus [1, key_time] -> [query_time, key_time].
        # True means visible; this mask broadcasts across batch/query_heads.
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

    # [batch, query_heads, query_time, value_width] -> caller's time/head layout.
    return result.transpose(1, 2)
