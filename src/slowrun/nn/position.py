"""Full or partial split-half rotary embeddings with explicit position indices."""

import torch
from torch import nn

from .rotary import apply_rotary


class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim, context_length, spec):
        super().__init__()
        rotated = int(head_dim * spec.rotary_fraction)
        # Zero frequencies leave the unrotated split-half feature pairs unchanged.
        inv = 1 / spec.base ** (torch.arange(0, rotated, 2).float() / rotated)
        inv = torch.cat((inv, torch.zeros(head_dim // 2 - inv.numel())))

        # Cache [context_length, head_dim / 2] angles, independent of batch/head counts.
        angles = torch.outer(torch.arange(context_length).float(), inv)
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[spec.cache_dtype]
        self.register_buffer("cos", angles.cos().to(dtype), persistent=False)
        self.register_buffer("sin", angles.sin().to(dtype), persistent=False)

    def forward(self, q, k, positions):
        # q/k: [batch, time, heads, head_dim], with possibly different head counts.
        # Positions [time] or [batch, time] add singleton batch/head axes for broadcasting.
        cos, sin = self.cos[positions], self.sin[positions]
        if positions.ndim == 1:
            cos, sin = cos[None, :, None], sin[None, :, None]
        else:
            cos, sin = cos[:, :, None], sin[:, :, None]
        return (
            apply_rotary(q, cos.to(q.dtype),
                         sin.to(q.dtype)), apply_rotary(k, cos.to(k.dtype), sin.to(k.dtype))
        )
