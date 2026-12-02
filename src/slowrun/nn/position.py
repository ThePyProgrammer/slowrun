"""Full or partial split-half rotary embeddings with explicit position indices."""

import torch
from torch import nn

from .rotary import apply_rotary


class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim, context_length, spec):
        super().__init__()
        rotated = int(head_dim * spec.rotary_fraction)
        inv = 1 / spec.base ** (torch.arange(0, rotated, 2).float() / rotated)
        inv = torch.cat((inv, torch.zeros(head_dim // 2 - inv.numel())))
        angles = torch.outer(torch.arange(context_length).float(), inv)
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[spec.cache_dtype]
        self.register_buffer("cos", angles.cos().to(dtype), persistent=False)
        self.register_buffer("sin", angles.sin().to(dtype), persistent=False)

    def forward(self, q, k, positions):
        cos, sin = self.cos[positions], self.sin[positions]
        if positions.ndim == 1:
            cos, sin = cos[None, :, None], sin[None, :, None]
        else:
            cos, sin = cos[:, :, None], sin[:, :, None]
        return (
            apply_rotary(q, cos.to(q.dtype),
                         sin.to(q.dtype)), apply_rotary(k, cos.to(k.dtype), sin.to(k.dtype))
        )
