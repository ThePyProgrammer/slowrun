"""Projection-fused head mixing from Q Labs Slowrun's lightweight IHA variant.

Adapted from train.py at bd719090f61d88659bc21e9d7b2e69f781231e75;
see THIRD_PARTY_NOTICES for source and MIT attribution.
"""

import torch
from torch import nn
from torch.nn import functional as F


class HeadMixing(nn.Module):
    """Mix head projection weights without expanding the attention sequence."""

    def __init__(self, heads, kv_heads, *, mix_values=True):
        super().__init__()
        if type(heads) is not int or type(kv_heads) is not int or heads < 1 or kv_heads < 1 or heads % kv_heads:
            raise ValueError("Positive query heads must be divisible by KV heads")
        if type(mix_values) is not bool:
            raise ValueError("mix_values must be a bool")
        self.q_mix = nn.Parameter(torch.eye(heads))
        self.k_mix = nn.Parameter(torch.eye(kv_heads))
        self.v_mix = nn.Parameter(torch.eye(kv_heads)) if mix_values else None
        self.parameter_roles = {"q_mix": "head_mix", "k_mix": "head_mix", "v_mix": "head_mix"}

    @staticmethod
    def fuse(weight, mix):
        heads = mix.size(0)
        return (mix @ weight.reshape(heads, -1)).reshape_as(weight)

    @classmethod
    def project(cls, x, projection, mix):
        # Reading only .weight from an adapted projection would drop its delta.
        if (not isinstance(projection, nn.Linear) or type(projection).forward is not nn.Linear.forward
                or projection.bias is not None or projection._forward_hooks or projection._forward_pre_hooks):
            raise ValueError("Fused head mixing requires bias-free standard Linear projections without adapters or hooks")
        return F.linear(x, cls.fuse(projection.weight, mix))

    def forward(self, x, query, key, value):
        q = self.project(x, query, self.q_mix)
        k = self.project(x, key, self.k_mix)
        v = self.project(x, value, self.v_mix) if self.v_mix is not None else value(x)
        return q, k, v
