"""Projection-fused head mixing from Q Labs Slowrun's lightweight IHA variant.

Adapted from train.py at bd719090f61d88659bc21e9d7b2e69f781231e75;
see THIRD_PARTY_NOTICES for source and MIT attribution.
"""

import torch
from torch import nn
from torch.nn import functional as F

from slowrun.models.parameters import RoleLinear


class HeadMixing(nn.Module):
    """Mix head projection weights without expanding the attention sequence."""

    def __init__(self, heads, kv_heads, *, mix_values=True):
        super().__init__()
        if (
            type(heads) is not int or type(kv_heads) is not int or heads < 1 or kv_heads < 1
            or heads % kv_heads
        ):
            raise ValueError("Positive query heads must be divisible by KV heads")
        if type(mix_values) is not bool:
            raise ValueError("mix_values must be a bool")
        self.q_mix = nn.Parameter(torch.eye(heads))
        self.k_mix = nn.Parameter(torch.eye(kv_heads))
        self.v_mix = nn.Parameter(torch.eye(kv_heads)) if mix_values else None
        self.parameter_roles = {"q_mix": "head_mix", "k_mix": "head_mix", "v_mix": "head_mix"}

    @staticmethod
    def fuse(weight, mix):
        # Projection rows encode heads: [heads * head_width, input_width]
        # -> [heads, head_width * input_width]. mix[output_head, input_head]
        # contracts input_head while preserving head_channel/input_channel.
        # The square mix retains the number of heads; reshape restores weight.
        heads = mix.size(0)
        return (mix @ weight.reshape(heads, -1)).reshape_as(weight)

    @classmethod
    def project(cls, x, projection, mix):
        # Reading only .weight from an adapted projection would drop its delta.
        standard = isinstance(projection,
                              nn.Linear) and type(projection).forward is nn.Linear.forward
        role = isinstance(projection, RoleLinear) and type(projection).forward is RoleLinear.forward
        if (
            not (standard or role) or 'forward' in projection.__dict__
            or projection.bias is not None or projection._forward_hooks
            or projection._forward_pre_hooks
        ):
            raise ValueError(
                "Fused head mixing requires bias-free standard Linear projections without adapters or hooks"
            )
        # Mask raw projection coordinates before mixing heads. The fused matrix
        # can be dense even though disabled raw weights/gradients remain zero.
        weight = projection.weight
        if role and projection.weight_mask is not None:
            weight = weight.masked_fill(~projection.weight_mask, 0)

        # [..., input_width] @ fused_weight.T -> [..., heads * head_width].
        return F.linear(x, cls.fuse(weight, mix))

    def forward(self, x, query, key, value):
        # Query and KV projections keep their own head counts (possibly GQA).
        q = self.project(x, query, self.q_mix)
        k = self.project(x, key, self.k_mix)
        v = self.project(x, value, self.v_mix) if self.v_mix is not None else value(x)
        return q, k, v
