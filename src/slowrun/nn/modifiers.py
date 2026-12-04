"""Attention value injection, key shifts, XSA, and output gates.

Adapted from scripts/{04_attention_gating,06_partial_rope_key_offset,
11_learnable_xsa,current}/train.py; see slowrun/THIRD_PARTY_NOTICES.
"""

import torch
from torch import nn

from slowrun.models.parameters import RoleLinear


class ValueResidual(nn.Module):

    def __init__(self, width, kv_heads, head_dim, spec):
        super().__init__()
        self.channels, self.kv_heads, self.head_dim = spec.channels, kv_heads, head_dim
        self.projection = RoleLinear(width, kv_heads * head_dim, role="value_projection")
        self.gate = RoleLinear(spec.channels, kv_heads, role="value_gate")
        nn.init.zeros_(self.gate.weight)

    def forward(self, v, x, anchor):
        # x/anchor: [batch, time, width]; gate: [batch, time, kv_heads].
        # Add one gated anchor value per head, broadcasting over head_dim.
        gate = 2 * torch.sigmoid(self.gate(x[..., :self.channels]))
        return v + gate[
            ..., None] * self.projection(anchor).view(*x.shape[:2], self.kv_heads, self.head_dim)


def shift_keys(k, start, document_ids=None):
    # k: [batch, time, kv_heads, head_dim]; only the feature tail shifts in time.
    tail = k[..., start:]
    shifted = torch.cat((tail[:, :1], tail[:, :-1]), dim=1)
    if document_ids is not None:
        # [batch, time, 1, 1] boundaries prevent borrowing a previous document's key.
        boundary = torch.ones_like(document_ids, dtype=torch.bool)
        boundary[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
        shifted = torch.where(boundary[:, :, None, None], tail, shifted)
    return torch.cat((k[..., :start], shifted), dim=-1)


class LearnableXSA(nn.Module):

    def __init__(self, heads, spec):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((heads, ), float(spec.initial)))
        self.parameter_roles = {"alpha": "xsa"}
        self.eps, self.stable = spec.eps, spec.stable

    def forward(self, y, v, x):
        # y: [batch, time, query_heads, value_dim]; expand grouped values to query heads.
        if y.size(2) != v.size(2):
            v = v.repeat_interleave(y.size(2) // v.size(2), dim=2)

        # Normalize each head's value vector; both reductions retain a singleton value axis.
        squared_norm = v.square().sum(-1, keepdim=True)
        denominator = (
            squared_norm.clamp_min(self.eps ** 2).sqrt()
            if self.stable else squared_norm.sqrt().clamp_min(self.eps)
        )
        unit = v / denominator
        coefficient = (y * unit).sum(-1, keepdim=True) * self.alpha.tanh().to(y.dtype
                                                                              )[None, None, :, None]
        return y - coefficient * unit


class HeadGate(nn.Module):

    def __init__(self, heads, spec):
        super().__init__()
        self.channels = spec.channels
        self.gate = RoleLinear(spec.channels, heads, role="head_gate")
        nn.init.constant_(self.gate.weight, spec.initial)

    def forward(self, y, v, x):
        # The [batch, time, heads, 1] gate scales each output head's whole value vector.
        return y * self.gate(x[..., :self.channels]).sigmoid()[..., None]
