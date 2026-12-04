"""Normalization modules and the width-inferred normalization factory."""

import torch
from torch import nn
from torch.nn import functional as F

from slowrun import specs as S


class RMSNorm(nn.Module):

    def __init__(self, width, affine=False, eps=None):
        super().__init__()
        self.width, self.eps = width, eps
        self.weight = nn.Parameter(torch.ones(width)) if affine else None
        self.parameter_roles = {"weight": "norm"}

    def forward(self, x):
        # Normalize only the last width axis; optional [width] weights broadcast over tokens.
        return F.rms_norm(x, (self.width, ), self.weight, self.eps)


def build_norm(spec, width):
    if spec is None:
        return nn.Identity()
    if isinstance(spec, S.RMSNorm):
        return RMSNorm(width, spec.affine, spec.eps)
    if isinstance(spec, S.LayerNorm):
        return nn.LayerNorm(width, eps=spec.eps, elementwise_affine=spec.affine)
    module = spec(width)
    if not isinstance(module, nn.Module):
        raise TypeError("A normalization factory must return an nn.Module")
    return module
