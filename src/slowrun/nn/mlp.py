"""Interchangeable feed-forward modules with upstream hidden-width rounding."""

import math

from torch import nn
from torch.nn import functional as F

from slowrun import specs as S
from slowrun.models.parameters import RoleLinear


class SquaredReLU(nn.Module):
    parameter_scope = "mlp"

    def __init__(self, width, hidden, bias=False):
        super().__init__()
        self.c_fc = RoleLinear(width, hidden, bias=bias)
        self.c_proj = RoleLinear(hidden, width, role="output_projection", bias=bias)

    def forward(self, x):
        # Each token independently maps [..., width] -> [..., hidden] -> [..., width].
        return self.c_proj(F.relu(self.c_fc(x)).square())


class SwiGLU(nn.Module):
    parameter_scope = "mlp"

    def __init__(self, width, hidden, bias=False):
        super().__init__()
        self.c_gate = RoleLinear(width, hidden, bias=bias)
        self.c_fc = RoleLinear(width, hidden, bias=bias)
        self.c_proj = RoleLinear(hidden, width, role="output_projection", bias=bias)

    def forward(self, x):
        # Both projections are [..., hidden]; the gate multiplies features elementwise.
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


def build_mlp(spec, width):
    if isinstance(spec, (S.SquaredReLU, S.SwiGLU)):
        # Truncate before rounding, matching the original 8 * width // 3 formula.
        hidden = spec.round_to * math.ceil(int(width * spec.hidden_ratio) / spec.round_to)
        if hidden < 1:
            raise ValueError("MLP hidden width must be positive")
        cls = SwiGLU if isinstance(spec, S.SwiGLU) else SquaredReLU
        return cls(width, hidden, spec.bias)
    module = spec(width)
    if not isinstance(module, nn.Module):
        raise TypeError("An MLP factory must return an nn.Module")
    module.parameter_scope = "mlp"
    return module
