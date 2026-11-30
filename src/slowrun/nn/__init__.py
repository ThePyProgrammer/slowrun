"""Model-independent neural-network tensor operations.

Attention uses (batch, time, heads, dim) layout and PyTorch SDPA. Complete model
architectures belong to their recipe package; training objectives belong to
slowrun.training.losses.
"""

from .attention import flash_attn_func
from .norm import rms_norm
from .rotary import apply_rotary
from .normalization import RMSNorm
from .mlp import SquaredReLU, SwiGLU
from .position import RotaryEmbedding
from .head_mixing import HeadMixing

__all__ = ["apply_rotary", "flash_attn_func", "rms_norm", "RMSNorm",
           "RotaryEmbedding", "SquaredReLU", "SwiGLU", "HeadMixing"]
