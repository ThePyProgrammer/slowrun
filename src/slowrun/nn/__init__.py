"""Model-independent neural-network tensor operations.

Attention uses (batch, time, heads, dim) layout and PyTorch SDPA. Complete model
architectures belong to their recipe package; training objectives belong to
slowrun.training.losses.
"""

from .attention import flash_attn_func
from .norm import rms_norm
from .rotary import apply_rotary

__all__ = ["apply_rotary", "flash_attn_func", "rms_norm"]
