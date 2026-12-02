import torch
import torch.nn.functional as F


def rms_norm(x):
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.size(-1), ))
    # Normalize the last feature axis in FP32: x / sqrt(mean(x^2) + eps).
    # keepdim preserves a singleton feature axis for broadcasting back to x.
    return (
        x.float()
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps)
    ).to(x.dtype)
