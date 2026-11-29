import torch
import torch.nn.functional as F

def rms_norm(x):
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.size(-1),))
    # x * sqrt(mean(x^2) + eps)
    return (
        x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + 
            torch.finfo(x.dtype).eps
        )
    ).to(x.dtype)