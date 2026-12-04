"""Optional upstream FP8 MTP objective; CUDA/Triton compilation is lazy."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import torch

from slowrun.training.objectives import SharedHeadMTP


@lru_cache(maxsize=None)
def _load_kernel(device_index):
    # The upstream compiled CUDA function belongs to a device context. Cache a
    # separate module per device rather than reusing cuda:0's compiled handle.
    name = f"slowrun.backends._tiny_fp8_device_{device_index}"
    spec = importlib.util.spec_from_file_location(
        name,
        Path(__file__).with_name("_tiny_fp8_kernels.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        with torch.cuda.device(device_index):
            spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


class FP8SharedHeadMTP(SharedHeadMTP):
    """Pinned source's approximate FP8 path, restricted to its supported contract.

    Requires Hopper, Triton, 50304 padded vocabulary entries, a softcapped head,
    and a uniform unmasked reduction. Use the portable objective for CPU tests,
    document-bounded MTP, ignored labels, or masked losses.
    """

    def __init__(self, weights, *, alignment="upstream_flat"):
        super().__init__(weights, alignment=alignment)
        if alignment != "upstream_flat":
            raise ValueError("The source FP8 kernel supports only upstream_flat alignment")

    def __call__(self, model, tokens, targets, *, loss_mask=None, **kwargs):
        if loss_mask is not None:
            raise ValueError(
                "The source FP8 weight-gradient kernel requires uniform loss reduction"
            )
        return super().__call__(model, tokens, targets, **kwargs)

    def token_losses(self, model, tokens, targets, **kwargs):
        if tokens.device.type != "cuda" or torch.cuda.get_device_capability(tokens.device)[0] != 9:
            raise RuntimeError(
                "FP8 MTP requires a Hopper CUDA device; use objective backend='torch'"
            )
        if model.head.weight.shape[0] != 50304 or model.head.softcap is None:
            raise ValueError("The source FP8 objective requires a 50304-entry softcapped readout")
        if (targets < 0).any():
            raise ValueError("The source FP8 objective does not support ignored labels")

        # [B, T, width] -> [B*T, width]; the mirror contracts [width, 50304] weights.
        # Its shared-head offsets follow flattened anchor order, including row boundaries.
        hidden = model.forward_features(tokens, **kwargs)
        try:
            kernel = _load_kernel(tokens.device.index)
        except ImportError as error:
            raise RuntimeError(
                "FP8 MTP requires optional Triton and a compatible CUDA toolchain"
            ) from error
        losses = kernel.FusedSoftcappedCrossEntropy.apply(
            hidden.flatten(0, 1).contiguous(),
            targets.flatten().contiguous(),
            hidden.new_tensor(self.weights, dtype=torch.float32),
            model.head.weight.T.contiguous(),
            100 / 448,
            1.6 / 448,
            0.75 / 448,
            1.0,
            model.head.softcap,
        )
        return losses.view_as(targets)
