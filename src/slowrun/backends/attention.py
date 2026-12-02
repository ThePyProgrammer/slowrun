"""Attention kernels use B,T,H,D tensors and explicit masking metadata."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from slowrun.nn.attention import flash_attn_func


class SDPA:
    name = "sdpa"
    supports_documents = True

    def __call__(self, q, k, v, *, window_size=(-1, -1), document_ids=None):
        if document_ids is None:
            return flash_attn_func(q, k, v, causal=True, window_size=window_size)
        # q/k/v: [batch, time, heads, feature]; queries may have more heads than k/v.
        # distance: [query_time, key_time]; mask: [batch, 1, query_time, key_time]
        # broadcasts over query heads and admits only causal keys in the same real document.
        length = q.size(1)
        row = torch.arange(length, device=q.device)
        distance = row[:, None] - row[None, :]
        mask = distance >= 0
        if window_size[0] >= 0:
            mask = mask & (distance <= window_size[0])
        mask = mask[None] & (document_ids[:, :, None] == document_ids[:, None, :])
        mask = mask & (document_ids[:, :, None] >= 0) & (document_ids[:, None, :] >= 0)
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask[:, None],
            enable_gqa=q.size(2) != k.size(2),
        )
        return result.transpose(1, 2)


class FlashAttention3:
    """Optional Hopper backend, including document-segmented varlen attention.

    Install the upstream `kernels` package separately. Explicit selection raises
    on unsupported devices instead of changing the requested backend silently.
    """

    name = "fa3"
    supports_documents = True

    def __init__(self):
        self._kernels = {}

    def __call__(self, q, k, v, *, window_size=(-1, -1), document_ids=None):
        if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] != 9:
            raise RuntimeError("FA3 requires a Hopper CUDA device; select backend='sdpa' here")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("FA3 requires FP16/BF16 inputs; use CUDA autocast")
        index = q.device.index
        if index not in self._kernels:
            try:
                from kernels import get_kernel
            except ImportError as error:
                raise RuntimeError("FA3 requires the optional 'kernels' package") from error
            with torch.cuda.device(q.device):
                self._kernels[index] = get_kernel("kernels-community/flash-attn3", version=1)
        kernel = self._kernels[index]
        if document_ids is None:
            return kernel.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        if (document_ids < 0).any():
            raise ValueError("FA3 varlen inputs must be packed without padding documents")
        # Every batch row starts a new segment even if document IDs are reused.
        boundaries = torch.ones_like(document_ids, dtype=torch.bool)
        boundaries[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
        starts = boundaries.flatten().nonzero().flatten()
        cu = torch.cat((starts, starts.new_tensor([document_ids.numel()]))).to(torch.int32)
        maximum = int((cu[1:] - cu[:-1]).max())
        # Flatten [batch, time, heads, feature] to [packed_tokens, heads, feature].
        # cu holds cumulative segment offsets, including the terminal packed-token count.
        result = kernel.flash_attn_varlen_func(
            *(tensor.flatten(0, 1) for tensor in (q, k, v)),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=maximum,
            max_seqlen_k=maximum,
            causal=True,
            window_size=window_size,
        )
        return result.reshape(q.shape)


def resolve_backend(backend):
    if backend == "sdpa":
        return SDPA()
    if backend == "fa3":
        return FlashAttention3()
    if isinstance(backend, str) or not callable(backend):
        raise ValueError("Backend must be 'sdpa', 'fa3', or a callable attention backend")
    return backend
