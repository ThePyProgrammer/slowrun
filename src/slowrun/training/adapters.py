"""Temporary LoRA projection adapters using the ordinary model forward path."""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):

    def __init__(self, base, rank, *, seed=42):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        generator = torch.Generator(device=base.weight.device).manual_seed(seed)
        self.A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device,
                        dtype=base.weight.dtype).uniform_(
                            -1 / math.sqrt(base.in_features),
                            1 / math.sqrt(base.in_features),
                            generator=generator
                        )
        )
        self.B = nn.Parameter(
            torch.zeros(
                base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype
            )
        )
        self.parameter_roles = {"A": "adapter", "B": "adapter"}

    @property
    def weight(self):
        return self.base.weight

    @property
    def vocab_size(self):
        return self.base.vocab_size

    @property
    def softcap(self):
        return self.base.softcap

    def forward(self, x, *, padded=False):
        # [..., in_features] -> [..., rank] -> [..., out_features]; no dense delta is formed.
        delta = F.linear(F.linear(x, self.A), self.B)
        if hasattr(self.base, "vocab_size"):
            # The readout must add its adapter before softcapping and slicing.
            logits = (F.linear(x, self.base.weight) + delta).float()
            if self.base.softcap is not None:
                logits = self.base.softcap * torch.tanh(logits / self.base.softcap)
            return logits if padded else logits[..., :self.base.vocab_size]
        return self.base(x) + delta


@contextmanager
def lora_adapters(model, rank=8, *, seed=42, roles=("projection", "output_projection", "readout")):
    """Freeze base weights, attach adapters, then restore modules and grad flags.

    One context per document ensures independent TTT state. Initial adapter
    randomness uses local generators and does not alter the global RNG stream.
    """
    if getattr(model, "_adapters_active", False):
        raise ValueError("Nested adapter contexts are not supported")
    originals, flags, adapters = [], [(p, p.requires_grad) for p in model.parameters()], []
    candidates = []
    for name, module in model.named_modules():
        declarations = getattr(module, "parameter_roles", {})
        if isinstance(module,
                      nn.Linear) and isinstance(declarations,
                                                dict) and declarations.get("weight") in roles:
            candidates.append((name, module))
    # Discover replacements before mutation; finally restores modules and requires_grad flags.
    try:
        model._adapters_active = True
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        for index, (name, module) in enumerate(candidates):
            parent_name, _, local = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            wrapper = LoRALinear(module, rank, seed=seed + index)
            originals.append((parent, local, module))
            setattr(parent, local, wrapper)
            adapters.extend((wrapper.A, wrapper.B))
        if not adapters:
            raise ValueError("No projections match the requested adapter roles")
        yield adapters
    finally:
        for parent, name, module in reversed(originals):
            setattr(parent, name, module)
        for parameter, enabled in flags:
            parameter.requires_grad_(enabled)
        model._adapters_active = False
