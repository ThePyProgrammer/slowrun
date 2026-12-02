"""Portable Muon and AdamW updates with explicit parameter groups.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import torch

POLAR_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def muon_direction(
    grads, momentum_buffer, variance_buffer, momentum, row_equilibrate=False, mask=None
):
    # grads/momentum/mask use [rows, columns], one physical parameter matrix.
    # The coordinate mask is applied before momentum and again after polar.
    if mask is not None:
        grads = grads.masked_fill(~mask, 0)
        momentum_buffer.masked_fill_(~mask, 0)

    momentum_buffer.lerp_(grads, 1 - momentum)
    g = grads.lerp(momentum_buffer, momentum)
    if row_equilibrate:
        # [rows, 1] row norms broadcast over columns; dtype follows the gradient.
        g = g / g.float().norm(dim=-1, keepdim=True).clamp_min(1e-7).to(g.dtype)

    native_bf16 = g.device.type == "cuda" and torch.cuda.is_bf16_supported()
    x = g.to(torch.bfloat16 if native_bf16 else torch.float32)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFFS:
        if x.size(-2) > x.size(-1):
            # Tall: [columns, rows] @ [rows, columns] -> [columns, columns].
            gram = x.mT @ x
            x = a * x + x @ (b * gram + c * (gram @ gram))
        else:
            # Wide/square: use [rows, rows] and multiply from the left instead.
            gram = x @ x.mT
            x = a * x + (b * gram + c * (gram @ gram)) @ x

    # Variance uses the FP32 masked direction, including disabled zeros.
    g = x.float()
    if mask is not None:
        g.masked_fill_(~mask, 0)
    dim = -1 if g.size(-2) >= g.size(-1) else -2
    # Tall/square -> [rows, 1]; wide -> [1, columns]. keepdim retains the
    # broadcast axis, so variance is an aggregate rather than a coordinate mask.
    v = g.square().mean(dim=dim, keepdim=True)
    count = g.size(dim)
    old_norm = (v.sum((-2, -1), keepdim=True) * count).sqrt()
    variance_buffer.lerp_(v, 0.05)
    scale = variance_buffer.clamp_min(1e-10).rsqrt()
    new_norm = (v * count * scale.square()).sum((-2, -1), keepdim=True).sqrt()

    # Broadcast the reduced scale back over the matrix, then preserve its
    # pre-scaling Frobenius norm. Both norms have shape [1, 1].
    return g * scale * old_norm / new_norm.clamp_min(1e-10)


class MuonAdamW(torch.optim.Optimizer):
    """Single-device version; FP32 states, no mandatory NCCL or fused compilation."""

    def __init__(self, groups, *, row_equilibrate=False, parameter_masks=None):
        groups = [dict(group, params=list(group["params"])) for group in groups]
        for group in groups:
            if group["kind"] not in ("adamw", "muon"):
                raise ValueError("Optimizer group kind must be adamw or muon")
            if group["kind"] == "muon" and any(p.ndim != 2 for p in group["params"]):
                raise ValueError("Muon requires matrix parameters")
            group.setdefault("row_equilibrate", row_equilibrate)
        super().__init__(groups, {"row_equilibrate": row_equilibrate})
        self.parameter_masks = dict(parameter_masks or {})
        self._mask_hashes = {}
        if self.parameter_masks:
            from slowrun.models.sparsity import mask_hash
            owned = [id(p) for group in self.param_groups for p in group['params']]
            if (
                len(owned) != len(set(owned))
                or any(id(p) not in owned for p in self.parameter_masks)
            ):
                raise ValueError('Masked optimizer parameters must have one original owner')
            for p, mask in self.parameter_masks.items():
                if (
                    mask.dtype != torch.bool or mask.shape != p.shape or mask.device != p.device
                    or p.device.type != 'cpu' or p.dtype != torch.float32
                ):
                    raise ValueError(
                        'Masked optimizer needs matching CPU boolean masks and FP32 parameters'
                    )
                self._mask_hashes[p] = mask_hash(mask)
            self.enforce_masks()

    @torch.no_grad()
    def enforce_masks(self):
        if not self.parameter_masks:
            return
        from slowrun.models.sparsity import mask_hash
        for p, mask in self.parameter_masks.items():
            if (
                mask.dtype != torch.bool or mask.shape != p.shape
                or mask_hash(mask) != self._mask_hashes[p]
            ):
                raise ValueError('Optimizer fixed mask changed shape, dtype or topology')

        # Full-shaped coordinate states are masked; reduced Muon variance is
        # deliberately absent because it summarizes whole rows/columns.
        for p, mask in self.parameter_masks.items():
            p.masked_fill_(~mask, 0)
            if p.grad is not None:
                p.grad.masked_fill_(~mask, 0)
            for key in ('momentum', 'm', 'v'):
                value = self.state.get(p, {}).get(key)
                if isinstance(value, torch.Tensor) and value.shape == p.shape:
                    value.masked_fill_(~mask, 0)

    def load_state_dict(self, state_dict):
        result = super().load_state_dict(state_dict)
        self.enforce_masks()
        return result

    @torch.no_grad()
    def step(self, closure=None):
        self.enforce_masks()
        try:
            return self._step(closure)
        finally:
            self.enforce_masks()

    @torch.no_grad()
    def _step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
            self.enforce_masks()

        for group in self.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            if not active:
                continue
            lr, wd = group["lr"], group["weight_decay"]
            if group["kind"] == "adamw":
                beta1, beta2 = group["betas"]
                for p in active:
                    # Adam moments match p's full shape; the clock advances
                    # only for parameters with a gradient in this update.
                    state = self.state[p]
                    if not state:
                        state.update(
                            step=0,
                            m=torch.zeros_like(p, dtype=torch.float32),
                            v=torch.zeros_like(p, dtype=torch.float32)
                        )
                    state["step"] += 1

                    grad = p.grad.float()
                    state["m"].lerp_(grad, 1 - beta1)
                    state["v"].lerp_(grad.square(), 1 - beta2)
                    denom = (state["v"] / (1 - beta2 ** state["step"])).sqrt().add_(1e-10)

                    p.mul_(1 - lr * wd)
                    p.addcdiv_(state["m"], denom, value=-lr / (1 - beta1 ** state["step"]))
            else:
                # State belongs to each parameter, so unused parameters are never decayed.
                for p in active:
                    state = self.state[p]
                    if not state:
                        # Momentum is [rows, columns]. Variance keeps the
                        # reduced axis length one for later broadcasting.
                        dim = -1 if p.size(-2) >= p.size(-1) else -2
                        shape = list(p.shape)
                        shape[dim] = 1
                        state.update(
                            momentum=torch.zeros_like(p, dtype=torch.float32),
                            variance=torch.zeros(shape, device=p.device)
                        )

                    mask = self.parameter_masks.get(p)
                    g = muon_direction(
                        p.grad.float(),
                        state["momentum"],
                        state["variance"],
                        group["momentum"],
                        group["row_equilibrate"],
                        mask=mask
                    )

                    rate = lr * max(1, p.size(-2) / p.size(-1)) ** 0.5
                    cautious = (g * p) >= 0
                    p.sub_(rate * g + rate * wd * p * cautious)
        return loss
