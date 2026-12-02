"""Build optimizers by semantic role, without knowing the model's member names."""

from collections import defaultdict
import math

from .config import OptimizerSpec
from .optim import MuonAdamW


def build_parameter_groups(model, spec=None):
    spec = spec or OptimizerSpec()
    if not math.isfinite(spec.head_mix_lr) or spec.head_mix_lr < 0:
        raise ValueError("Head mixing learning rate must be finite and nonnegative")
    if (
        min(spec.matrix_lr, spec.embedding_lr, spec.readout_lr, spec.scalar_lr, spec.weight_decay)
        < 0 or spec.lr_multiplier <= 0
    ):
        raise ValueError(
            "Learning rates/weight decay must be nonnegative and LR multiplier positive"
        )

    buckets = defaultdict(list)
    for info in model.parameter_info():
        p, role = info.parameter, info.role
        if not p.requires_grad:
            continue
        betas, wd = (0.8, 0.95), 0.0
        if role in ("projection", "output_projection", "value_projection"):
            if p.ndim != 2:
                raise ValueError(f"Muon projection {info.name} must be a matrix")
            kind, lr, wd = "muon", spec.matrix_lr, spec.weight_decay
        elif role in ("embedding", "tied_embedding", "readout"):
            kind, lr, wd = "adamw", (
                spec.readout_lr if role == "readout" else spec.embedding_lr
            ), spec.weight_decay
        else:
            kind, lr = "adamw", spec.scalar_lr
            if role in ("residual_scale", "skip"):
                lr *= 0.01
            elif role == "anchor_scale":
                betas = (0.96, 0.95)
            elif role == "head_gate":
                betas = (0.9, 0.99)
            elif role == "xsa":
                betas = (0.9, 0.95)
            elif role == "value_gate":
                # The upstream small value gate is included with the Muon matrices.
                kind, lr, wd = "muon", spec.matrix_lr, spec.weight_decay
            elif role == "head_mix":
                kind, lr, wd = "adamw", spec.head_mix_lr, 0.0
            elif role not in ("norm", "bias", "adapter"):
                raise ValueError(f"Unknown optimizer role {role!r} for {info.name}")
        rate = lr if role == "head_mix" else lr * spec.lr_multiplier
        buckets[
            (kind, rate, wd, betas, tuple(p.shape) if kind == "muon" else
             (), role == "head_mix")].append(p)
    # Group Muon matrices by physical shape; parameter objects/role ownership
    # remain unchanged for both portable and distributed optimizer consumers.
    groups = [
        dict(
            kind=kind,
            params=params,
            lr=lr,
            initial_lr=lr,
            weight_decay=wd,
            initial_wd=wd,
            betas=betas,
            momentum=0.95,
            **({
                "role": "head_mix"
            } if head_mix else {})
        ) for (kind, lr, wd, betas, _, head_mix), params in buckets.items()
    ]
    assigned = [id(p) for group in groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(assigned) != len(set(assigned)) or set(assigned) != expected:
        raise ValueError("Optimizer roles must assign each trainable parameter exactly once")
    return groups


def build_optimizer(model, spec=None):
    spec = spec or OptimizerSpec()
    groups = build_parameter_groups(model, spec)
    from slowrun.models.sparsity import masked_parameters, validate_fixed_masks
    validate_fixed_masks(model)
    return MuonAdamW(
        groups, row_equilibrate=spec.row_equilibrate, parameter_masks=masked_parameters(model)
    )
