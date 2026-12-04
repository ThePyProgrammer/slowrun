"""Fixed topology with dense execution; an adaptation of sparse training, not DST.

Research: Wu et al., arXiv:2606.01155v1, §3.1/appendixC/F. The source uses
Adam/prune-regrow; local masks and post-polar Muon semantics are separately defined.
"""

import hashlib
import json
import math
from time import perf_counter

import torch

from .parameters import RoleLinear, parameter_info


def enabled(spec):
    policy = getattr(spec, 'sparsity', None)
    return policy is not None and policy.rate > 0


def mask_hash(mask):
    return hashlib.sha256(
        json.dumps(list(mask.shape)).encode() + mask.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def mask_seed(seed, name, shape):
    key = json.dumps(['fixed-sparsity-v1', seed, name, list(shape)], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % 2 ** 63


def masked_parameters(model):
    result = {}
    for module in model.modules():
        if isinstance(module, RoleLinear) and module.weight_mask is not None:
            if module.weight in result:
                raise ValueError('Selected shared parameters need one authoritative mask')
            result[module.weight] = module.weight_mask
    return result


@torch.no_grad()
def install_fixed_masks(model, policy):
    start = perf_counter()
    policy.validate()
    if policy.rate == 0:
        return

    selected = [info for info in parameter_info(model) if info.role in policy.roles]
    if not selected:
        raise ValueError('Fixed sparsity selected no projection matrices')
    # Validate ownership before any buffer/weight mutation.
    for info in selected:
        if len(info.aliases) != 1 or info.parameter.ndim != 2:
            raise ValueError(
                'Selected shared parameters need one authoritative mask; manual projection sharing is unsupported'
            )
        owner, _, local = info.name.rpartition('.')
        module = model.get_submodule(owner)
        if (
            not isinstance(module, RoleLinear) or local != 'weight'
            or module.weight_mask is not None
        ):
            raise ValueError('Fixed sparsity requires previously unmasked RoleLinear weights')

    # Select flat physical coordinates, then restore each matrix's [rows, cols] mask.
    for info in selected:
        owner = info.name.rpartition('.')[0]
        module = model.get_submodule(owner)
        p = info.parameter
        dropped = math.floor(policy.rate * p.numel())
        seed = mask_seed(policy.seed, info.name, p.shape)
        if p.is_meta:
            mask = torch.empty_like(p, dtype=torch.bool)
        else:
            if p.device.type != 'cpu' or p.dtype != torch.float32:
                raise ValueError('Fixed sparsity reference requires CPU FP32 parameters')
            mask = torch.ones(p.numel(), dtype=torch.bool, device='cpu')
            if dropped:
                mask[torch.randperm(
                    p.numel(),
                    generator=torch.Generator(device='cpu').manual_seed(seed),
                    device='cpu'
                )[:dropped]] = False
            mask = mask.view_as(p)
        module.weight_mask = mask
        module._fixed_dropped = dropped
        module._fixed_seed = seed
        module._fixed_mask_hash = None if p.is_meta else mask_hash(mask)
        p.masked_fill_(~mask, 0)
    model._fixed_mask_preparation_seconds = perf_counter() - start


@torch.no_grad()
def enforce_fixed_masks(model):
    for p, mask in masked_parameters(model).items():
        p.masked_fill_(~mask, 0)


def validate_fixed_masks(model, values=None, *, state_dict=False):
    """Reject changed topology or hidden inactive values before loading/writing."""
    for name, module in model.named_modules(remove_duplicate=False):
        if not isinstance(module, RoleLinear) or module.weight_mask is None:
            continue
        mask = module.weight_mask
        prefix = name + '.' if name else ''
        if mask.is_meta:
            continue
        if (
            mask.dtype != torch.bool or mask.shape != module.weight.shape
            or mask_hash(mask) != module._fixed_mask_hash
        ):
            raise ValueError('Fixed mask changed dtype, shape or immutable topology')
        if values is None:
            weight = module.weight
        else:
            if state_dict:
                key = prefix + 'weight_mask'
                if (
                    key not in values or values[key].dtype != torch.bool
                    or values[key].shape != mask.shape
                    or mask_hash(values[key]) != module._fixed_mask_hash
                ):
                    raise ValueError(
                        'Checkpoint fixed mask is missing or differs from declared topology'
                    )
            if prefix + 'weight' not in values:
                raise ValueError('Masked weight is missing from loaded values')
            weight = values[prefix + 'weight']
        if weight.shape != mask.shape or torch.any(weight.detach()[~mask] != 0):
            raise ValueError('Inactive fixed-mask weights must remain exactly zero')


def sparsity_report(model):
    total = sum(p.numel() for p in model.parameters())
    inactive = eligible = 0
    masks = []
    for name, module in model.named_modules():
        if not isinstance(module, RoleLinear) or module.weight_mask is None:
            continue
        p, mask = module.weight, module.weight_mask
        inactive += module._fixed_dropped
        eligible += p.numel()
        masks.append(
            dict(
                parameter=(name + '.' if name else '') + 'weight',
                shape=list(p.shape),
                inactive=module._fixed_dropped,
                active=p.numel() - module._fixed_dropped,
                seed=module._fixed_seed,
                sha256=None if mask.is_meta else mask_hash(mask)
            )
        )
    meta = any(p.is_meta for p in model.parameters())
    mask_bytes = sum(m.numel() * m.element_size() for m in masked_parameters(model).values())
    return dict(
        total_parameters=total,
        structural_active_parameters=total - inactive,
        eligible_parameters=eligible,
        inactive_parameters=inactive,
        mask_buffer_bytes=0 if meta else mask_bytes,
        logical_mask_buffer_bytes=mask_bytes,
        metadata_only=meta,
        actual_nonzero_parameters=None
        if meta else sum(int(torch.count_nonzero(p)) for p in model.parameters()),
        masks=masks,
        preparation_seconds=getattr(model, '_fixed_mask_preparation_seconds', 0.0),
        execution='dense kernels and full-shaped parameter/optimizer storage; active capacity is not FLOP/time savings'
    )
