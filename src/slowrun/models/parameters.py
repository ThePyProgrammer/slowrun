"""Semantic parameter roles used by initialization and optimizer policies."""

from dataclasses import dataclass

from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ParameterInfo:
    name: str
    parameter: nn.Parameter
    role: str
    aliases: tuple[str, ...]
    scope: str = ""


class RoleLinear(nn.Linear):

    def __init__(self, in_features, out_features, *, role="projection", bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.parameter_roles = {"weight": role, "bias": "bias"}
        self.register_buffer('weight_mask', None)

    def forward(self, inputs):
        # Mask physical [out_features, in_features] coordinates before F.linear contracts inputs.
        if self.weight_mask is None:
            return super().forward(inputs)
        return F.linear(inputs, self.weight.masked_fill(~self.weight_mask, 0), self.bias)


def parameter_info(model):
    """Resolve each unique parameter once, including aliases from tied weights.

    Custom modules may declare parameter_roles = {'local_name': 'role'}. Standard
    Linear, Embedding, and LayerNorm modules have sensible fallback roles. Bare
    custom parameters require a declaration rather than guessing from their name.
    """
    found, scopes = {}, {}
    for module_name, module in model.named_modules():
        parent = module_name.rpartition(".")[0]
        scope = getattr(module, "parameter_scope", scopes.get(parent, ""))
        scopes[module_name] = scope
        declarations = getattr(module, "parameter_roles", {})
        if callable(declarations):
            declarations = declarations()
        for local_name, parameter in module.named_parameters(recurse=False):
            name = f"{module_name}.{local_name}" if module_name else local_name
            role = declarations.get(local_name)
            if role is None:
                if isinstance(module, nn.Linear):
                    role = "projection" if local_name == "weight" else "bias"
                elif isinstance(module, nn.Embedding):
                    role = "embedding"
                elif isinstance(module, nn.LayerNorm):
                    role = "norm" if local_name == "weight" else "bias"
                else:
                    raise ValueError(f"Declare a parameter role for {name}")
            item = found.setdefault(id(parameter), [name, parameter, set(), [], scope])
            item[2].add(role)
            item[3].append(name)

    # Resolve roles once per parameter identity, preserving aliases from tied weights.
    result = []
    for name, parameter, roles, aliases, scope in found.values():
        if roles == {"embedding", "readout"}:
            role = "tied_embedding"
        elif len(roles) == 1:
            role = next(iter(roles))
        else:
            raise ValueError(f"Conflicting roles for shared parameter {name}: {roles}")
        result.append(ParameterInfo(name, parameter, role, tuple(aliases), scope))
    return result
