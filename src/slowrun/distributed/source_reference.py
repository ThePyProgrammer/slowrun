"""Isolated definitions and coordinate mapping from the archived Tiny models."""

import ast
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.nn.attention import flash_attn_func
from .config import SOURCE_SHA256


def reference_model(repository, directory, spec, *, namespace=None, optimizer=False):
    """Execute only reviewed definitions, without importing the training entry point."""
    path = Path(repository) / 'scripts' / directory / 'train.py'
    if directory == 'current' and sha256_file(path) != SOURCE_SHA256:
        raise ValueError('Pinned Tiny source hash differs')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    wanted = {
        'norm', 'has_ve', 'apply_rotary_emb', 'CausalSelfAttention', 'MLP', 'Block',
        'CastedLinearT', 'GPT'
    }
    environment = dict(
        torch=torch,
        nn=nn,
        F=F,
        math=math,
        flash_attn=SimpleNamespace(flash_attn_func=flash_attn_func),
        print0=lambda *args: None,
        TRAIN_BACKPROP_ITERATIONS=1
    )
    if optimizer:
        if directory != 'current':
            raise ValueError('The optimizer reference requires the pinned current source')
        wanted |= {'adamw_step_fused', 'muon_step_fused', 'DistMuonAdamW'}
        coefficients = next(
            node.value for node in tree.body if isinstance(node, ast.Assign) and
            any(isinstance(t, ast.Name) and t.id == 'polar_express_coeffs' for t in node.targets)
        )
        environment['polar_express_coeffs'] = ast.literal_eval(coefficients)
    environment.update(namespace or {})
    nodes = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    for node in nodes:
        # The preflight can compile the extracted kernels explicitly for CUDA.
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), environment)
    attention = spec.block.attention
    xsa = next((op for op in attention.post_attention if isinstance(op, S.LearnableXSA)), None)
    config = SimpleNamespace(
        vocab_size=spec.vocab_size,
        n_embd=spec.width,
        n_layer=spec.depth,
        n_head=attention.heads,
        n_kv_head=attention.kv_heads or attention.heads,
        sequence_len=spec.context_length,
        window_pattern=attention.windows.pattern,
        dropout=attention.dropout,
        xsa_mode=xsa.layers if xsa else 'off',
        xsa_eps=1e-4,
        num_iterations=spec.topology.passes if isinstance(spec.topology, S.Recurrent) else 1
    )
    return environment['GPT'](config), environment


@dataclass(frozen=True)
class WeightPair:
    local: torch.Tensor
    source: torch.Tensor
    index: int | tuple[int, ...] | None = None
    transposed: bool = False

    def source_coordinate(self, tensor):
        if isinstance(self.index, tuple):
            return tensor[list(self.index)]
        return tensor if self.index is None else tensor[self.index]

    def update_source(self, value):
        if isinstance(self.index, tuple):
            self.source[list(self.index)] = value
        else:
            self.source_coordinate(self.source).copy_(value)

    def local_coordinate(self, tensor):
        return tensor.T if self.transposed else tensor


def copy_reference(reference, model):
    """Copy the same weights and keep the packed source parameter coordinates."""
    pairs = [
        WeightPair(model.embedding.weight, reference.transformer.wte.weight),
        WeightPair(
            model.head.weight,
            reference.lm_head.weight,
            transposed=type(reference.lm_head).__name__ == 'CastedLinearT'
        )
    ]
    for index, block in enumerate(model.blocks):
        original = reference.transformer.h[index]
        for name in ('c_q', 'c_k', 'c_v', 'c_proj'):
            pairs.append(
                WeightPair(
                    getattr(block.attention, name).weight,
                    getattr(original.attn, name).weight
                )
            )
        for name in ('c_fc', 'c_gate', 'c_proj'):
            if hasattr(block.mlp, name):
                pairs.append(
                    WeightPair(getattr(block.mlp, name).weight,
                               getattr(original.mlp, name).weight)
                )
        pairs.extend(
            (
                WeightPair(block.residual.scale, reference.resid_lambdas, index),
                WeightPair(block.residual.anchor_scale, reference.x0_lambdas, index)
            )
        )
        value = block.attention.value_residual
        if value is not None:
            pairs.extend(
                (
                    WeightPair(value.projection.weight, reference.ve_projs[str(index)].weight),
                    WeightPair(value.gate.weight, original.attn.ve_gate.weight)
                )
            )
        for operation in block.attention.post_attention:
            if type(operation).__name__ == 'HeadGate':
                pairs.append(WeightPair(operation.gate.weight, original.attn.attn_gate.weight))
            else:
                pairs.append(WeightPair(operation.alpha, reference.xsa_alphas, index))
    if model.execution.skip_weights is not None:
        order = tuple(model.spec.depth // 2 - 1 - source for source, _ in model.execution.pairs)
        pairs.append(WeightPair(model.execution.skip_weights, reference.skip_weights, order))
    with torch.no_grad():
        for pair in pairs:
            pair.local_coordinate(pair.local).copy_(pair.source_coordinate(pair.source))
    return pairs
