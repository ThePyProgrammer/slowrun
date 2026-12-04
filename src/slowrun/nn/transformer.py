"""Composable attention and pre-normalized decoder blocks."""

import torch
from torch import nn

from slowrun import specs as S
from slowrun.models.parameters import RoleLinear
from slowrun.models.validation import selected, window_size

from .mlp import build_mlp
from .head_mixing import HeadMixing
from .modifiers import HeadGate, LearnableXSA, ValueResidual, shift_keys
from .normalization import build_norm
from .position import RotaryEmbedding


class Attention(nn.Module):
    parameter_scope = "attention"

    def __init__(self, width, context_length, depth, index, spec, backend):
        super().__init__()
        self.heads = spec.heads
        self.kv_heads = spec.heads if spec.kv_heads is None else spec.kv_heads
        self.head_dim = width // self.heads
        self.backend = backend

        self.c_q = RoleLinear(width, width)
        self.c_k = RoleLinear(width, self.kv_heads * self.head_dim)
        self.c_v = RoleLinear(width, self.kv_heads * self.head_dim)
        self.c_proj = RoleLinear(width, width, role="output_projection")
        self.head_mixing = (
            HeadMixing(self.heads, self.kv_heads, mix_values=spec.head_mixing.mix_values)
            if spec.head_mixing is not None else None
        )
        self.q_norm = build_norm(spec.qk_norm, self.head_dim)
        self.k_norm = build_norm(spec.qk_norm, self.head_dim)
        self.position = RotaryEmbedding(
            self.head_dim, context_length, spec.position
        ) if spec.position else None
        self.window, long = window_size(spec, index, depth, context_length)
        self.training_window = None
        self.key_shift = (
            int(self.head_dim * spec.key_shift.start_fraction)
            if spec.key_shift and selected(spec.key_shift.layers, index, depth, long=long) else None
        )
        self.value_residual = (
            ValueResidual(width, self.kv_heads, self.head_dim, spec.value_residual)
            if spec.value_residual
            and selected(spec.value_residual.layers, index, depth, long=long) else None
        )
        operations = []
        for operation in spec.post_attention:
            if isinstance(operation, S.HeadGate):
                operations.append(HeadGate(self.heads, operation))
            elif selected(operation.layers, index, depth, long=long):
                operations.append(LearnableXSA(self.heads, operation))
        self.post_attention = nn.ModuleList(operations)
        self.dropout = nn.Dropout(spec.dropout)

    def forward(self, x, anchor, positions, document_ids=None):
        # x/anchor: [batch, time, model_width]. Query and KV head counts can
        # differ; each head still has head_dim = model_width / query_heads.
        b, t, _ = x.shape
        if self.head_mixing is None:
            q, k, v = self.c_q(x), self.c_k(x), self.c_v(x)
        else:
            q, k, v = self.head_mixing(x, self.c_q, self.c_k, self.c_v)

        # Split projection rows into heads: q has model_width outputs, while
        # k/v have kv_heads * head_dim outputs. No head axis is expanded here.
        q = q.view(b, t, self.heads, self.head_dim)
        k = k.view(b, t, self.kv_heads, self.head_dim)
        v = v.view(b, t, self.kv_heads, self.head_dim)

        # Value residuals/RoPE/norm/shift preserve these explicit head layouts.
        if self.value_residual is not None:
            v = self.value_residual(v, x, anchor)
        if self.position is not None:
            q, k = self.position(q, k, positions)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.key_shift is not None and t > 1:
            k = shift_keys(k, self.key_shift, document_ids)

        active = self.training_window if self.training and self.training_window is not None else self.window
        window = (-1, -1) if active >= t else (active, 0)
        y = self.backend(q, k, v, window_size=window, document_ids=document_ids)

        for operation in self.post_attention:
            y = operation(y, v, x)

        # [batch, time, query_heads, head_dim] -> [batch, time, model_width].
        return self.dropout(self.c_proj(y.reshape(b, t, -1)))


class EmbeddingMix(nn.Module):

    def __init__(self, spec):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(spec.residual)))
        self.anchor_scale = nn.Parameter(torch.tensor(float(spec.anchor)))
        self.parameter_roles = {"scale": "residual_scale", "anchor_scale": "anchor_scale"}

    def forward(self, x, anchor):
        return self.scale * x + self.anchor_scale * anchor


class DecoderBlock(nn.Module):

    def __init__(self, width, context_length, depth, index, spec, backend):
        super().__init__()
        self.residual = EmbeddingMix(spec.residual) if spec.residual else None
        self.attention_norm = build_norm(spec.norm, width)
        self.mlp_norm = build_norm(spec.norm, width)
        self.attention = Attention(width, context_length, depth, index, spec.attention, backend)
        self.mlp = build_mlp(spec.mlp, width)
        self.drop_prob = (
            spec.stochastic_depth.max_rate * index
            / max(depth - 1, 1) if spec.stochastic_depth is not None else 0.0
        )

    def forward(self, x, anchor, positions, document_ids=None):
        if self.residual is not None:
            x = self.residual(x, anchor)

        # Upstream mixes the embedding anchor outside Block. Preserve that
        # boundary here: only the combined attention/MLP update can be dropped.
        identity = x
        keep = None
        if self.training and self.drop_prob > 0:
            # One scalar decision per invocation broadcasts over batch, time
            # and width; attention and MLP share the same residual-delta mask.
            keep = (torch.rand((), device=x.device) >= self.drop_prob).to(x.dtype)

        x = x + self.attention(self.attention_norm(x), anchor, positions, document_ids)
        x = x + self.mlp(self.mlp_norm(x))

        return identity + keep * (x - identity) if keep is not None else x
