"""Portable Tiny Track GPT architecture, including recurrence and attention gates.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from slowrun.nn import apply_rotary, flash_attn_func, rms_norm as norm
from slowrun.training.losses import shared_mtp_loss


class Attention(nn.Module):

    def __init__(self, cfg, index):
        super().__init__()

        self.heads, self.dim = cfg.n_head, cfg.n_embd // cfg.n_head

        # projection layers for query key and value
        self.c_q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        # projection layer for output of the attention
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        # Alternating layers inject a gated projection of the initial token embeddings.
        self.ve_gate = nn.Linear(32, cfg.n_head,
                                 bias=False) if index % 2 == (cfg.n_layer - 1) % 2 else None

        self.attn_gate = nn.Linear(12, cfg.n_head, bias=False)

        # dropout layer (only run after attention is computed)
        self.dropout = nn.Dropout(cfg.dropout)

        long = cfg.window_pattern[index % len(cfg.window_pattern)
                                  ] == "L" or index == cfg.n_layer - 1
        self.window = cfg.sequence_len if long else cfg.sequence_len // 2
        self.key_offset = long

    def forward(self, x, ve, cos, sin, alpha):
        b, t, c = x.shape

        # project x into query, key, value and reshape to (batch, time, heads, dim)
        q, k, v = [
            layer(x).view(b, t, self.heads, self.dim) for layer in (self.c_q, self.c_k, self.c_v)
        ]

        if ve is not None:
            # ve is [batch, time, width] projected from the embedding anchor, not image data.
            # The [batch, time, heads, 1] gate broadcasts over head feature coordinates.
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :32]))
            v = v + gate.unsqueeze(-1) * ve.view(b, t, self.heads, self.dim)

        cos, sin = cos.to(q.dtype), sin.to(q.dtype)

        # apply rotary positional embeddings to query and key
        q, k = norm(apply_rotary(q, cos, sin)), norm(apply_rotary(k, cos, sin))

        if self.key_offset and t > 1:
            # shift the key vector to the right by one position,
            # and fill the first position with the last half of the key vector
            stationary = torch.cat(
                (
                    k[:, :1, :, self.dim // 2:],  # (batch, 1, heads, dim/2)
                    k[:, :-1, :, self.dim // 2:]  # (batch, time-1, heads, dim/2)
                ),
                dim=1
            )  # (batch, time, heads, dim/2)
            # above line just gets rid of the the last timestamp element
            # and repeats the last half of the key vector at the first timestamp
            # Preserve this source indexing: the first tail is repeated, with no wraparound.
            k = torch.cat(
                (
                    k[..., :self.dim // 2],  # (batch, time, heads, dim/2)
                    stationary  # (batch, time, heads, dim/2)
                ),
                dim=-1
            )  # (batch, time, heads, dim)

        window = (-1, -1) if self.window >= t else (self.window, 0)
        y = flash_attn_func(q, k, v, causal=True, window_size=window)

        if alpha is not None:
            # Remove a learned amount of the per-head value direction from the output.
            # normalizes the value vector
            unit_v = v / v.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-4)
            # computes dot product of the attention output and normalized value vector
            # then scales it by tanh(alpha)
            coefficient = (y * unit_v).sum(-1, keepdim=True) * alpha.tanh().to(
                y.dtype
            ).view(1, 1, self.heads, 1)
            y = y - coefficient * unit_v

        y = y * torch.sigmoid(self.attn_gate(x[..., :12])).unsqueeze(-1)

        # Merge [batch, time, heads, dim] back to width, then project and drop residual features.
        return self.dropout(self.c_proj(y.contiguous().view(b, t, c)))


class MLP(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        hidden = 256 * ((8 * cfg.n_embd // 3 + 255) // 256)
        self.c_gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        # Tokenwise [..., width] -> [..., hidden] gated product -> [..., width].
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class Block(nn.Module):

    def __init__(self, cfg, index):
        super().__init__()
        self.attn, self.mlp = Attention(cfg, index), MLP(cfg)

    def forward(self, x, ve, cos, sin, alpha):
        x = x + self.attn(norm(x), ve, cos, sin, alpha)
        return x + self.mlp(norm(x))


class LinearT(nn.Module):

    def __init__(self, width, vocab):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, vocab))

    def forward(self, x):
        # This source readout stores [width, padded_vocab], unlike nn.Linear's transpose.
        return x @ self.weight.to(x.dtype)


class GPT(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg.validate()
        padded = 64 * math.ceil(cfg.vocab_size / 64)
        self.wte = nn.Embedding(padded, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.lm_head = LinearT(cfg.n_embd, padded)
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(cfg.n_layer))
        self.skip_weights = nn.Parameter(torch.ones(cfg.n_layer // 2))
        self.xsa_alphas = nn.Parameter(
            torch.zeros(cfg.n_layer, cfg.n_head), requires_grad=cfg.xsa_mode != "off"
        )
        self.ve_projs = nn.ModuleDict(
            {
                str(i): nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                for i in range(cfg.n_layer) if i % 2 == (cfg.n_layer - 1) % 2
            }
        )

        dim = cfg.n_embd // cfg.n_head
        half = dim // 4
        inv = 1 / (10000 ** (torch.arange(0, half * 2, 2).float() / (half * 2)))
        inv = torch.cat((inv, torch.zeros(dim // 2 - half)))
        angles = torch.outer(torch.arange(cfg.sequence_len).float(), inv)
        self.register_buffer("cos", angles.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", angles.sin()[None, :, None, :], persistent=False)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        nn.init.normal_(self.wte.weight, std=1)
        nn.init.normal_(self.lm_head.weight, std=0.001)
        scale = math.sqrt(3 / self.config.n_embd)
        for block in self.blocks:
            for layer in (
                block.attn.c_q, block.attn.c_k, block.attn.c_v, block.mlp.c_gate, block.mlp.c_fc
            ):
                nn.init.uniform_(layer.weight, -scale, scale)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.zeros_(block.mlp.c_proj.weight)
            nn.init.zeros_(block.attn.attn_gate.weight)
            if block.attn.ve_gate is not None:
                nn.init.zeros_(block.attn.ve_gate.weight)
        for layer in self.ve_projs.values():
            nn.init.uniform_(layer.weight, -scale, scale)
        self.resid_lambdas.fill_(1.1)
        self.x0_lambdas.fill_(0.1)
        self.skip_weights.fill_(1)
        self.xsa_alphas.zero_()

    def _pass(self, x, anchor, cos, sin):
        # Activations/skips stay [batch, time, width]; residual/skip weights are layer scalars.
        skips, encoder_layers = [], self.config.n_layer // 2
        for i, block in enumerate(self.blocks):
            if i >= encoder_layers and skips:
                x = x + self.skip_weights[i - encoder_layers] * skips.pop()
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * anchor
            ve = self.ve_projs[str(i)](anchor) if str(i) in self.ve_projs else None
            use_xsa = self.config.xsa_mode == "all" or (self.config.xsa_mode == "first6" and i < 6)
            x = block(x, ve, cos, sin, self.xsa_alphas[i] if use_xsa else None)
            if i < encoder_layers:
                skips.append(x)
        return x

    def forward(self, idx, targets=None, *, iterations=1, mtp_weights=None, reduction="mean"):
        if (
            not 1 <= iterations <= self.config.num_iterations
            or idx.size(1) > self.config.sequence_len
        ):
            raise ValueError("Invalid recurrence / sequence length")
        x = norm(self.wte(idx))
        anchor = x
        cos, sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        grad_start = max(
            0, iterations - self.config.train_backprop_iterations
        ) if self.training else 0
        for i in range(iterations):
            if self.training and i < grad_start:
                with torch.no_grad():
                    x = norm(self._pass(x, anchor, cos, sin))
                x = x.detach()
            else:
                x = norm(self._pass(x, anchor, cos, sin))
        h = norm(x)
        raw_logits = self.lm_head(h).float()
        logits = 15 * torch.tanh(raw_logits / 15)
        if targets is None:
            return logits[..., :self.config.vocab_size]
        if self.training and mtp_weights is not None:
            return shared_mtp_loss(logits, targets, mtp_weights, reduction)
        logits = logits[..., :self.config.vocab_size]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
        )
        return loss if reduction == "none" else loss.mean()
