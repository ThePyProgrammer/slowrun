"""Execution plans reuse registered blocks and keep activation state per call."""

import torch
from torch import nn

from slowrun import specs as S
from slowrun.nn.normalization import build_norm

from .validation import skip_pairs


class ExecutionPlan(nn.Module):

    def __init__(self, spec):
        super().__init__()
        self.pairs = skip_pairs(spec.topology, spec.depth)
        self.skip_weights = nn.Parameter(torch.ones(len(self.pairs))) if self.pairs else None
        self.parameter_roles = {"skip_weights": "skip"}
        self.recurrent = isinstance(spec.topology, S.Recurrent)
        self.passes = spec.topology.passes if self.recurrent else 1
        self.backprop_passes = spec.topology.backprop_passes if self.recurrent else 1
        self.pass_norm = build_norm(spec.topology.norm,
                                    spec.width) if self.recurrent else nn.Identity()
        self.sources = frozenset(source for source, _ in self.pairs)
        self.incoming = {
            index: tuple((j, a) for j, (a, b) in enumerate(self.pairs) if b == index)
            for index in range(spec.depth)
        }

    def run_once(self, blocks, x, anchor, positions, document_ids):
        # Saved skip activations share x's [batch, time, width] shape; each edge has a scalar.
        saved = {}
        for index, block in enumerate(blocks):
            for edge, source in self.incoming[index]:
                x = x + self.skip_weights[edge] * saved[source]
            x = block(x, anchor, positions, document_ids)
            if index in self.sources:
                saved[index] = x
        return self.pass_norm(x)

    def forward(
        self, blocks, x, positions, document_ids=None, *, passes=None, backprop_passes=None
    ):
        passes = self.passes if passes is None else passes
        backprop_passes = min(
            self.backprop_passes, passes
        ) if backprop_passes is None else backprop_passes
        if not isinstance(passes, int) or passes < 1 or (not self.recurrent and passes != 1):
            raise ValueError("Only a recurrent topology can execute multiple positive passes")
        if not isinstance(backprop_passes, int) or not 1 <= backprop_passes <= passes:
            raise ValueError("Require 1 <= backprop_passes <= active passes")

        # Every pass reuses registered weights and the same initial embedding anchor.
        # Only the final backprop_passes retain training graphs.
        anchor = x
        first_grad_pass = passes - backprop_passes if self.training else 0
        for index in range(passes):
            if index < first_grad_pass:
                with torch.no_grad():
                    x = self.run_once(blocks, x, anchor, positions, document_ids)
                x = x.detach()
            else:
                x = self.run_once(blocks, x, anchor, positions, document_ids)
        return x
