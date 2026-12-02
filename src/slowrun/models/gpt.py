"""A GPT assembled from public components rather than a fixed experiment recipe."""

from collections import Counter
import math

import torch
from torch import nn

from slowrun import specs as S
from slowrun.nn.normalization import build_norm
from slowrun.nn.transformer import DecoderBlock

from .parameters import RoleLinear, parameter_info
from .topology import ExecutionPlan
from .validation import layer_specs


class Readout(RoleLinear):

    def __init__(self, width, padded_vocab, vocab_size, softcap):
        super().__init__(width, padded_vocab, role="readout")
        self.vocab_size, self.softcap = vocab_size, softcap

    def forward(self, hidden, *, padded=False):
        # [..., width] @ [width, padded_vocab] -> [..., padded_vocab]; slice only at return.
        # Preserve AMP matmul while keeping the returned logits in FP32.
        logits = super().forward(hidden).float()
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits if padded else logits[..., :self.vocab_size]


class GPT(nn.Module):

    def __init__(self, spec, backend):
        super().__init__()
        self.spec, self.backend_name = spec, getattr(backend, "name", type(backend).__name__)
        padded_vocab = spec.pad_vocab_to * math.ceil(spec.vocab_size / spec.pad_vocab_to)
        self.embedding = nn.Embedding(padded_vocab, spec.width)
        self.input_norm = build_norm(spec.input_norm, spec.width)
        self.blocks = nn.ModuleList(
            DecoderBlock(spec.width, spec.context_length, spec.depth, index, block, backend)
            for index, block in enumerate(layer_specs(spec))
        )
        # Sharing comes from an execution plan, never accidental factory reuse.
        for attribute in ("mlp", "attention_norm", "mlp_norm"):
            instances = [id(getattr(block, attribute)) for block in self.blocks]
            if len(instances) != len(set(instances)):
                raise ValueError("Component factories must return fresh modules for each layer")

        self.execution = ExecutionPlan(spec)
        self.final_norm = build_norm(spec.final_norm, spec.width)
        self.head = Readout(spec.width, padded_vocab, spec.vocab_size, spec.softcap)

        if spec.tie_embeddings:
            self.head.weight = self.embedding.weight
        self.reset_parameters()
        if spec.sparsity is not None:
            from .sparsity import install_fixed_masks
            install_fixed_masks(self, spec.sparsity)

    @torch.no_grad()
    def reset_parameters(self):
        init = self.spec.initialization
        if init.kind == "pytorch":
            return

        scale = math.sqrt(3 / self.spec.width)
        for info in self.parameter_info():
            p, role = info.parameter, info.role
            if role in ("embedding", "tied_embedding"):
                nn.init.normal_(p, std=init.embedding_std)
            elif role == "readout":
                nn.init.normal_(p, std=init.readout_std)
            elif role == "output_projection" and init.zero_outputs:
                nn.init.zeros_(p)
            elif role in ("projection", "value_projection", "output_projection"):
                nn.init.uniform_(p, -scale, scale)
            elif role == "bias":
                nn.init.zeros_(p)
            elif role == "norm":
                nn.init.ones_(p)
            elif role == "head_mix":
                nn.init.eye_(p)
        # Gates, XSA coefficients, residual scales, and skip weights initialize
        # in their own components, so replacing one does not require GPT edits.
        from .sparsity import enforce_fixed_masks
        enforce_fixed_masks(self)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        from .sparsity import enabled, validate_fixed_masks
        if enabled(self.spec):
            if assign:
                raise ValueError('Fixed masks require ownership-preserving assign=False loading')
            validate_fixed_masks(self, state_dict, state_dict=True)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def parameter_info(self):
        return parameter_info(self)

    def forward_features(
        self, tokens, *, positions=None, document_ids=None, passes=None, backprop_passes=None
    ):
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.spec.context_length:
            raise ValueError("Tokens must have shape (batch, time), within the context length")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Token IDs must be int32 or int64")
        return self._features_from_embeddings(
            self.embedding(tokens), positions, document_ids, passes, backprop_passes
        )

    def forward_features_from_embeddings(
        self, embeddings, *, positions=None, document_ids=None, passes=None, backprop_passes=None
    ):
        """Use unnormalized (batch, time, width) embeddings, retaining their gradients.

        Input normalization, residual anchors, recurrence and readout semantics are
        identical to the integer-token path. Callers own any embedding projection.
        """
        if (
            embeddings.ndim != 3 or embeddings.size(-1) != self.spec.width
            or not 1 <= embeddings.size(1) <= self.spec.context_length
        ):
            raise ValueError(
                "Embeddings must have shape (batch, time, width), within the context length"
            )
        if (
            not embeddings.is_floating_point() or embeddings.dtype != self.embedding.weight.dtype
            or embeddings.device != self.embedding.weight.device
        ):
            raise ValueError(
                "Embeddings must match the embedding table's floating dtype and device"
            )
        return self._features_from_embeddings(
            embeddings, positions, document_ids, passes, backprop_passes
        )

    def _features_from_embeddings(
        self, embeddings, positions, document_ids, passes, backprop_passes
    ):
        shape = embeddings.shape[:2]
        if positions is None:
            positions = torch.arange(shape[1], device=embeddings.device)
        if (
            positions.shape not in (shape, (shape[1], ))
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Positions must be integer indices shaped (time,) or (batch, time)")
        if (
            document_ids is not None and
            (document_ids.shape != shape or document_ids.dtype not in (torch.int32, torch.int64))
        ):
            raise ValueError("Document IDs must be integer indices shaped like tokens")

        # Keep [batch, time, width] throughout normalization, skips and recurrent passes.
        x = self.input_norm(embeddings)
        x = self.execution(
            self.blocks, x, positions, document_ids, passes=passes, backprop_passes=backprop_passes
        )
        return self.final_norm(x)

    def forward(self, tokens, **kwargs):
        return self.head(self.forward_features(tokens, **kwargs))

    def forward_from_embeddings(self, embeddings, **kwargs):
        return self.head(self.forward_features_from_embeddings(embeddings, **kwargs))

    def describe(self):
        roles = Counter()
        for info in self.parameter_info():
            roles[info.role] += info.parameter.numel()

        layers = []
        for index, block in enumerate(self.blocks):
            attention = block.attention
            layers.append(
                dict(
                    index=index,
                    mlp=type(block.mlp).__name__,
                    heads=attention.heads,
                    kv_heads=attention.kv_heads,
                    window=attention.window,
                    key_shift_start=attention.key_shift,
                    value_residual=attention.value_residual is not None,
                    head_mixing=(
                        dict(mix_values=attention.head_mixing.v_mix is not None)
                        if attention.head_mixing is not None else None
                    ),
                    stochastic_depth=(
                        dict(
                            drop_rate=block.drop_prob,
                            mask="scalar_per_invocation",
                            rescale=False,
                            rng="torch_device"
                        ) if layer_specs(self.spec)[index].stochastic_depth is not None else None
                    ),
                    post_attention=[type(op).__name__ for op in attention.post_attention]
                )
            )
        result = dict(
            width=self.spec.width,
            depth=self.spec.depth,
            context_length=self.spec.context_length,
            backend=self.backend_name,
            parameters=sum(roles.values()),
            parameter_roles=dict(roles),
            skip_pairs=self.execution.pairs,
            passes=self.execution.passes,
            backprop_passes=self.execution.backprop_passes,
            layers=layers
        )
        if self.spec.sparsity is not None:
            from .sparsity import sparsity_report
            result['fixed_sparsity'] = sparsity_report(self)
        return result
