"""Immutable blueprints for composing GPTs; these objects do not allocate tensors.

Use dataclasses.replace for ablations. A custom MLP or norm may be a callable
accepting the inferred width and returning a fresh torch.nn.Module. Built-in
specifications also round-trip through to_dict/from_dict without importing code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any
import math


@dataclass(frozen=True)
class RMSNorm:
    affine: bool = False
    eps: float | None = None


@dataclass(frozen=True)
class LayerNorm:
    affine: bool = True
    eps: float = 1e-5


@dataclass(frozen=True)
class RoPE:
    rotary_fraction: float = 1.0
    base: float = 10000.0
    cache_dtype: str = "float32"


@dataclass(frozen=True)
class SquaredReLU:
    hidden_ratio: float = 4.0
    round_to: int = 1
    bias: bool = False


@dataclass(frozen=True)
class SwiGLU:
    hidden_ratio: float = 8 / 3
    round_to: int = 256
    bias: bool = False


@dataclass(frozen=True)
class HeadGate:
    channels: int = 12
    initial: float = 0.0


@dataclass(frozen=True)
class LearnableXSA:
    eps: float = 1e-4
    initial: float = 0.0
    layers: str | tuple[int, ...] = "all"
    stable: bool = True


@dataclass(frozen=True)
class ValueResidual:
    channels: int = 32
    layers: str | tuple[int, ...] = "alternating"


@dataclass(frozen=True)
class KeyShift:
    """Shift the last head dimensions by one token, matching upstream indexing.

    This is deliberately an explicit slice: upstream's 'stationary' comment is
    not a definition of which coordinates a split-half RoPE actually rotates.
    """

    start_fraction: float = 0.5
    layers: str | tuple[int, ...] = "long"


@dataclass(frozen=True)
class WindowPattern:
    pattern: str = "SSSL"
    short_fraction: float = 0.5
    last_full: bool = True


@dataclass(frozen=True)
class HeadMixing:
    """Lightweight Slowrun Q/K/(optional V) projection mixing, not pseudo-head IHA."""

    mix_values: bool = True


@dataclass(frozen=True)
class Attention:
    heads: int = 8
    kv_heads: int | None = None
    position: RoPE | None = field(default_factory=RoPE)
    qk_norm: Any = None
    value_residual: ValueResidual | None = None
    key_shift: KeyShift | None = None
    windows: WindowPattern | None = None
    post_attention: tuple[HeadGate | LearnableXSA, ...] = ()
    dropout: float = 0.0
    head_mixing: HeadMixing | None = None

    def __post_init__(self):
        object.__setattr__(self, "post_attention", tuple(self.post_attention))


@dataclass(frozen=True)
class EmbeddingMix:
    residual: float = 1.1
    anchor: float = 0.1


@dataclass(frozen=True)
class StochasticDepth:
    """Scalar compute-then-mask block updates; no survival rescaling."""

    max_rate: float = 0.05


@dataclass(frozen=True)
class Block:
    attention: Attention = field(default_factory=Attention)
    mlp: Any = field(default_factory=SquaredReLU)
    norm: Any = field(default_factory=RMSNorm)
    residual: EmbeddingMix | None = None
    stochastic_depth: StochasticDepth | None = None


@dataclass(frozen=True)
class Sequential:
    pass


@dataclass(frozen=True)
class UNet:
    """Weighted additive skips; default pairs are symmetric about the stack center."""

    pairs: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        if self.pairs is not None:
            object.__setattr__(self, "pairs", tuple(tuple(pair) for pair in self.pairs))


@dataclass(frozen=True)
class Recurrent:
    body: Sequential | UNet = field(default_factory=Sequential)
    passes: int = 2
    backprop_passes: int = 1
    norm: Any = field(default_factory=RMSNorm)


@dataclass(frozen=True)
class Initialization:
    kind: str = "tiny"
    embedding_std: float = 1.0
    readout_std: float = 0.001
    zero_outputs: bool = True


@dataclass(frozen=True)
class FixedSparsity:
    rate: float = 0.5
    seed: int = 1729
    roles: tuple[str, ...] = ('projection', 'value_projection', 'output_projection')
    layout: str = 'unstructured'
    initialization: str = 'uniform_fixed_count'
    optimizer_policy: str = 'post_polar_mask_v1'

    def __post_init__(self):
        object.__setattr__(self, 'roles', tuple(self.roles))

    def validate(self):
        if (
            type(self.rate) not in (int, float) or not math.isfinite(self.rate)
            or not 0 <= self.rate <= 1 or type(self.seed) is not int or not 0 <= self.seed < 2 ** 63
            or not self.roles or len(set(self.roles)) != len(self.roles)
            or not set(self.roles) <= {'projection', 'value_projection', 'output_projection'}
            or (self.layout, self.initialization, self.optimizer_policy)
            != ('unstructured', 'uniform_fixed_count', 'post_polar_mask_v1')
        ):
            raise ValueError('Invalid fixed sparsity rate, seed, projection roles or policy')
        return self


@dataclass(frozen=True)
class GPT:
    vocab_size: int = 50257
    width: int = 512
    depth: int = 8
    context_length: int = 1024
    block: Block | tuple[Block, ...] = field(default_factory=Block)
    topology: Sequential | UNet | Recurrent = field(default_factory=Sequential)
    input_norm: Any = field(default_factory=RMSNorm)
    final_norm: Any = field(default_factory=RMSNorm)
    initialization: Initialization = field(default_factory=Initialization)
    tie_embeddings: bool = False
    pad_vocab_to: int = 64
    softcap: float | None = 15.0
    sparsity: FixedSparsity | None = None

    def __post_init__(self):
        if isinstance(self.block, list):
            object.__setattr__(self, "block", tuple(self.block))

    def validate(self):
        from .models.validation import validate_spec
        validate_spec(self)
        return self

    def to_dict(self):
        return to_dict(self)


_TYPES = {
    cls.__name__: cls
    for cls in (
        RMSNorm,
        LayerNorm,
        RoPE,
        SquaredReLU,
        SwiGLU,
        HeadGate,
        LearnableXSA,
        ValueResidual,
        KeyShift,
        WindowPattern,
        HeadMixing,
        Attention,
        EmbeddingMix,
        StochasticDepth,
        Block,
        Sequential,
        UNet,
        Recurrent,
        Initialization,
        FixedSparsity,
        GPT,
    )
}


def to_dict(value):
    """Encode built-in specs as JSON-compatible values; never pickle factories."""
    if type(value) in _TYPES.values():
        return {
            "type": type(value).__name__,
            **{
                f.name: to_dict(getattr(value, f.name))
                for f in fields(value)
            }
        }
    if isinstance(value, (tuple, list)):
        return [to_dict(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Custom factories need an explicitly supplied spec when restoring a checkpoint")


def from_dict(value):
    """Decode only the built-in spec vocabulary; arbitrary imports are forbidden."""
    if isinstance(value, list):
        return tuple(from_dict(item) for item in value)
    if isinstance(value, dict):
        if value.get("type") not in _TYPES:
            raise ValueError(f"Unknown specification type: {value.get('type')!r}")
        cls = _TYPES[value["type"]]
        return cls(**{key: from_dict(item) for key, item in value.items() if key != "type"})
    return value
