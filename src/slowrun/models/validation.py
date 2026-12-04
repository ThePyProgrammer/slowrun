"""Construction-time checks for component dimensions and graph connections."""

import math

from slowrun import specs as S


def selected(selection, index, depth, *, long=False):
    if selection == "all":
        return True
    if selection == "alternating":
        return index % 2 == (depth - 1) % 2
    if selection == "first6":
        return index < 6
    if selection == "long":
        return long
    if (
        isinstance(selection, tuple)
        and all(isinstance(i, int) and 0 <= i < depth for i in selection)
    ):
        return index in selection
    raise ValueError(f"Unknown or out-of-range layer selection: {selection!r}")


def layer_specs(spec):
    return spec.block if isinstance(spec.block, tuple) else (spec.block, ) * spec.depth


def skip_pairs(topology, depth):
    body = topology.body if isinstance(topology, S.Recurrent) else topology
    if isinstance(body, S.Sequential):
        return ()
    if not isinstance(body, S.UNet):
        raise ValueError("Topology must be Sequential, UNet, or Recurrent over either")
    pairs = body.pairs if body.pairs is not None else tuple(
        (i, depth - 1 - i) for i in range(depth // 2)
    )
    if len(set(pairs)) != len(pairs) or any(not 0 <= a < b < depth for a, b in pairs):
        raise ValueError("Skip connections must be unique forward edges within the stack")
    return pairs


def window_size(attention, index, depth, context_length):
    pattern = attention.windows
    if pattern is None:
        return context_length, True
    long = pattern.pattern[index % len(pattern.pattern)
                           ] == "L" or (pattern.last_full and index == depth - 1)
    return (context_length if long else int(context_length * pattern.short_fraction)), long


def _norm(value):
    if (
        value is not None and not isinstance(value, (S.RMSNorm, S.LayerNorm))
        and not callable(value)
    ):
        raise TypeError("Normalization must be a norm spec, None, or a module factory")
    if isinstance(value, (S.RMSNorm, S.LayerNorm)) and value.eps is not None and value.eps <= 0:
        raise ValueError("Normalization epsilon must be positive")


def validate_spec(spec):
    if not isinstance(spec, S.GPT):
        raise TypeError("build_gpt expects specs.GPT")
    if spec.sparsity is not None:
        if not isinstance(spec.sparsity, S.FixedSparsity):
            raise ValueError('sparsity must be a FixedSparsity spec or None')
        spec.sparsity.validate()
    dimensions = (spec.vocab_size, spec.width, spec.depth, spec.context_length, spec.pad_vocab_to)
    if any(type(value) is not int or value < 1 for value in dimensions):
        raise ValueError("Model dimensions must be positive")
    if len(layer_specs(spec)) != spec.depth:
        raise ValueError("An explicit block tuple must contain exactly depth entries")
    if spec.softcap is not None and (not math.isfinite(spec.softcap) or spec.softcap <= 0):
        raise ValueError("Softcap must be positive or None")
    if spec.initialization.kind not in ("tiny", "pytorch"):
        raise ValueError("Initialization kind must be tiny or pytorch")
    if any(
        not math.isfinite(value) or value < 0
        for value in (spec.initialization.embedding_std, spec.initialization.readout_std)
    ):
        raise ValueError("Initialization standard deviations must be finite and nonnegative")

    # Validate global graph choices before inspecting each layer's dimensions and modifiers.
    _norm(spec.input_norm)
    _norm(spec.final_norm)
    if isinstance(spec.topology, S.Recurrent):
        if (
            type(spec.topology.passes) is not int or type(spec.topology.backprop_passes) is not int
            or spec.topology.passes < 1
            or not 1 <= spec.topology.backprop_passes <= spec.topology.passes
        ):
            raise ValueError("Require 1 <= backprop_passes <= passes")
        _norm(spec.topology.norm)
    skip_pairs(spec.topology, spec.depth)

    for index, block in enumerate(layer_specs(spec)):
        if not isinstance(block, S.Block) or not isinstance(block.attention, S.Attention):
            raise TypeError("Layers must be Block specs containing Attention specs")
        _norm(block.norm)
        if block.stochastic_depth is not None:
            policy = block.stochastic_depth
            if (
                not isinstance(policy, S.StochasticDepth)
                or type(policy.max_rate) not in (int, float) or not math.isfinite(policy.max_rate)
                or not 0 <= policy.max_rate < 1
            ):
                raise ValueError("Stochastic depth requires a finite max_rate in [0, 1)")
        if (
            block.residual is not None and (
                not isinstance(block.residual, S.EmbeddingMix) or not all(
                    math.isfinite(value)
                    for value in (block.residual.residual, block.residual.anchor)
                )
            )
        ):
            raise ValueError("Residual mixing must specify finite scale values")
        attention = block.attention
        if attention.head_mixing is not None:
            if (
                not isinstance(attention.head_mixing, S.HeadMixing)
                or type(attention.head_mixing.mix_values) is not bool
            ):
                raise ValueError("Head mixing requires a HeadMixing spec with boolean mix_values")
        kv_heads = attention.heads if attention.kv_heads is None else attention.kv_heads
        if (
            type(attention.heads) is not int or type(kv_heads) is not int or attention.heads < 1
            or kv_heads < 1 or spec.width % attention.heads or attention.heads % kv_heads
        ):
            raise ValueError(
                "Width must divide by query heads; query heads must divide by KV heads"
            )
        head_dim = spec.width // attention.heads
        _norm(attention.qk_norm)
        if attention.position is not None:
            rope = attention.position
            rotated = head_dim * rope.rotary_fraction
            if (
                head_dim % 2 or not 0 < rope.rotary_fraction <= 1 or rotated != int(rotated)
                or int(rotated) % 2
            ):
                raise ValueError("RoPE must rotate a positive even number of head dimensions")
            if rope.base <= 0 or rope.cache_dtype not in ("float32", "bfloat16"):
                raise ValueError("Invalid RoPE frequency base or cache dtype")
        if not 0 <= attention.dropout < 1:
            raise ValueError("Attention residual dropout must be in [0, 1)")
        if attention.windows:
            w = attention.windows
            if not w.pattern or set(w.pattern) - set("SL") or not 0 < w.short_fraction <= 1:
                raise ValueError("Windows require an S/L pattern and a fraction in (0, 1]")
        _, long = window_size(attention, index, spec.depth, spec.context_length)
        if attention.value_residual:
            value = attention.value_residual
            if not 1 <= value.channels <= spec.width:
                raise ValueError("Value gate channels must fit within model width")
            selected(value.layers, index, spec.depth, long=long)
        if attention.key_shift:
            shift = attention.key_shift
            if (
                not 0 <= shift.start_fraction < 1
                or head_dim * shift.start_fraction != int(head_dim * shift.start_fraction)
            ):
                raise ValueError("Key shift must start at an integer head coordinate")
            selected(shift.layers, index, spec.depth, long=long)
        for operation in attention.post_attention:
            if isinstance(operation, S.HeadGate):
                if not 1 <= operation.channels <= spec.width:
                    raise ValueError("Head gate channels must fit within model width")
            elif isinstance(operation, S.LearnableXSA):
                if operation.eps <= 0:
                    raise ValueError("XSA epsilon must be positive")
                selected(operation.layers, index, spec.depth, long=long)
            else:
                raise TypeError("Unknown post-attention component")
        if isinstance(block.mlp, (S.SwiGLU, S.SquaredReLU)):
            if (
                not math.isfinite(block.mlp.hidden_ratio) or block.mlp.hidden_ratio <= 0
                or block.mlp.round_to < 1
            ):
                raise ValueError("MLP dimensions must be positive")
        elif not callable(block.mlp):
            raise TypeError("MLP must be a built-in spec or a callable(width) factory")
