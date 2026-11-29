"""Model assembly, graph execution, and semantic parameter metadata."""


def build_gpt(spec, **kwargs):
    from .builder import build_gpt as build
    return build(spec, **kwargs)


__all__ = ["build_gpt"]
