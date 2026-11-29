"""Q Labs Tiny Track's portable recipe, built from slowrun's shared packages.

config defines presets; model defines GPT; optim assigns model parameters to
optimizer groups; train runs training and fit probes; inference generates text.
provenance identifies the source recipe. candidate keeps the earlier convenience
imports available while new code can use these focused modules directly.
"""

from .config import TinyConfig, preset

__all__ = ["TinyConfig", "preset"]
