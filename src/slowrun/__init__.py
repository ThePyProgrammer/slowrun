"""Slowrun library: shared experiment components and model-specific recipes."""

from . import specs
from .models import build_gpt

__all__ = ["build_gpt", "specs"]


def main() -> None:
    print("Hello from slowrun!")
