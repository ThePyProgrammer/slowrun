"""Explicit attention implementations; optional GPU dependencies load on use."""

from .attention import FlashAttention3, SDPA, resolve_backend

__all__ = ["FlashAttention3", "SDPA", "resolve_backend"]
