"""Tensor loading and file hashing.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import hashlib

import torch


def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
