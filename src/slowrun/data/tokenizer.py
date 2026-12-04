"""Tokenizer metadata used to count text bytes during evaluation.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import torch

from .constants import BOS_ID


def token_byte_counts(encoder, bos_id=BOS_ID):
    """Build a tokenizer byte lookup table, assigning zero bytes to BOS/EOT."""
    return torch.tensor(
        [
            0 if i == bos_id else len(encoder.decode_single_token_bytes(i))
            for i in range(encoder.n_vocab)
        ],
        dtype=torch.int64
    )
