"""Prepare token caches, produce batches, and expose tokenizer metadata.

Use loaders for batching and rank sharding, fineweb for dataset preparation,
tokenizer for byte counts, and io for tensor files and hashes. This package
depends on no model recipe; optional dataset libraries load only when preparing
a cache.
"""

from .constants import BOS_ID, CANONICAL_VAL_TOKENS
from .fineweb import prepare_data
from .loaders import ChunkedDataLoader, PackedData
from .tokenizer import token_byte_counts
from .document_batches import DocumentBatches
from .reversal import R2LBatches, reversal_choice, reverse_document
from .fim import FIMBatches, FIMChoice, FIMResult, fim_choice, fim_permutation

__all__ = [
    "BOS_ID",
    "CANONICAL_VAL_TOKENS",
    "ChunkedDataLoader",
    "PackedData",
    "prepare_data",
    "token_byte_counts",
    "DocumentBatches",
    "R2LBatches",
    "reversal_choice",
    "reverse_document",
    "FIMBatches",
    "FIMChoice",
    "FIMResult",
    "fim_choice",
    "fim_permutation",
]
