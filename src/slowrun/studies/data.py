"""Dataset identities bound to the actual finite document cache tensors."""

from pathlib import Path

import torch

from slowrun.data.io import load_tensors, sha256_file
from slowrun.experiment import build_batches

from .protocol import content_hash, tensor_identity


class StudyData:
    """A document cache plus a declared contiguous range in a versioned corpus.

    Overlap checks use declared source ranges and exact cache identities. They
    cannot detect dishonest provenance or semantic duplicates in distinct ranges.
    """

    def __init__(self, payload, *, corpus_id, dataset_revision, tokenizer_sha256, start_token=0):
        self.path = Path(payload).resolve() if isinstance(payload, (str, Path)) else None
        self.payload = load_tensors(self.path) if self.path else payload
        self.corpus_id, self.dataset_revision = corpus_id, dataset_revision
        self.tokenizer_sha256, self.start_token = tokenizer_sha256, start_token
        tokens, starts = self.payload["tokens"], self.payload["doc_starts"]
        if tokens.ndim != 1 or starts.ndim != 1 or not starts.numel() or int(starts[0]) != 0:
            raise ValueError("Document caches need flat tokens and starts beginning at zero")
        if (
            tokens.dtype not in (torch.int32, torch.int64)
            or starts.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Token and document indices must be integer tensors")
        if (
            not tokens.numel() or int(starts[-1]) >= tokens.numel()
            or torch.any(starts[1:] <= starts[:-1])
        ):
            raise ValueError("Document starts must increase within nonempty tokens")

    def identity(self):
        values = {
            key: tensor_identity(value) if isinstance(value, torch.Tensor) else value
            for key, value in self.payload.items()
        }
        return dict(
            corpus_id=self.corpus_id,
            dataset_revision=self.dataset_revision,
            tokenizer_sha256=self.tokenizer_sha256,
            start_token=self.start_token,
            unique_tokens=self.payload["tokens"].numel(),
            cache_sha256=content_hash(values),
            tokens_sha256=tensor_identity(self.payload["tokens"])["sha256"],
            document_boundaries_sha256=tensor_identity(self.payload["doc_starts"])["sha256"],
            file_sha256=sha256_file(self.path) if self.path else None
        )

    def batches(self, model, data, *, training=False, include_source_indices=False):
        return build_batches(
            self.payload,
            model,
            data,
            training=training,
            include_source_indices=include_source_indices
        )
