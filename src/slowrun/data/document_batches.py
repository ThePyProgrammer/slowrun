"""Pack document IDs beside tokens for boundary-aware attention and objectives."""

from pathlib import Path

import torch

from .io import load_tensors


class DocumentBatches:
    """Finite epochs yielding dictionaries accepted by the generic Trainer.

    A target crossing a document boundary is ignored. Position indices remain
    explicit row positions; users may supply their own reset positions to GPT.
    """

    def __init__(
        self,
        data,
        model_spec,
        data_spec,
        *,
        training=True,
        rank=0,
        world_size=1,
        include_source_indices=False
    ):
        data = load_tensors(data) if isinstance(data, (str, Path)) else data
        self.tokens, starts = data["tokens"].long(), data["doc_starts"].long()
        if self.tokens.ndim != 1 or starts.ndim != 1 or not starts.numel() or int(starts[0]) != 0:
            raise ValueError("Flat tokens and document starts beginning at zero are required")
        if torch.any(starts[1:] <= starts[:-1]) or int(starts[-1]) >= self.tokens.numel():
            raise ValueError("Document boundaries must increase within the token stream")
        if (
            self.tokens.numel()
            and (self.tokens.min() < 0 or self.tokens.max() >= model_spec.vocab_size)
        ):
            raise ValueError("Token IDs are outside the model vocabulary")
        self.docs = self.tokens.tensor_split(starts[1:].tolist())
        self.source_docs = torch.arange(self.tokens.numel()).tensor_split(
            starts[1:].tolist()
        ) if include_source_indices else None
        self.batch_size, self.sequence_len = data_spec.batch_size, model_spec.context_length
        if self.batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid batch dimensions or rank")
        self.rank, self.world_size = rank, world_size
        self.shuffle = training and data_spec.document_shuffle
        self.num_batches = self.tokens.numel() // (self.sequence_len
                                                   + 1) // (self.batch_size * world_size)
        if not self.num_batches:
            raise ValueError("Not enough tokens for a complete global batch")
        self.order, self.next_epoch = list(range(len(self.docs))), 1
        self.tokens_per_epoch = self.num_batches * self.batch_size * world_size * self.sequence_len

    def batches(self, epoch=1):
        if self.shuffle:
            if epoch != self.next_epoch:
                raise ValueError("Consume training epochs in order")
            if epoch > 1:
                permutation = torch.randperm(
                    len(self.docs), generator=torch.Generator().manual_seed(epoch)
                )
                self.order = [self.order[i] for i in permutation.tolist()]
            self.next_epoch += 1

        # Pack tokens, document IDs and optional original source offsets in identical row order.
        # Every packed matrix has [rows, sequence_len + 1] before next-token shifting.
        tokens = torch.cat([self.docs[i] for i in self.order])
        ids = torch.cat([torch.full_like(self.docs[i], i) for i in self.order])
        source = torch.cat(
            [self.source_docs[i] for i in self.order]
        ) if self.source_docs is not None else None
        size = self.sequence_len + 1
        rows = tokens.numel() // size
        tokens, ids = tokens[:rows * size].view(rows, size), ids[:rows * size].view(rows, size)
        if source is not None:
            source = source[:rows * size].view(rows, size)
        order = (
            torch.randperm(rows, generator=torch.Generator().manual_seed(epoch + 1000))
            if self.shuffle else torch.arange(rows)
        )

        # Adjacent input/target document IDs must match; ignore cross-document predictions.
        for index in range(self.num_batches):
            start = (index * self.world_size + self.rank) * self.batch_size
            selected = order[start:start + self.batch_size]
            x, y, documents = tokens[selected, :-1], tokens[selected, 1:].clone(), ids[selected]
            y[documents[:, :-1] != documents[:, 1:]] = -1
            batch = dict(
                tokens=x.contiguous(),
                targets=y.contiguous(),
                document_ids=documents[:, :-1].contiguous()
            )
            if source is not None:
                batch['source_indices'] = source[selected, :-1].contiguous()
            yield batch
