"""Q Labs' infinite packed-stream ordering, separate from finite library loaders.

Adapted from tiny/train.py at ee822184ef48d5dc7390f717fe61ae4df32f0526.
See slowrun/THIRD_PARTY_NOTICES. GPT-2 cache metadata remains validated.
"""

from pathlib import Path

import numpy as np
import torch

from slowrun.data.io import load_tensors
from slowrun.data.constants import BOS_ID
from slowrun.studies.protocol import tensor_identity


def complete_global_microbatches(token_count, batch_size, sequence_length, world_size):
    return token_count // (sequence_length + 1) // (batch_size * world_size)


class SourcePackedStream:

    def __init__(
        self,
        data,
        batch_size,
        sequence_length,
        *,
        rank,
        world_size,
        device='cpu',
        doc_shuffle=False,
        vocab_size=50257
    ):
        if (min(batch_size, sequence_length, world_size) < 1 or not 0 <= rank < world_size):
            raise ValueError('Invalid distributed packed-stream dimensions or rank')
        data = load_tensors(data) if isinstance(data, (str, Path)) else data
        tokens, starts = data['tokens'], data['doc_starts']
        if any(value.dtype not in (torch.int32, torch.int64) for value in (tokens, starts)):
            raise ValueError('Distributed token cache and boundaries must contain integers')
        tokens, starts = tokens.long(), starts.long()
        if (
            tokens.ndim != 1 or starts.ndim != 1 or not starts.numel() or starts[0] != 0
            or starts[-1] >= tokens.numel() or torch.any(starts[1:] <= starts[:-1])
            or tokens.min() < 0 or tokens.max() >= vocab_size
        ):
            raise ValueError('Invalid token cache or document boundaries')
        if vocab_size == 50257 and int(data.get('bos_id', -1)) != BOS_ID:
            raise ValueError('Source GPT-2 cache requires BOS/EOT metadata')
        self._tokens, self._starts = tokens, starts
        self.docs = list(tokens.tensor_split(starts[1:].tolist()))
        self.default_shuffle_seed = int(data.get('seq_shuffle_seed', 42))
        self.rank, self.world_size, self.device = rank, world_size, device
        self.B, self.T, self.doc_shuffle = batch_size, sequence_length, doc_shuffle
        self.epoch = 1
        self.batches_read = 0
        self._build()

    def _build(self):
        # Pack contiguous tokens into [sequence_count, T + 1], dropping the short tail.
        tokens = torch.cat(self.docs)
        size = self.T + 1
        count = tokens.numel() // size
        seqs = tokens[:count * size].view(count, size)
        if self.doc_shuffle:
            order = torch.randperm(
                count, generator=torch.Generator().manual_seed(self.epoch + 1000)
            )
        else:
            order = torch.from_numpy(
                np.random.RandomState(self.default_shuffle_seed).permutation(count)
            )
        seqs = seqs[order]
        self.num_steps = complete_global_microbatches(
            tokens.numel(), self.B, self.T, self.world_size
        )
        if not self.num_steps:
            raise ValueError('Not enough sequences for a complete batch on every rank')
        # [steps, ranks, B, T + 1] -> this rank's [steps, B, T + 1].
        usable = self.num_steps * self.B * self.world_size
        self.rank_data = seqs[:usable].view(self.num_steps, self.world_size, self.B,
                                            size)[:, self.rank].contiguous()
        self.total_tokens = usable * self.T
        self.pos = 0

    def __iter__(self):
        return self

    def _advance_epoch(self):
        self.epoch += 1
        if self.doc_shuffle:
            order = torch.randperm(
                len(self.docs), generator=torch.Generator().manual_seed(self.epoch)
            )
            self.docs = [self.docs[i] for i in order.tolist()]
            self._build()
        else:
            self.pos = 0
            order = torch.randperm(
                self.num_steps, generator=torch.Generator().manual_seed(self.epoch)
            )
            self.rank_data = self.rank_data[order]

    def token_identity(self):
        """Identify token values in the same integer representation used during packing."""
        return tensor_identity(self._tokens)

    def resume_identity(self):
        return dict(
            tokens=self.token_identity(),
            starts=tensor_identity(self._starts),
            batch_size=self.B,
            context_length=self.T,
            rank=self.rank,
            world_size=self.world_size,
            doc_shuffle=self.doc_shuffle,
            seq_shuffle_seed=self.default_shuffle_seed
        )

    def restore_cursor(self, batches_read):
        """Rebuild the original cumulative permutations, skipping row transfers."""
        self.docs = list(self._tokens.tensor_split(self._starts[1:].tolist()))
        self.epoch = 1
        self._build()
        if batches_read:
            epochs, offset = divmod(batches_read - 1, self.num_steps)
            for _ in range(epochs):
                self._advance_epoch()
            self.pos = offset + 1
        self.batches_read = batches_read

    def __next__(self):
        if self.pos >= self.num_steps:
            self._advance_epoch()

        # Offset the shared packed row by one token to obtain [B, T] inputs/targets.
        batch = self.rank_data[self.pos].to(self.device, non_blocking=True)
        self.pos += 1
        self.batches_read += 1
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), self.epoch
