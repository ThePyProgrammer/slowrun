"""Finite document batches and the legacy infinite chunk-cache loader.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .constants import BOS_ID
from .io import load_tensors


class PackedData:
    """Finite, deterministic document-shuffled epochs using TinyConfig fields.

    Shard the common sequence permutation into disjoint rank microbatches.
    Consume training epochs in order; validation can be repeated freely.
    """

    def __init__(self, data, cfg, shuffle, *, rank=0, world_size=1):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid rank or world size")
        if cfg.device_batch_size < 1 or cfg.sequence_len < 1:
            raise ValueError("Batch size and sequence length must be positive")
        self.rank, self.world_size = rank, world_size
        self.data = load_tensors(data) if isinstance(data, (str, Path)) else data
        self.cfg, self.shuffle = cfg, shuffle
        self.tokens = self.data["tokens"].long()
        self.starts = self.data["doc_starts"].long()
        if self.tokens.ndim != 1 or self.starts.ndim != 1:
            raise ValueError("Tokens and document starts must be one-dimensional")
        if (
            not self.starts.numel() or self.starts[0] != 0
            or self.tokens.numel() < cfg.device_batch_size * (cfg.sequence_len + 1)
        ):
            raise ValueError("Not enough valid data for one complete microbatch")
        if self.tokens.min() < 0 or self.tokens.max() >= cfg.vocab_size:
            raise ValueError("Token IDs do not match the configured vocabulary")
        if self.starts[-1] >= self.tokens.numel() or torch.any(self.starts[1:] <= self.starts[:-1]):
            raise ValueError("Document starts must be strictly increasing and in range")
        if cfg.vocab_size == 50257 and int(self.data.get("bos_id", -1)) != BOS_ID:
            raise ValueError("Expected GPT-2 BOS/EOT metadata")
        self.docs = self.tokens.tensor_split(self.starts[1:].tolist())
        self.order = list(range(len(self.docs)))
        self.next_epoch = 1
        self.num_batches = self.tokens.numel() // (cfg.sequence_len
                                                   + 1) // (cfg.device_batch_size * world_size)
        if not self.num_batches:
            raise ValueError("Not enough data for a complete batch on every rank")
        self.tokens_per_epoch = self.num_batches * cfg.device_batch_size * cfg.sequence_len * world_size

    def batches(self, epoch=1):
        if self.shuffle:
            if epoch != self.next_epoch:
                raise ValueError("Training epochs must be visited in order")
            if epoch > 1:
                permutation = torch.randperm(
                    len(self.docs), generator=torch.Generator().manual_seed(epoch)
                )
                self.order = [self.order[i] for i in permutation.tolist()]
            self.next_epoch += 1

        # Pack [sequence_count, T + 1] rows after document ordering; discard the short tail.
        tokens = torch.cat([self.docs[i] for i in self.order]) if self.shuffle else self.tokens
        count = tokens.numel() // (self.cfg.sequence_len + 1)
        seqs = tokens[:count * (self.cfg.sequence_len + 1)].view(count, self.cfg.sequence_len + 1)
        if self.shuffle:
            perm = torch.randperm(count, generator=torch.Generator().manual_seed(epoch + 1000))
        else:
            perm = torch.from_numpy(
                np.random.RandomState(int(self.data.get("seq_shuffle_seed",
                                                        42))).permutation(count)
            )

        # Slice the common row permutation into disjoint [batch, T + 1] rank batches.
        global_batch_size = self.cfg.device_batch_size * self.world_size
        for batch_index in range(self.num_batches):
            start = batch_index * global_batch_size + self.rank * self.cfg.device_batch_size
            batch = seqs[perm[start:start + self.cfg.device_batch_size]]
            yield batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


class ChunkedDataLoader:
    """Pre-tokenized chunk dataloader. Yields (inputs, targets, epoch) forever."""

    def __init__(self, filepath, B, T, device="cpu", *, rank=0, world_size=1):
        if B < 1 or T < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid batch dimensions or rank")
        data = load_tensors(filepath)
        chunks = data['chunks']
        valid_counts = data['valid_counts']
        file_B = data['batch_size']
        sequence_size = data['sequence_size']
        if sequence_size != T + 1:
            raise ValueError("Cached sequence size must equal T + 1")

        # Gather all valid sequences into one tensor
        all_seqs = []
        for chunk, vc in zip(chunks, valid_counts):
            rows = chunk.view(file_B, sequence_size)[:vc]
            all_seqs.append(rows)
        all_seqs = torch.cat(all_seqs, dim=0).long()  # (N, T+1)

        # Rank sharding: each rank gets every world_size-th batch (no DDP wrapper required).
        seqs_per_step = B * world_size
        num_steps = len(all_seqs) // seqs_per_step
        if num_steps == 0:
            raise ValueError("Not enough sequences for a batch on every rank")
        usable = num_steps * seqs_per_step
        all_seqs = all_seqs[:usable].view(num_steps, world_size, B, sequence_size)

        self.rank_data = all_seqs[:, rank].contiguous()  # (num_steps, B, T+1)
        self.num_steps = num_steps
        self.total_tokens = usable * T  # trainable tokens across all ranks
        self.device = device
        self.pos = 0
        self.epoch = 1

    def __iter__(self):
        return self

    def _shuffle(self):
        """Shuffle batch order for the new epoch, consistent across ranks."""
        g = torch.Generator()
        g.manual_seed(self.epoch)
        perm = torch.randperm(self.num_steps, generator=g)
        self.rank_data = self.rank_data[perm]

    def __next__(self):
        if self.pos >= self.num_steps:
            self.pos = 0
            self.epoch += 1
            self._shuffle()
        batch = self.rank_data[self.pos].to(self.device, non_blocking=True)
        self.pos += 1
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), self.epoch
