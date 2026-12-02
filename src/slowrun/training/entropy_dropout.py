"""Cached predictive entropy, static mean-embedding dropout and matched controls.

Adapted from Wang et al., EMNLP2026, §3/A.4: global frozen train quantile
and exactly count-matched random placement are explicitly local adaptations.
"""

import hashlib
import json
from dataclasses import asdict
from time import perf_counter

import torch
from torch.nn import functional as F

from .teacher import tensor_hash


def entropy_seed(seed, rank, step, stream, substream):
    if (
        any(type(i) is not int or not 0 <= i < 2 ** 63 for i in (seed, rank, step, stream))
        or substream not in ('rate', 'targeted', 'random')
    ):
        raise ValueError('Invalid entropy dropout stream')
    key = json.dumps(
        ['entropy-dropout-v1', seed, rank, step, stream, substream], separators=(',', ':')
    )
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % 2 ** 63


def replace_with_mean(model, tokens, mask, mean):
    # [batch, time, 1] selection broadcasts a detached [width] vector over embeddings.
    if mask.shape != tokens.shape or mask.dtype != torch.bool or mean.shape != (model.spec.width, ):
        raise ValueError('Mean replacement needs a matching boolean mask and width vector')
    return torch.where(mask.unsqueeze(-1), mean.detach(), model.embedding(tokens))


def validate_entropy_runtime(training, runtime):
    if training.entropy_dropout is None:
        return
    training.validate()
    if (
        runtime.device != 'cpu' or runtime.precision != 'fp32' or runtime.compile
        or runtime.attention_backend != 'sdpa'
    ):
        raise ValueError('Entropy dropout currently requires eager CPU FP32 SDPA')


class EntropyInputDropout:

    def __init__(self, spec, model):
        start = perf_counter()
        self.spec = spec.validate(vocab_size=model.spec.vocab_size)
        self.last_metrics = {}
        self.mean = None
        self.cache = None
        self.manifest = None
        self.scorer_info = None
        self.threshold = None
        if spec.max_rate > 0:
            self.cache, self.manifest, self.scorer_info = spec.cache.verify()
            if (
                self.manifest['vocab_size'] != model.spec.vocab_size
                or self.manifest['context_length'] != model.spec.context_length
            ):
                raise ValueError('Entropy dropout model vocabulary/context differs from cache')
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError('Entropy dropout parameters must be FP32')
            tokens, scores = self.cache['tokens'], self.cache['entropy']
            pool = scores >= 0
            for token in spec.protected_ids:
                pool &= tokens != token
            if pool.any() and spec.fraction > 0:
                self.threshold = float(torch.quantile(scores[pool], spec.fraction))
            lengths = torch.diff(
                torch.cat([self.cache['doc_starts'].long(),
                           torch.tensor([tokens.numel()])])
            )
            self.documents = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
            self.mean = model.embedding.weight[:model.spec.vocab_size].detach().mean(0).clone()
        self.setup_seconds = perf_counter() - start

    def mask(self, batch, *, step, total_steps, rank=0, stream=0):
        start = perf_counter()
        upper = self.spec.upper(step, total_steps)
        if self.spec.max_rate == 0 or self.threshold is None or upper == 0:
            return None, dict(
                upper=upper,
                rate=0.0,
                eligible_positions=0,
                gated_positions=0,
                selected_positions=0,
                per_row_counts=[0] * batch['tokens'].size(0),
                seeds=None,
                mask_sha256=None,
                preparation_seconds=perf_counter() - start
            )
        x = batch['tokens']
        ids = batch.get('source_indices')
        docs = batch.get('document_ids')
        if (
            ids is None or docs is None or ids.shape != x.shape or docs.shape != x.shape
            or ids.dtype not in (torch.int32, torch.int64)
            or docs.dtype not in (torch.int32, torch.int64) or ids.device.type != 'cpu'
            or x.device.type != 'cpu' or x.dtype not in (torch.int32, torch.int64)
            or torch.any((ids < -1) | (ids >= self.cache['tokens'].numel()))
        ):
            raise ValueError('Entropy dropout needs aligned CPU source indices and document IDs')
        valid = ids >= 0
        safe = ids.clamp_min(0).long()
        if (
            torch.any((~valid) & (docs >= 0))
            or torch.any(self.cache['tokens'][safe][valid] != x[valid])
            or torch.any(self.documents[safe][valid] != docs[valid])
        ):
            raise ValueError(
                'Entropy dropout batch tokens/documents disagree with cached source indices'
            )

        # Map flat source scores back to [batch, time] through verified source indices.
        scores = self.cache['entropy'][safe]
        eligible = valid & (docs >= 0) & (scores >= 0)
        for token in self.spec.protected_ids:
            eligible &= x != token
        gate = eligible & (scores <= self.threshold)
        seeds = {
            name: entropy_seed(self.spec.seed, rank, step, stream, name)
            for name in ('rate', 'targeted', 'random')
        }
        generators = {name: torch.Generator().manual_seed(value) for name, value in seeds.items()}
        rate = float(torch.rand((), generator=generators['rate'])) * upper
        targeted = (torch.rand(x.shape, generator=generators['targeted']) < rate) & gate
        # Count selected positions per row; the random control preserves those exact counts.
        counts = targeted.sum(-1)
        selected = targeted
        if self.spec.mode == 'random':
            selected = torch.zeros_like(targeted)
            for row, count in enumerate(counts.tolist()):
                choices = eligible[row].nonzero().flatten()
                if count:
                    selected[row,
                             choices[torch.randperm(len(choices), generator=generators['random'])
                                     [:count]]] = True

        stats = dict(
            upper=upper,
            rate=rate,
            eligible_positions=int(eligible.sum()),
            gated_positions=int(gate.sum()),
            selected_positions=int(selected.sum()),
            per_row_counts=counts.tolist(),
            seeds=seeds,
            mask_sha256=tensor_hash(selected),
            gate_sha256=tensor_hash(gate),
            source_indices_sha256=tensor_hash(ids),
            preparation_seconds=perf_counter() - start
        )
        return selected, stats

    def loss(self, objective, model, batch, *, step, total_steps, rank=0, stream=0, passes=None):
        from .objectives import reduce_loss
        mask, metrics = self.mask(
            batch, step=step, total_steps=total_steps, rank=rank, stream=stream
        )
        kwargs = {
            key: value
            for key, value in batch.items()
            if key not in ('tokens', 'targets', 'source_indices', 'loss_mask')
        }
        if mask is None or not mask.any():
            loss = objective(
                model,
                batch['tokens'],
                batch['targets'],
                passes=passes,
                loss_mask=batch.get('loss_mask'),
                **kwargs
            )
        else:
            logits = model.forward_from_embeddings(
                replace_with_mean(model, batch['tokens'], mask, self.mean), passes=passes, **kwargs
            )
            losses = F.cross_entropy(
                logits.flatten(0, 1), batch['targets'].flatten(), ignore_index=-1, reduction='none'
            ).view_as(batch['targets'])
            loss = reduce_loss(losses, batch['targets'], batch.get('loss_mask'))
        self.last_metrics = dict(
            metrics,
            original_inputs_sha256=tensor_hash(batch['tokens']),
            original_labels_sha256=tensor_hash(batch['targets'])
        )
        return loss

    def report(self):
        return dict(
            mean_sha256=tensor_hash(self.mean) if self.mean is not None else None,
            threshold_nats=self.threshold,
            setup_seconds=self.setup_seconds,
            cache=asdict(self.spec.cache)
            if self.spec.cache is not None and self.spec.max_rate > 0 else None,
            location='before_input_norm',
            entropy_units='nats',
            mean_scope='initial_student_logical_vocabulary_static_detached',
            scorer_training_seconds=self.scorer_info['original_training_seconds']
            if self.scorer_info else 0.0,
            cache_generation_seconds=self.spec.cache.generation_seconds
            if self.spec.cache and self.spec.max_rate > 0 else 0.0,
            note='Frozen initial student logical-vocabulary mean; cache load/verification inside student wall, original scorer/cache generation outside. No online scoring in training/evaluation.'
        )
