"""Sparse additive token-space noise (Cai et al., arXiv:2611.11598v1, §2).

Independent side streams follow the paper's independent-noise control (§5/D).
No label, loss mask, future token value or document blend enters the sampler.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from time import perf_counter

import torch

from .teacher import tensor_hash


@dataclass(frozen=True)
class TokenNoiseDraw:
    ids: torch.Tensor
    coefficients: torch.Tensor
    eligible: torch.Tensor
    metadata: dict


def noise_seed(seed, rank, step, stream, side, substream):
    if (
        any(type(i) is not int or not 0 <= i < 2 ** 63 for i in (seed, rank, step, stream))
        or side not in ('teacher', 'student') or substream not in ('ids', 'weights')
    ):
        raise ValueError('Invalid token-noise stream identity')
    key = json.dumps(
        ['token-noise-v1', seed, rank, step, stream, side, substream], separators=(',', ':')
    )
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % 2 ** 63


def sample_token_noise(
    spec, tokens, *, vocab_size, side, step, rank=0, stream=0, document_ids=None
):
    """None means the exact integer-input path, with no random draws/lookups.

    Draw the full fixed shape so prefix draws do not shift when later positions
    change eligibility. Only eligible positions receive embedding lookups.
    """
    spec.validate(vocab_size=vocab_size)
    if not spec.active(side, step):
        return None
    start = perf_counter()
    if (
        tokens.device.type != 'cpu' or tokens.ndim != 2
        or tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError('Token noise currently requires CPU integer (batch, time) inputs')
    if torch.any((tokens < 0) | (tokens >= vocab_size)):
        raise ValueError('Token noise needs logical vocabulary IDs')
    eligible = torch.ones_like(tokens, dtype=torch.bool)
    for token in spec.protected_ids:
        eligible &= tokens != token
    if document_ids is not None:
        if document_ids.shape != tokens.shape:
            raise ValueError('Noise document IDs must match tokens')
        eligible &= document_ids >= 0
    if not eligible.any():
        return None
    protected = set(spec.protected_ids)
    allowed = torch.tensor([i for i in range(vocab_size) if i not in protected], dtype=torch.long)
    seeds = {
        name: noise_seed(spec.seed, rank, step, stream, side, name)
        for name in ('ids', 'weights')
    }
    generators = {
        name: torch.Generator(device='cpu').manual_seed(value)
        for name, value in seeds.items()
    }
    # Each [batch, time] position draws k token IDs and Gaussian coefficients independently.
    shape = (*tokens.shape, spec.k)
    ids = allowed[torch.randint(len(allowed), shape, generator=generators['ids'])]
    coefficients = torch.randn(shape,
                               generator=generators['weights']) * (spec.sigma / math.sqrt(spec.k))
    metadata = dict(
        side=side,
        step=step,
        rank=rank,
        stream=stream,
        seeds=seeds,
        ids_sha256=tensor_hash(ids),
        coefficients_sha256=tensor_hash(coefficients),
        eligible_sha256=tensor_hash(eligible),
        eligible_positions=int(eligible.sum()),
        extra_embedding_lookups=int(eligible.sum()) * spec.k,
        coefficient_rms=float(coefficients[eligible].square().mean().sqrt()),
        preparation_seconds=perf_counter() - start
    )
    return TokenNoiseDraw(ids, coefficients, eligible, metadata)


def project_token_noise(model, tokens, draw):
    """Map the same token-space distribution through this model's own table.

    Noise precedes input normalization; student gradients include sampled rows.
    Protected/padding positions get no additional embedding lookup or noise.
    """
    start = perf_counter()
    base = model.embedding(tokens)
    # Gather [eligible_positions, k, width], scale by [eligible_positions, k, 1],
    # then sum k to write [eligible_positions, width] into the [batch, time, width] delta.
    delta = torch.zeros_like(base)
    delta[
        draw.eligible
    ] = (model.embedding(draw.ids[draw.eligible])
         * draw.coefficients[draw.eligible].unsqueeze(-1)).sum(-2)
    embeddings = base + delta
    stats = dict(
        draw.metadata,
        embedding_delta_rms=float(delta[draw.eligible].detach().square().mean().sqrt()),
        base_embedding_rms=float(base[draw.eligible].detach().square().mean().sqrt()),
        projection_seconds=perf_counter() - start,
        location='before_input_norm',
        units='token-space Gaussian coefficient scale'
    )
    return embeddings, stats
