"""Causal source-token distribution entropy and verified same-corpus cache files."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun.data.io import sha256_file
from .teacher import TeacherArtifact, FrozenTeacher, require_sha

POLICY = 'document-prefix-next-token-nats/nonoverlapping-context-chunks/v1'


def categorical_entropy(logits, vocab_size):
    if logits.size(-1) < vocab_size or vocab_size < 1:
        raise ValueError('Invalid entropy vocabulary')
    logits = logits[..., :vocab_size].float()
    if not torch.isfinite(logits).all():
        raise ValueError('Entropy needs finite real-vocabulary logits')
    # Sum the logical vocabulary axis, returning one entropy (nats) per leading position.
    logp = logits.log_softmax(-1)
    return -(logp.exp() * logp).sum(-1)


@dataclass(frozen=True)
class EntropyCacheArtifact:
    cache_path: str
    cache_sha256: str
    manifest_path: str
    manifest_sha256: str
    generation_seconds: float

    def validate(self):
        require_sha(self.cache_sha256)
        require_sha(self.manifest_sha256)
        if (
            not self.cache_path or not self.manifest_path
            or type(self.generation_seconds) not in (int, float)
            or not 0 < self.generation_seconds < float('inf')
        ):
            raise ValueError('Entropy cache needs paths and measured positive generation seconds')
        return self

    def verify(self, student_protocol=None):
        from slowrun.studies.protocol import tensor_identity
        self.validate()
        if (
            sha256_file(self.cache_path) != self.cache_sha256
            or sha256_file(self.manifest_path) != self.manifest_sha256
        ):
            raise ValueError('Entropy cache or manifest changed')
        m = json.loads(Path(self.manifest_path).read_text())
        payload = torch.load(self.cache_path, map_location='cpu', weights_only=True)
        if (
            m['schema_version'] != 1 or m['policy'] != POLICY
            or m['cache_sha256'] != self.cache_sha256 or payload['format_version'] != 1
        ):
            raise ValueError('Entropy cache policy/file linkage differs')
        scorer = TeacherArtifact(**m['scorer'])
        info = scorer.verify()
        if (
            info['protocol']['splits']['train'] != m['train']
            or info['protocol']['byte_counts'] != m['byte_counts']
            or info['protocol']['data'] != m['data']
            or info['protocol']['model']['context_length'] != m['context_length']
            or info['protocol']['model']['vocab_size'] != m['vocab_size']
        ):
            raise ValueError('Entropy cache scorer/source/packing identities differ')
        for key in ('tokens', 'doc_starts', 'entropy'):
            if tensor_identity(payload[key]) != m['tensors'][key]:
                raise ValueError('Entropy cache tensor identity differs')
        tokens, starts, scores = payload['tokens'], payload['doc_starts'], payload['entropy']
        if (
            tensor_identity(tokens)['sha256'] != m['train']['tokens_sha256']
            or tensor_identity(starts)['sha256'] != m['train']['document_boundaries_sha256']
            or scores.shape != tokens.shape or scores.dtype != torch.float32
            or not torch.isfinite(scores).all() or torch.any(scores < -1)
            or torch.any(scores[starts.long()] != -1)
        ):
            raise ValueError('Entropy cache source-token alignment or scores differ')
        valid = torch.ones_like(scores, dtype=torch.bool)
        valid[starts.long()] = False
        if torch.any(scores[valid] < 0):
            raise ValueError('Noninitial source positions need entropy scores')
        if self.generation_seconds < m['pre_manifest_seconds']:
            raise ValueError('Incomplete entropy generation cost')
        if student_protocol is not None:
            p = student_protocol
            if (
                p['splits']['train'] != m['train'] or p['byte_counts'] != m['byte_counts']
                or p['data'] != m['data'] or p['model']['vocab_size'] != m['vocab_size']
                or p['model']['context_length'] != m['context_length']
            ):
                raise ValueError('Entropy cache student source/tokenizer/packing/context differs')
        return payload, m, info


def build_entropy_cache(scorer, dataset, data_spec, byte_counts, directory, *, budget=None):
    """Score only the verified training source, without reading labels/report data."""
    from slowrun.studies.protocol import tensor_identity, code_identity
    start = perf_counter()
    info = scorer.verify()
    p = info['protocol']
    if (
        dataset.identity() != p['splits']['train']
        or tensor_identity(byte_counts) != p['byte_counts'] or asdict(data_spec) != p['data']
        or not data_spec.document_attention or data_spec.transform_specs
    ):
        raise ValueError(
            'Entropy scoring requires the exact scorer training source and document packing contract'
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    from slowrun import specs as S
    provider = FrozenTeacher(
        scorer,
        S.from_dict(p['model']),
        tokenizer_sha256=scorer.tokenizer_sha256,
        training_cache_sha256=scorer.training_cache_sha256
    )
    tokens = dataset.payload['tokens'].clone()
    starts = dataset.payload['doc_starts'].clone()
    scores = torch.full(tokens.shape, -1., dtype=torch.float32)
    calls = presentations = 0
    try:
        # [1, chunk_time, vocab] predictions at position i score source token i + 1.
        # Never score across a document boundary; first document tokens retain sentinel -1.
        boundaries = [*starts.tolist(), tokens.numel()]
        for left, right in zip(boundaries, boundaries[1:]):
            for offset in range(left, right - 1, p['model']['context_length']):
                if budget is not None:
                    budget.check()
                end = min(offset + p['model']['context_length'], right - 1)
                x = tokens[offset:end].long().unsqueeze(0)
                logits = provider.logits(x)
                scores[offset + 1:end
                       + 1] = categorical_entropy(logits, p['model']['vocab_size']).squeeze(0)
                calls += 1
                presentations += x.numel()
        provider.verify_state()
    finally:
        provider.verify_state()

    # Publish source-aligned scores and their identities after scorer integrity verification.
    payload = dict(format_version=1, tokens=tokens, doc_starts=starts, entropy=scores)
    cache = directory / 'entropy.pt'
    with cache.open('xb') as file:
        torch.save(payload, file)
    digest = sha256_file(cache)
    m = dict(
        schema_version=1,
        policy=POLICY,
        generation_code=code_identity(Path(__file__).resolve().parents[3]),
        cache_sha256=digest,
        scorer=asdict(scorer),
        train=dataset.identity(),
        byte_counts=tensor_identity(byte_counts),
        data=asdict(data_spec),
        context_length=p['model']['context_length'],
        vocab_size=p['model']['vocab_size'],
        tensors={key: tensor_identity(payload[key])
                 for key in ('tokens', 'doc_starts', 'entropy')},
        scorer_state=provider.report(),
        forward_calls=calls,
        input_presentations=presentations,
        scored_source_positions=int((scores >= 0).sum()),
        pre_manifest_seconds=perf_counter() - start,
        timer='Generation includes verification, load, scoring, cache serialization and hashing; descriptor duration also includes manifest serialization/hash, excludes caller descriptor publication.'
    )
    manifest = directory / 'manifest.json'
    with manifest.open('x', encoding='utf-8') as file:
        json.dump(m, file, indent=2, allow_nan=False)
    manifest_digest = sha256_file(manifest)
    artifact = EntropyCacheArtifact(
        cache.resolve().as_posix(), digest,
        manifest.resolve().as_posix(), manifest_digest,
        perf_counter() - start
    )
    if budget is not None:
        budget.check()
    return artifact
