"""Verified same-corpus study artifacts and privately owned frozen CPU teachers."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun.data.io import sha256_file
from slowrun.models.checkpoint import load_model


def require_sha(value):
    if (
        not isinstance(value, str) or len(value) != 64
        or any(c not in '0123456789abcdef' for c in value)
    ):
        raise ValueError('A full SHA-256 identity is required')


def tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    return hashlib.sha256(
        json.dumps(
            dict(dtype=str(value.dtype), shape=list(value.shape), sha256=digest), sort_keys=True
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class TeacherArtifact:
    checkpoint_path: str
    checkpoint_sha256: str
    protocol_path: str
    protocol_sha256: str
    result_path: str
    result_sha256: str
    manifest_path: str
    manifest_sha256: str
    source_commit: str
    tokenizer_sha256: str
    training_cache_sha256: str

    def validate(self):
        for key, value in asdict(self).items():
            if key.endswith('_sha256'):
                require_sha(value)
            elif key.endswith('_path') and (not isinstance(value, str) or not value):
                raise ValueError('Teacher artifact paths must be explicit')
        if (
            not isinstance(self.source_commit, str) or len(self.source_commit) != 40
            or any(c not in '0123456789abcdef' for c in self.source_commit)
        ):
            raise ValueError('Teacher source revision must be a full Git SHA')
        return self

    @classmethod
    def from_study(cls, protocol_path, directory):
        from slowrun.studies.protocol import StudyProtocol
        directory = Path(directory).resolve()
        protocol_path = Path(protocol_path).resolve()
        protocol = StudyProtocol.load(protocol_path)
        p = protocol.to_dict()
        result = json.loads((directory / 'result.json').read_text())
        if result.get('status') != 'complete' or 'live' not in result.get('checkpoints', {}):
            raise ValueError('Teacher requires a completed study and fixed live checkpoint')
        checkpoint = directory / result['checkpoints']['live']['file']
        artifact = cls(
            checkpoint.as_posix(), sha256_file(checkpoint), protocol_path.as_posix(),
            protocol.sha256, (directory / 'result.json').as_posix(),
            sha256_file(directory / 'result.json'), (directory / 'artifacts.json').as_posix(),
            sha256_file(directory / 'artifacts.json'), p['provenance']['package']['commit'],
            p['splits']['train']['tokenizer_sha256'], p['splits']['train']['cache_sha256']
        )
        artifact.verify()
        return artifact

    def verify(self):
        self.validate()
        for path, digest in (
            (self.checkpoint_path, self.checkpoint_sha256), (self.result_path, self.result_sha256),
            (self.manifest_path, self.manifest_sha256)
        ):
            if sha256_file(path) != digest:
                raise ValueError('Teacher artifact file changed after declaration')
        envelope = json.loads(Path(self.protocol_path).read_text())
        raw = envelope['protocol']
        objective = raw['training']['objective']
        if objective.get('distillation') is not None:
            raise ValueError(
                'Teacher must be a single ordinary-CE study, not an external or distilled chain'
            )
        from slowrun.studies.protocol import StudyProtocol
        from slowrun.experiment import DataSpec
        protocol = StudyProtocol.load(self.protocol_path)
        p = protocol.to_dict()
        training = p['training']
        runtime = p['runtime']
        if (
            protocol.sha256 != self.protocol_sha256
            or p['provenance']['package']['commit'] != self.source_commit
            or p['splits']['train']['tokenizer_sha256'] != self.tokenizer_sha256
            or p['splits']['train']['cache_sha256'] != self.training_cache_sha256
        ):
            raise ValueError(
                'Teacher protocol/source/tokenizer/cache declaration differs from actual evidence'
            )
        if (
            objective['kind'] != 'ce' or objective['backend'] != 'torch'
            or objective.get('mir') is not None
            or (p['model'].get('sparsity') is not None and p['model']['sparsity']['rate'] > 0)
            or training.get('entropy_dropout') is not None
            or training.get('step_strategy') is not None or training.get('corruption') is not None
            or training.get('attention_windows') is not None or training['meta']['every']
            or DataSpec(**p['data']).transform_specs or runtime['device'] != 'cpu'
            or runtime['precision'] != 'fp32' or runtime['compile']
            or runtime['attention_backend'] != 'sdpa' or p['selection'] != {
                'kind': 'fixed',
                'fixed_candidate': 'live'
            }
        ):
            raise ValueError('Teacher requires a fixed-live plain CE CPU FP32 SDPA study')
        result = json.loads(Path(self.result_path).read_text())
        manifest = json.loads(Path(self.manifest_path).read_text())
        if (
            result['status'] != 'complete' or result['selected_candidate'] != 'live'
            or result['protocol_sha256'] != self.protocol_sha256 or result['planned_updates'] < 1
            or result['applied_updates'] != result['planned_updates']
            or result['attempted_updates'] != result['planned_updates']
            or manifest['protocol_sha256'] != self.protocol_sha256
        ):
            raise ValueError(
                'Teacher needs a complete applied training horizon and matching protocol'
            )
        directory = Path(self.result_path).parent
        if (
            Path(self.checkpoint_path
                 ).resolve() != (directory / result['checkpoints']['live']['file']).resolve()
            or result['checkpoints']['live']['sha256'] != self.checkpoint_sha256
            or manifest['sha256'].get(Path(self.result_path).name) != self.result_sha256
        ):
            raise ValueError('Teacher checkpoint/result linkage disagrees')
        for name, digest in manifest['sha256'].items():
            candidate = (directory / name).resolve()
            if (
                not candidate.is_relative_to(directory.resolve())
                or sha256_file(candidate) != digest
            ):
                raise ValueError('Teacher training artifact manifest does not verify')
        payload = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        if (
            payload.get('format_version') != 1 or payload.get('dtype') != 'float32'
            or payload['spec'] != p['model']
            or payload['metadata'].get('protocol_sha256') != self.protocol_sha256
        ):
            raise ValueError(
                'Teacher checkpoint architecture/precision/provenance differs from protocol'
            )
        cost = result['timings']['wall_through_scoring_seconds'] + manifest[
            'final_serialization_and_hashing_seconds']
        if not isinstance(cost, (int, float)) or not 0 < cost < float('inf'):
            raise ValueError('Teacher original complete training cost must be finite and positive')
        return dict(
            protocol=p,
            result=result,
            original_training_seconds=cost,
            checkpoint_bytes=Path(self.checkpoint_path).stat().st_size
        )

    def verify_student(self, student_protocol):
        info = self.verify()
        teacher = info['protocol']
        student = student_protocol
        if (
            teacher['splits']['train'] != student['splits']['train']
            or teacher['byte_counts'] != student['byte_counts']
            or teacher['model']['vocab_size'] != student['model']['vocab_size']
            or teacher['model']['context_length'] != student['model']['context_length']
        ):
            raise ValueError(
                'Teacher/student training split, tokenizer, byte table, vocabulary or context mismatch'
            )
        return info


class FrozenTeacher:
    """Private model, outside student optimizer ownership; no cached soft targets."""

    def __init__(self, artifact, student_spec, *, tokenizer_sha256, training_cache_sha256):
        start = perf_counter()
        self.artifact = artifact
        self.info = artifact.verify()
        if (
            artifact.tokenizer_sha256 != tokenizer_sha256
            or artifact.training_cache_sha256 != training_cache_sha256
        ):
            raise ValueError('Student tokenizer/training cache differs from declared teacher')
        with torch.random.fork_rng(devices=[]):
            self.model = load_model(artifact.checkpoint_path, backend='sdpa', device='cpu')
        if (
            self.model.spec.vocab_size != student_spec.vocab_size
            or self.model.spec.context_length != student_spec.context_length
            or any(p.dtype != torch.float32 for p in self.model.parameters())
        ):
            raise ValueError('Teacher/student vocabulary, context or FP32 parameters disagree')

        # Keep teacher parameters outside student ownership and snapshot all persistent tensors.
        self.model.eval().requires_grad_(False)
        self.tensors = list(self.model.parameters()) + list(self.model.buffers())
        self.snapshot = [tensor.detach().clone() for tensor in self.tensors]
        self.versions = self._versions()
        self.initial_fingerprint = self.fingerprint()
        self.stats = dict(
            attempted_calls=0,
            completed_calls=0,
            attempted_input_tokens=0,
            completed_input_tokens=0,
            completed_recurrent_token_visits=0,
            inference_seconds=0.0,
            integrity_restorations=0,
            returned_logit_storage_highwater_bytes=0
        )
        self.last_noise = None
        self.load_seconds = perf_counter() - start

    def _versions(self):
        return (
            [tensor._version for tensor in self.tensors], [
                (p.requires_grad, p.grad is None) for p in self.model.parameters()
            ]
        )

    def fingerprint(self):
        value = dict(
            tensors=[tensor_hash(t) for t in self.tensors],
            parameters=[
                dict(
                    requires_grad=p.requires_grad,
                    grad=None if p.grad is None else tensor_hash(p.grad)
                ) for p in self.model.parameters()
            ],
            modes=[module.training for module in self.model.modules()]
        )
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def restore(self):
        with torch.no_grad():
            for tensor, original in zip(self.tensors, self.snapshot):
                tensor.copy_(original)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.versions = self._versions()
        self.stats['integrity_restorations'] += 1

    def verify_state(self):
        if self.fingerprint() != self.initial_fingerprint:
            self.restore()
            raise ValueError('Frozen teacher state changed and was restored')

    @torch.no_grad()
    def logits(self, tokens, *, positions=None, document_ids=None, noise_draw=None):
        if tokens.device.type != 'cpu':
            raise ValueError('Frozen teacher inference requires CPU inputs')
        if self._versions() != self.versions:
            self.restore()
            raise ValueError('Frozen teacher state changed before inference and was restored')
        modes = [(module, module.training) for module in self.model.modules()]
        self.stats['attempted_calls'] += 1
        self.stats['attempted_input_tokens'] += tokens.numel()
        start = perf_counter()
        failed = True
        self.last_noise = None

        # Inference returns [batch, time, logical_vocab]; caller owns the returned storage.
        try:
            self.model.eval()
            with torch.random.fork_rng(devices=[]):
                if noise_draw is None:
                    logits = self.model(tokens, positions=positions, document_ids=document_ids)
                else:
                    from .token_noise import project_token_noise
                    self.stats['noisy_attempted_calls'
                               ] = self.stats.get('noisy_attempted_calls', 0) + 1
                    self.stats['noise_extra_embedding_lookups'] = self.stats.get(
                        'noise_extra_embedding_lookups', 0
                    ) + noise_draw.metadata['extra_embedding_lookups']
                    embeddings, self.last_noise = project_token_noise(
                        self.model, tokens, noise_draw
                    )
                    logits = self.model.forward_from_embeddings(
                        embeddings, positions=positions, document_ids=document_ids
                    )
            self.stats['completed_calls'] += 1
            self.stats['completed_input_tokens'] += tokens.numel()
            self.stats['completed_recurrent_token_visits'] += tokens.numel(
            ) * self.model.execution.passes
            self.stats['returned_logit_storage_highwater_bytes'] = max(
                self.stats['returned_logit_storage_highwater_bytes'],
                logits.untyped_storage().nbytes()
            )
            failed = False
            return logits
        finally:
            for module, flag in modes:
                module.training = flag
            self.stats['inference_seconds'] += perf_counter() - start
            if self._versions() != self.versions:
                self.restore()
                if not failed:
                    raise ValueError(
                        'Frozen teacher state changed during inference and was restored'
                    )

    def report(self):
        return dict(
            artifact=asdict(self.artifact),
            **self.stats,
            load_verify_snapshot_seconds=self.load_seconds,
            original_training_seconds=self.info['original_training_seconds'],
            checkpoint_bytes=self.info['checkpoint_bytes'],
            original_training_work={
                key: self.info['result'][key]
                for key in (
                    'unique_training_tokens', 'input_token_presentations', 'valid_training_targets',
                    'applied_updates', 'forward_input_tokens', 'recurrent_forward_token_visits',
                    'objective_calls'
                )
            },
            snapshot_tensor_bytes=sum(t.numel() * t.element_size() for t in self.snapshot),
            initial_fingerprint=self.initial_fingerprint,
            final_fingerprint=self.fingerprint(),
            state_unchanged=self.fingerprint() == self.initial_fingerprint,
            timer_scope='Load/verify/snapshot and inference are inside student wall; original teacher training is outside. Returned storage is not process peak memory.'
        )
