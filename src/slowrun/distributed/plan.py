"""Freeze full source-runner requests and cache/code identities before launching."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import torch

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.experiment import RuntimeSpec
from slowrun.runtime.distributed import gradient_accumulation_steps
from slowrun.studies import code_identity, content_hash
from slowrun.studies.protocol import tensor_identity, training_from_dict
from slowrun.studies.__main__ import diagnostic_inputs, diagnostic_protocol
from .config import DistributedConfig, SOURCE_COMMIT, SOURCE_SHA256
from .data import SourcePackedStream


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def freeze_plan(directory, request, *, repository):
    """Requires real cache paths and hardware; a hardware template is not executable."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = S.from_dict(request['model']).validate()
    training = training_from_dict(request['training'])
    runtime = RuntimeSpec(**request['runtime'])
    config = DistributedConfig(**request['distributed']).validate()
    world = request['world_size']
    batch = request['batch_size']
    total = request['total_batch_tokens']
    limit = request['max_wall_seconds']
    if (
        type(world) is not int or world < 1 or type(batch) is not int or batch < 1
        or not 0 < limit <= 86400
    ):
        raise ValueError('Invalid frozen world/batch/time budget')
    accumulation = gradient_accumulation_steps(total, batch, model.context_length, world)
    if accumulation != training.accumulation_steps:
        raise ValueError('Global input-token batch and accumulation disagree')
    if request.get('candidate') != 'live':
        raise ValueError('Initial source-runner recording requires fixed live evaluation')
    if runtime.device == 'cpu':
        if runtime.precision != 'fp32' or runtime.compile or runtime.attention_backend != 'sdpa':
            raise ValueError('CPU plans require eager FP32 SDPA')
    elif runtime.device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count() < world:
            raise ValueError(
                'Freeze CUDA plans on the actual authorized node; templates are not executed plans'
            )
        if runtime.precision != 'bf16' or config.numerics != 'source':
            raise ValueError('CUDA source plans require BF16/source numerics')
    else:
        raise ValueError('Freeze an explicit cpu or cuda device')

    # Validate real inputs and record content identities before writing an executable plan.
    caches = {}
    for name in ('train', 'report'):
        path = Path(request['caches'][name]).resolve()
        payload = torch.load(path, weights_only=True, map_location='cpu')
        loader = SourcePackedStream(
            payload,
            batch,
            model.context_length,
            rank=0,
            world_size=world,
            vocab_size=model.vocab_size,
            doc_shuffle=request['document_shuffle'] if name == 'train' else False
        )
        caches[name] = dict(
            path=str(path),
            sha256=sha256_file(path),
            tokens=tensor_identity(payload['tokens']),
            doc_starts=tensor_identity(payload['doc_starts']),
            global_scored_positions=loader.total_tokens,
            complete_global_microbatches=loader.num_steps,
            source_unique_tokens=payload['tokens'].numel()
        )
    byte_path = Path(request['byte_counts']).resolve()
    counts = torch.load(byte_path, weights_only=True, map_location='cpu')
    if counts.ndim != 1 or counts.numel() != model.vocab_size or torch.any(counts < 0):
        raise ValueError('Invalid tokenizer byte counts')

    # Frozen hardware, identities and timer boundaries are checked again at execution.
    plan = dict(
        schema_version=1,
        request=request,
        model=model.to_dict(),
        training=asdict(training),
        runtime=asdict(runtime),
        distributed=asdict(config),
        caches=caches,
        byte_counts=dict(
            path=str(byte_path), sha256=sha256_file(byte_path), tensor=tensor_identity(counts)
        ),
        code=code_identity(repository),
        source_commit=SOURCE_COMMIT,
        source_sha256=SOURCE_SHA256,
        hardware=dict(
            world_size=world,
            python=sys.version,
            torch=torch.__version__,
            platform=platform.platform(),
            threads=torch.get_num_threads(),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            devices=[torch.cuda.get_device_name(i)
                     for i in range(world)] if runtime.device == 'cuda' else ['CPU'] * world
        ),
        nominal_updates=max(
            1, round(caches['train']['global_scored_positions'] * training.epochs / total)
        ),
        tokenizer_provenance=request.get('tokenizer_provenance'),
        dataset_provenance=request.get('dataset_provenance'),
        decision_rule='Complete source stream epoch termination, finite metrics, rank agreement and all hashes. For diagnostic: final clean train CE below initial; serial reference at rtol1e-4/atol1e-5. Fixed live, no report selection or gain/speed claim.',
        timer='Per-rank entry through verification/group/setup/train/evaluation/checkpoints; parent launcher additionally records spawn/join wall. Checks at phase boundaries cannot preempt Torch. Final root serialization/hash separate; no prewarmed kernels; cold compile included in measured work.'
    )
    plan = json.loads(json.dumps(plan, allow_nan=False))
    write_json(directory / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    return plan


def freeze_diagnostic(directory, *, repository):
    start = perf_counter()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    datasets, counts = diagnostic_inputs()
    reference, *_ = diagnostic_protocol(repository)
    for name in ('train', 'report'):
        payload = dict(datasets[name].payload, bos_id=0, seq_shuffle_seed=42)
        torch.save(payload, directory / f'{name}.pt')
    torch.save(counts, directory / 'byte_counts.pt')
    raw = reference.to_dict()
    training = raw['training']
    training['ema_every'] = 1
    request = dict(
        purpose='authored_text_cpu_diagnostic',
        model=raw['model'],
        training=training,
        runtime=raw['runtime'],
        distributed=asdict(DistributedConfig(numerics='fp32_reference')),
        world_size=2,
        batch_size=2,
        total_batch_tokens=128,
        document_shuffle=True,
        max_wall_seconds=180,
        candidate='live',
        caches={name: str((directory / f'{name}.pt').resolve())
                for name in ('train', 'report')},
        byte_counts=str((directory / 'byte_counts.pt').resolve()),
        tokenizer_provenance='Authored ASCII byte tokenizer; one byte/token, not GPT-2.',
        dataset_provenance={name: datasets[name].identity()
                            for name in ('train', 'report')}
    )
    plan = freeze_plan(directory, request, repository=repository)
    write_json(
        directory / 'preparation.json',
        dict(initial_preparation_seconds=perf_counter() - start, training_launched=False)
    )
    return plan


def load_plan(path, *, repository):
    envelope = json.loads(Path(path).read_text())
    plan = envelope['plan']
    if envelope['plan_sha256'] != content_hash(plan):
        raise ValueError('Frozen distributed plan changed')
    if code_identity(repository) != plan['code']:
        raise ValueError('Distributed code identity differs from frozen plan')
    if sha256_file(Path(repository) / 'scripts/current/train.py') != plan['source_sha256']:
        raise ValueError('Pinned source changed')
    if (
        torch.__version__ != plan['hardware']['torch']
        or torch.get_num_threads() != plan['hardware']['threads']
    ):
        raise ValueError('Frozen Torch version/thread count differs')
    if torch.get_float32_matmul_precision() != plan['hardware']['float32_matmul_precision']:
        raise ValueError('Frozen float32 matmul precision differs')
    for entry in list(plan['caches'].values()) + [plan['byte_counts']]:
        if sha256_file(entry['path']) != entry['sha256']:
            raise ValueError('Frozen distributed input cache changed')
    return plan
