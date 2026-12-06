"""Freeze full source-runner requests and cache/code identities before launching."""

from dataclasses import asdict
import json
import math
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
from slowrun.studies.protocol import tensor_identity, training_from_dict, validate_study_splits
from slowrun.studies.__main__ import diagnostic_inputs, diagnostic_protocol
from .config import DistributedConfig, SOURCE_COMMIT, SOURCE_SHA256
from .data import SourcePackedStream


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def runtime_identity(device, world):
    identity = dict(
        world_size=world,
        python=sys.version,
        torch=torch.__version__,
        platform=platform.platform(),
        threads=torch.get_num_threads(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        devices=['CPU'] * world
    )
    if device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count() < world:
            raise ValueError('The frozen CUDA topology requires an available device per rank')
        properties = [torch.cuda.get_device_properties(i) for i in range(world)]
        identity.update(
            devices=[gpu.name for gpu in properties],
            cuda_device_uuids=[
                str(gpu.uuid) if getattr(gpu, 'uuid', None) else None for gpu in properties
            ],
            device_memory_bytes=[gpu.total_memory for gpu in properties],
            capabilities=[[gpu.major, gpu.minor] for gpu in properties],
            cuda=torch.version.cuda,
            nccl=list(torch.cuda.nccl.version())
        )
    return identity


def require_h100(hardware):
    devices = hardware['devices']
    if len(devices) != 8 or any(
        'H100' not in name.replace('-', ' ').upper().split() for name in devices
    ):
        raise ValueError('Target launches require eight NVIDIA H100 devices')


def _validate_inputs(caches, request):
    provenance = request.get('dataset_provenance')
    tokenizer = request.get('tokenizer_provenance')
    if not isinstance(provenance, dict) or provenance.keys() != caches.keys():
        raise ValueError('Dataset provenance is required for every frozen split')
    if not isinstance(tokenizer, dict) or not tokenizer.get('name'):
        raise ValueError('Tokenizer provenance is required')

    splits = []
    for name, cache in caches.items():
        source = provenance[name]
        if not isinstance(source, dict):
            raise ValueError(f'Invalid dataset provenance for {name}')
        identity = dict(
            cache_sha256=cache['sha256'],
            tokens_sha256=cache['tokens']['sha256'],
            document_boundaries_sha256=cache['doc_starts']['sha256'],
            unique_tokens=cache['source_unique_tokens']
        )
        for key in ('tokens_sha256', 'document_boundaries_sha256', 'unique_tokens'):
            if key in source and source[key] != identity[key]:
                raise ValueError(f'Frozen {name} provenance differs from the actual {key}')
        if source.get('file_sha256') and source['file_sha256'] != cache['sha256']:
            raise ValueError(f'Frozen {name} provenance differs from the actual cache file')
        if source.get('tokenizer_sha256') != tokenizer.get('sha256'):
            raise ValueError(f'Frozen {name} provenance requires the declared tokenizer')
        try:
            identity.update(
                {
                    key: source[key]
                    for key in ('corpus_id', 'dataset_revision', 'start_token', 'tokenizer_sha256')
                }
            )
        except KeyError as error:
            raise ValueError(f'Missing {name} provenance field {error.args[0]}') from error
        # Provenance binds the original storage bytes; duplicate detection compares token IDs.
        identity['tokens_sha256'] = cache.get('token_values_sha256', identity['tokens_sha256'])
        splits.append(identity)
    validate_study_splits(splits)


def training_budget(request):
    """Validate a planned training clock independently of the whole-process ceiling."""
    budget = request.get('training_budget')
    if budget is None:
        return None
    if not isinstance(budget, dict) or budget.keys() != {'seconds', 'step_reserve_seconds'}:
        raise ValueError('Training budget requires seconds and step_reserve_seconds')
    seconds, reserve = budget['seconds'], budget['step_reserve_seconds']
    if (
        any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (seconds, reserve)
        ) or not 0 < reserve < seconds < request['max_wall_seconds']
        or request.get('max_steps') is not None
    ):
        raise ValueError('Training budget requires 0 < reserve < training < wall and no update cap')
    return budget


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
    roles = set(request['caches'])
    score_split = request.get('evaluation_split', 'report')
    if (
        not {'train', 'report'} <= roles or roles - {'train', 'calibration', 'report'}
        or score_split not in ('calibration', 'report') or score_split not in roles
    ):
        raise ValueError(
            'Freeze train/report and any calibration split before selecting an evaluator'
        )
    max_steps = request.get('max_steps')
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError('The frozen update limit must be a positive integer')
    timed = training_budget(request)
    if type(request.get('score_training_cache', True)) is not bool:
        raise ValueError('score_training_cache must be a boolean')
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
    for name in sorted(roles):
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
        tokens = tensor_identity(payload['tokens'])
        token_values = tokens if payload['tokens'].dtype == torch.int64 else loader.token_identity()
        caches[name] = dict(
            path=str(path),
            sha256=sha256_file(path),
            tokens=tokens,
            token_values_sha256=token_values['sha256'],
            doc_starts=tensor_identity(payload['doc_starts']),
            global_scored_positions=loader.total_tokens,
            complete_global_microbatches=loader.num_steps,
            source_unique_tokens=payload['tokens'].numel()
        )
    _validate_inputs(caches, request)
    source_updates = math.ceil(
        caches['train']['complete_global_microbatches'] * training.epochs / accumulation
    )
    if max_steps is not None and max_steps > source_updates:
        raise ValueError('Frozen update limit exceeds the packed source schedule')
    byte_path = Path(request['byte_counts']).resolve()
    byte_sha = sha256_file(byte_path)
    if request.get('byte_counts_sha256', byte_sha) != byte_sha:
        raise ValueError('Frozen byte-count file differs from the declared digest')
    counts = torch.load(byte_path, weights_only=True, map_location='cpu')
    if (
        counts.dtype not in (torch.int32, torch.int64) or counts.ndim != 1
        or counts.numel() != model.vocab_size or torch.any(counts < 0)
    ):
        raise ValueError('Invalid tokenizer byte counts')

    # Frozen hardware, identities and timer boundaries are checked again at execution.
    plan = dict(
        schema_version=2,
        request=request,
        model=model.to_dict(),
        training=asdict(training),
        runtime=asdict(runtime),
        distributed=asdict(config),
        caches=caches,
        byte_counts=dict(path=str(byte_path), sha256=byte_sha, tensor=tensor_identity(counts)),
        code=code_identity(repository),
        source_commit=SOURCE_COMMIT,
        source_sha256=SOURCE_SHA256,
        hardware=runtime_identity(runtime.device, world),
        nominal_updates=max(
            1, round(caches['train']['global_scored_positions'] * training.epochs / total)
        ),
        expected_updates=None if timed else max_steps if max_steps is not None else source_updates,
        tokenizer_provenance=request['tokenizer_provenance'],
        dataset_provenance=request['dataset_provenance'],
        decision_rule='Complete one or more updates within the separate training cap. Stop all ranks at an update boundary when any rank has insufficient declared reserve.'
        if timed else
        'Complete the frozen source schedule or explicit update limit with finite metrics, rank agreement and all hashes. Score only the declared split with fixed live weights.',
        timer='Per-rank entry through verification/group/setup/train/evaluation/checkpoints; parent launcher additionally records spawn/join wall. Checks at phase boundaries cannot preempt Torch. Final root serialization/hash separate; no prewarmed kernels; cold compile included in measured work.'
    )
    plan = json.loads(json.dumps(plan, allow_nan=False))
    write_json(directory / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    return plan


def diagnostic_request(directory, *, repository, calibration=False):
    start = perf_counter()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    datasets, counts = diagnostic_inputs()
    reference, *_ = diagnostic_protocol(repository)
    roles = ('train', 'calibration', 'report') if calibration else ('train', 'report')
    for name in roles:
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
                for name in roles},
        byte_counts=str((directory / 'byte_counts.pt').resolve()),
        tokenizer_provenance=dict(
            name='authored ASCII byte tokenizer', sha256=datasets['train'].tokenizer_sha256
        ),
        dataset_provenance={name: datasets[name].identity()
                            for name in roles}
    )
    return request, start


def freeze_diagnostic(directory, *, repository):
    directory = Path(directory)
    request, start = diagnostic_request(directory, repository=repository)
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
    if plan['schema_version'] not in (1, 2):
        raise ValueError('Unsupported distributed plan schema')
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
    if plan['schema_version'] == 2:
        if runtime_identity(plan['runtime']['device'],
                            plan['request']['world_size']) != plan['hardware']:
            raise ValueError('Frozen distributed runtime differs')
        _validate_inputs(plan['caches'], plan['request'])
    else:
        train, report = (plan['caches'][role] for role in ('train', 'report'))
        if train['tokens']['sha256'] == report['tokens']['sha256'] or train['sha256'] == report[
            'sha256']:
            raise ValueError('Train and report splits must not overlap')
    for entry in list(plan['caches'].values()) + [plan['byte_counts']]:
        if sha256_file(entry['path']) != entry['sha256']:
            raise ValueError('Frozen distributed input cache changed')
    return plan
