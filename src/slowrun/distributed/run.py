"""Recorded multi-rank source-runner execution; no process launch at import."""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import torch
import torch.distributed as dist

from slowrun import build_gpt, specs as S
from slowrun.data.io import sha256_file
from slowrun.experiment import RuntimeSpec
from slowrun.studies import code_identity, content_hash
from slowrun.studies.protocol import training_from_dict
from .collectives import all_equal, distributed_session, phase
from .config import DistributedConfig
from .data import SourcePackedStream
from .plan import load_plan, training_budget, write_json
from .trainer import DistributedTrainer


def verify_run_artifacts(directory, *, verify_payloads=True):
    """Verify the published inventory and, by default, each named artifact."""
    directory = Path(directory).resolve()
    manifest = directory / 'artifacts.json'
    if not manifest.is_file():
        raise ValueError('Run artifact manifest is missing')
    artifacts = json.loads(manifest.read_text(encoding='utf-8'))['sha256']
    records = {'result.json', 'checkpoint/manifest.json'}
    if not records <= artifacts.keys():
        raise ValueError('Run artifact manifest is incomplete')
    for name in artifacts if verify_payloads else sorted(records):
        path = (directory / name).resolve()
        if not path.is_relative_to(directory
                                   ) or not path.is_file() or sha256_file(path) != artifacts[name]:
            raise ValueError(f'Run artifact is missing or changed: {name}')
    return artifacts, sha256_file(manifest)


def run_plan(
    path,
    *,
    repository,
    rank=None,
    world_size=None,
    local_rank=None,
    init_method='env://',
    run_directory=None
):
    start = perf_counter()
    path = Path(path)
    plan = load_plan(path, repository=repository)
    directory = path.parent / 'run' if run_directory is None else Path(run_directory)
    request = plan['request']
    timed = training_budget(request)
    runtime = RuntimeSpec(**plan['runtime'])
    config = DistributedConfig(**plan['distributed'])
    world_size = int(os.environ.get('WORLD_SIZE', world_size or 0))
    rank = int(os.environ.get('RANK', rank if rank is not None else -1))
    local_rank = int(os.environ.get('LOCAL_RANK', local_rank if local_rank is not None else -1))
    if world_size != request['world_size']:
        raise ValueError('Launch world size differs from frozen plan')
    report = dict(
        schema_version=1,
        status='starting',
        rank=rank,
        world_size=world_size,
        plan_sha256=content_hash(plan),
        code=plan['code'],
        hardware=dict(
            torch=torch.__version__, platform=platform.platform(), threads=torch.get_num_threads()
        )
    )
    created = False
    trainer = None
    step_seconds = []
    training_start = None
    score_split = request.get('evaluation_split', 'report')
    report.update(
        evaluation_split=score_split,
        timings={},
        nominal_updates=plan['nominal_updates'],
        expected_updates=plan.get('expected_updates')
    )
    with distributed_session(
        device=runtime.device,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        init_method=init_method,
        timeout_seconds=config.timeout_seconds
    ) as device:

        def budget():
            if perf_counter() - start > request['max_wall_seconds']:
                raise TimeoutError('Frozen distributed wall budget exceeded')

        try:
            all_equal(content_hash(plan), 'frozen plan')
            phase(
                'output creation', lambda: directory.mkdir(parents=True, exist_ok=False)
                if rank == 0 else None
            )
            created = True
            spec = S.from_dict(plan['model'])
            training = training_from_dict(plan['training'])
            torch.manual_seed(config.seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed(config.seed)
                torch.cuda.reset_peak_memory_stats(device)
            model = phase(
                'model allocation', lambda: build_gpt(spec, backend=runtime.attention_backend)
            )
            trainer = DistributedTrainer(model, training, runtime, config=config)
            counts = torch.load(plan['byte_counts']['path'], weights_only=True, map_location='cpu')

            def loader(name, shuffle=False):
                return SourcePackedStream(
                    plan['caches'][name]['path'],
                    request['batch_size'],
                    spec.context_length,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    doc_shuffle=shuffle,
                    vocab_size=spec.vocab_size
                )

            def evaluation(name):
                tick = perf_counter()
                data = phase('evaluation cache', lambda: loader(name))
                metrics = trainer.evaluate((next(data)[:2] for _ in range(data.num_steps)), counts)
                return metrics, perf_counter() - tick

            phase('initial budget', budget)
            if request.get('score_training_cache', True):
                report['initial_train'], report['timings']['initial_train_seconds'] = evaluation(
                    'train'
                )
            data = phase('training cache', lambda: loader('train', request['document_shuffle']))
            ordinary_step = trainer.step

            def recorded_step(*args, **kwargs):
                phase('step budget', budget)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                tick = perf_counter()
                row = ordinary_step(*args, **kwargs)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                step_seconds.append(perf_counter() - tick)
                return row

            # Time synchronized updates separately from setup, evaluation and checkpoint work.
            trainer.step = recorded_step
            training_start = perf_counter()

            def budget_stop(steps):
                left = timed['seconds'] - (perf_counter() - training_start)
                return left < timed['step_reserve_seconds']

            result = trainer.fit(
                data,
                max_steps=request.get('max_steps'),
                stop_before_step=budget_stop if timed else None
            )
            report['training_seconds'] = perf_counter() - training_start
            report['training_stop_reason'] = result.stop_reason or (
                'update_limit' if request.get('max_steps') else 'schedule_complete'
            )
            if timed:
                report['training_budget'] = timed

                def check_training_budget():
                    if not result.steps:
                        raise TimeoutError('Training budget did not allow any update')
                    if report['training_seconds'] > timed['seconds']:
                        raise TimeoutError('Training exceeded the frozen training-only cap')

                phase('training budget result', check_training_budget)
            if report['expected_updates'] is not None and result.steps != report['expected_updates']:
                raise ValueError('Completed update count differs from the frozen plan')
            phase('post-training budget', budget)
            if 'initial_train' in report:
                report['final_train'], report['timings']['final_train_seconds'] = evaluation(
                    'train'
                )
                report['learned'] = report['final_train']['val_loss'] < report['initial_train'][
                    'val_loss']
            metrics, report['timings']['scoring_seconds'] = evaluation(score_split)
            report[f'{score_split}_metrics'] = metrics
            phase('pre-checkpoint budget', budget)
            report['optimizer_shards'] = {
                str(i): {
                    k: list(v.shape) if isinstance(v, torch.Tensor) else v
                    for k, v in state.items()
                }
                for i, state in trainer.optimizer.state_dict()['state'].items()
            }
            tick = perf_counter()
            trainer.save_checkpoint(
                directory / 'checkpoint',
                metadata=dict(
                    plan_sha256=content_hash(plan),
                    applied_updates=result.steps,
                    normalization=config.normalization,
                    numerics=config.numerics,
                    source_commit=plan['source_commit']
                )
            )
            report['timings']['checkpoint_seconds'] = perf_counter() - tick
            phase(
                'final identity', lambda: None if code_identity(repository) == plan['code'] else
                (_ for _ in ()).throw(ValueError('Code changed during run'))
            )
            phase('final budget', budget)
            if not all(
                math.isfinite(report[name]['val_loss'])
                for name in ('initial_train', 'final_train', f'{score_split}_metrics')
                if name in report
            ):
                raise ValueError('Nonfinite final metrics')
            report['status'] = 'complete'
        except BaseException as error:
            report.update(
                status='failed', failure=dict(type=type(error).__name__, message=str(error))
            )
            raise
        finally:
            report['wall_seconds'] = perf_counter() - start
            if training_start is not None:
                report.setdefault('training_seconds', perf_counter() - training_start)
            if trainer is not None:
                report['history'] = trainer.rows
                report['step_seconds'] = step_seconds
                report['applied_updates'] = len(trainer.rows)
                for field, key in (
                    ('valid_training_targets',
                     'tokens'), ('input_token_presentations', 'input_token_presentations'),
                    ('microbatches', 'microbatches'), ('objective_calls', 'objective_calls')
                ):
                    report[field] = sum(row[key] for row in trainer.rows)
                if trainer.failure is not None:
                    report['trainer_failure'] = trainer.failure
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(
                device
            ) if device.type == 'cuda' else None
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(
                device
            ) if device.type == 'cuda' else None
            report[
                'cold_compile_note'
            ] = 'No prewarming; any cold model/update compilation is included in the recorded training/step wall.'
            if created:
                write_json(directory / f'rank{rank}.json', report)
        # Final publication is a separately timed operation after every rank saved its record.
        phase('rank record saved', lambda: None)

        def publish():
            if rank:
                return
            tick = perf_counter()
            ranks = [
                json.loads((directory / f'rank{i}.json').read_text()) for i in range(world_size)
            ]
            if any(r['status'] != 'complete' for r in ranks):
                raise ValueError('Incomplete rank records')
            if any(
                r[f'{score_split}_metrics'] != ranks[0][f'{score_split}_metrics'] for r in ranks
            ):
                raise ValueError('Rank evaluation metrics differ')
            summary = dict(
                schema_version=1,
                status='complete',
                plan_sha256=content_hash(plan),
                ranks=ranks,
                rank_wall_max_seconds=max(r['wall_seconds'] for r in ranks),
                training_seconds_max=max(r['training_seconds'] for r in ranks),
                evaluation_split=score_split,
                note='Authored-text CPU/Gloo runs provide offline diagnostic evidence.'
                if device.type == 'cpu' else 'Use the frozen plan to interpret this CUDA run.'
            )
            write_json(directory / 'result.json', summary)
            files = sorted(p for p in directory.rglob('*') if p.is_file())
            write_json(
                directory / 'artifacts.json',
                dict(
                    sha256={p.relative_to(directory).as_posix(): sha256_file(p)
                            for p in files},
                    final_publication_seconds=perf_counter() - tick
                )
            )

        phase('final publication', publish)
    return report
