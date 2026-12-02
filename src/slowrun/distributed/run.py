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
from .plan import load_plan, write_json
from .trainer import DistributedTrainer


def run_plan(
    path, *, repository, rank=None, world_size=None, local_rank=None, init_method='env://'
):
    start = perf_counter()
    path = Path(path)
    plan = load_plan(path, repository=repository)
    directory = path.parent / 'run'
    request = plan['request']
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
                data = phase('evaluation cache', lambda: loader(name))
                return trainer.evaluate((next(data)[:2] for _ in range(data.num_steps)), counts)

            phase('initial budget', budget)
            report['initial_train'] = evaluation('train')
            data = phase('training cache', lambda: loader('train', request['document_shuffle']))
            ordinary_step = trainer.step
            step_seconds = []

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
            result = trainer.fit(data)
            report['training_seconds'] = perf_counter() - training_start
            report['final_train'] = evaluation('train')
            report['report_metrics'] = evaluation('report')
            report['learned'] = report['final_train']['val_loss'] < report['initial_train'][
                'val_loss']
            report['history'] = result.history
            report['step_seconds'] = step_seconds
            report['applied_updates'] = result.steps
            report['nominal_updates'] = plan['nominal_updates']
            report['valid_training_targets'] = sum(row['tokens'] for row in result.history)
            report['input_token_presentations'] = sum(
                row['input_token_presentations'] for row in result.history
            )
            report['microbatches'] = sum(row['microbatches'] for row in result.history)
            report['objective_calls'] = sum(row['objective_calls'] for row in result.history)
            report['optimizer_shards'] = {
                str(i): {
                    k: list(v.shape) if isinstance(v, torch.Tensor) else v
                    for k, v in state.items()
                }
                for i, state in trainer.optimizer.state_dict()['state'].items()
            }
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
            phase(
                'final identity', lambda: None if code_identity(repository) == plan['code'] else
                (_ for _ in ()).throw(ValueError('Code changed during run'))
            )
            phase('final budget', budget)
            if not all(
                math.isfinite(report[name]['val_loss'])
                for name in ('initial_train', 'final_train', 'report_metrics')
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
            if any(r['report_metrics'] != ranks[0]['report_metrics'] for r in ranks):
                raise ValueError('Rank report metrics differ')
            summary = dict(
                schema_version=1,
                status='complete',
                plan_sha256=content_hash(plan),
                ranks=ranks,
                rank_wall_max_seconds=max(r['wall_seconds'] for r in ranks),
                training_seconds_max=max(r['training_seconds'] for r in ranks),
                note='CPU/Gloo establishes its tested subset only; NCCL/H100/FA3/FP8/compile performance not validated by this artifact.'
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
