"""Rehearse frozen calibration, paired reporting and retries on two CPU ranks."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
from time import perf_counter
import traceback

import torch

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.studies import content_hash
from .plan import diagnostic_request, freeze_plan, load_plan, write_json
from .run import run_plan


def _verify_run_artifacts(directory):
    manifest = directory / 'artifacts.json'
    if not manifest.is_file():
        raise ValueError('Rehearsal artifact manifest is missing')
    for name, digest in _read_record(manifest)['sha256'].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f'Rehearsal artifact is missing or changed: {name}')
    return sha256_file(manifest)


def _worker(rank, plan_path, repository, attempt, hook):
    with (attempt / f'rank{rank}.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                torch.set_num_threads(1)
                if hook is not None:
                    hook(rank)
                run_plan(
                    plan_path,
                    repository=repository,
                    rank=rank,
                    world_size=2,
                    local_rank=rank,
                    init_method=(attempt / 'rendezvous').as_uri(),
                    run_directory=attempt / 'run'
                )
            except BaseException:
                traceback.print_exc()
                raise


def launch_cpu_plan(plan_path, attempt, *, repository, timeout_seconds, worker_hook=None):
    """Use an exclusive attempt directory and keep logs even when a process dies."""
    plan_path, attempt, repository = map(
        lambda path: Path(path).resolve(), (plan_path, attempt, repository)
    )
    plan = load_plan(plan_path, repository=repository)
    if plan['runtime']['device'] != 'cpu' or plan['request']['world_size'] != 2:
        raise ValueError('The rehearsal launcher requires a two-rank CPU plan')
    if not 0 < timeout_seconds <= plan['request']['max_wall_seconds']:
        raise ValueError('Launcher deadline must lie inside the frozen wall ceiling')
    attempt.mkdir(parents=True, exist_ok=False)
    context = mp.get_context('spawn')
    children = [
        context.Process(target=_worker, args=(rank, plan_path, repository, attempt, worker_hook))
        for rank in range(2)
    ]
    start = perf_counter()
    status = 'failed'
    error = None
    manifest_sha = None
    result_path = attempt / 'run' / 'result.json'
    try:
        for rank, child in enumerate(children):
            (attempt / f'rank{rank}.log').touch(exist_ok=False)
            child.start()
        pending = {child.sentinel: child for child in children}
        while pending:
            ready = wait(pending, timeout=max(0, timeout_seconds - (perf_counter() - start)))
            if not ready:
                raise TimeoutError('CPU launcher deadline exceeded')
            for sentinel in ready:
                child = pending.pop(sentinel)
                child.join()
                if child.exitcode != 0:
                    raise RuntimeError(
                        f'CPU worker {children.index(child)} exited with {child.exitcode}'
                    )
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['status'] != 'complete' or result['plan_sha256'] != content_hash(plan):
            raise ValueError('Workers did not publish a matching complete result')
        manifest_sha = _verify_run_artifacts(result_path.parent)
        if perf_counter() - start > timeout_seconds:
            raise TimeoutError('CPU launcher deadline exceeded')
        status = 'complete'
    except BaseException as exc:
        status = 'timed_out' if isinstance(exc, TimeoutError) else 'failed'
        error = dict(type=type(exc).__name__, message=str(exc))
        if not isinstance(exc, Exception):
            raise
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            if child.pid is not None:
                child.join(2)
                if child.is_alive():
                    child.kill()
                    child.join(2)
        ledger = dict(
            status=status,
            failure=error,
            plan_sha256=content_hash(plan),
            exit_codes=[child.exitcode for child in children],
            wall_seconds=perf_counter() - start,
            deadline_seconds=timeout_seconds,
            artifact_manifest_sha256=manifest_sha if status == 'complete' else None,
            result_sha256=sha256_file(result_path) if status == 'complete' else None
        )
        write_json(attempt / 'launcher.json', ledger)
    return ledger


def prepare_rehearsal(output, *, repository):
    """Freeze every possible screen and report cell before any worker launches."""
    output = Path(output)
    request, _ = diagnostic_request(output, repository=repository, calibration=True)
    model = S.from_dict(request['model'])
    models = {
        'baseline':
        model,
        'iha':
        replace(
            model,
            block=replace(
                model.block, attention=replace(model.block.attention, head_mixing=S.HeadMixing())
            )
        ),
        'stochastic_depth':
        replace(
            model, block=replace(model.block, stochastic_depth=S.StochasticDepth(max_rate=0.05))
        )
    }
    jobs = {}
    for split, seed in (('calibration', 42), ('report', 43)):
        jobs[split] = {}
        for name, model in models.items():
            cell = deepcopy(request)
            cell.update(
                model=model.to_dict(),
                max_steps=4,
                evaluation_split=split,
                score_training_cache=False
            )
            cell['distributed']['seed'] = seed
            relative = Path('plans') / split / name
            plan = freeze_plan(output / relative, cell, repository=repository)
            jobs[split][name] = dict(
                path=(relative / 'plan.json').as_posix(), sha256=content_hash(plan)
            )
    protocol = dict(
        schema_version=1,
        purpose='Authored-text CPU process and evidence rehearsal',
        jobs=jobs,
        deadline_seconds=request['max_wall_seconds'],
        selection='Minimum mean calibration next-token CE among the two candidates, with name as a tie-break',
        confirmation='Compare the selected candidate against the baseline at the same report seed and update count'
    )
    write_json(output / 'rehearsal.json', dict(protocol=protocol, sha256=content_hash(protocol)))


def _read_record(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _run_cell(output, job, repository, deadline):
    plan_path = output / job['path']
    plan = load_plan(plan_path, repository=repository)
    if content_hash(plan) != job['sha256']:
        raise ValueError('Rehearsal cell differs from the frozen protocol')
    attempts = plan_path.parent / 'attempts'
    existing = sorted(attempts.glob('*'))
    for attempt in existing:
        ledger_path = attempt / 'launcher.json'
        if not ledger_path.is_file():
            continue
        ledger = _read_record(ledger_path)
        if ledger['status'] == 'complete':
            break
    else:
        attempt = attempts / f'{len(existing) + 1:04d}'
        ledger = launch_cpu_plan(
            plan_path, attempt, repository=repository, timeout_seconds=deadline
        )
        if ledger['status'] != 'complete':
            raise RuntimeError(
                f"Rehearsal cell {job['path']} {ledger['status']}: {ledger['failure']}"
            )
    result_path = attempt / 'run' / 'result.json'
    if ledger['plan_sha256'] != job['sha256'] or sha256_file(result_path
                                                             ) != ledger['result_sha256']:
        raise ValueError('Completed rehearsal attempt identity differs')
    if _verify_run_artifacts(result_path.parent) != ledger['artifact_manifest_sha256']:
        raise ValueError('Completed rehearsal artifact manifest differs')
    result = _read_record(result_path)
    split = plan['request']['evaluation_split']
    rank = result['ranks'][0]
    return dict(
        metrics=rank[f'{split}_metrics'],
        updates=rank['applied_updates'],
        seed=plan['distributed']['seed'],
        attempt=attempt.relative_to(output).as_posix()
    )


def _record_or_verify(path, value):
    if path.exists():
        if _read_record(path) != value:
            raise ValueError(f'Previously recorded rehearsal file differs: {path.name}')
    else:
        write_json(path, value)


def run_rehearsal(output, *, repository):
    """Retry failed cells in fresh directories, retaining previously completed work."""
    output = Path(output).resolve()
    envelope = _read_record(output / 'rehearsal.json')
    protocol = envelope['protocol']
    if content_hash(protocol) != envelope['sha256'] or protocol['schema_version'] != 1:
        raise ValueError('Frozen CPU rehearsal protocol changed')
    deadline = protocol['deadline_seconds']
    screening = {
        name: _run_cell(output, job, repository, deadline)
        for name, job in protocol['jobs']['calibration'].items()
    }
    chosen = min(
        (name for name in screening if name != 'baseline'),
        key=lambda name: (screening[name]['metrics']['val_loss'], name)
    )
    selection = dict(protocol_sha256=envelope['sha256'], selected=chosen, calibration=screening)
    _record_or_verify(output / 'selection.json', selection)
    report = {
        name: _run_cell(output, protocol['jobs']['report'][name], repository, deadline)
        for name in ('baseline', chosen)
    }
    baseline, candidate = report['baseline'], report[chosen]
    if (baseline['seed'], baseline['updates']) != (candidate['seed'], candidate['updates']):
        raise ValueError('Report baseline and candidate do not form a matched pair')
    result = dict(
        status='complete',
        protocol_sha256=envelope['sha256'],
        selection=selection,
        report=report,
        paired_ce_delta_nats_per_token=(
            candidate['metrics']['val_loss'] - baseline['metrics']['val_loss']
        )
    )
    _record_or_verify(output / 'result.json', result)
    return result
