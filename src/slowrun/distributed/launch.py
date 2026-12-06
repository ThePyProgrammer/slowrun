"""Supervise one frozen single-node attempt and retain its launch evidence."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import current_thread, main_thread
from time import perf_counter, sleep

from slowrun.data.io import sha256_file
from slowrun.studies import content_hash
from .plan import load_plan, require_h100, write_json
from .preflight import load_preflight
from .run import verify_run_artifacts


def _command(plan_path, attempt, operation):
    return [
        sys.executable, '-m', 'slowrun.distributed', operation, '--plan',
        str(plan_path), '--run-directory',
        str(attempt / 'run'), '--rendezvous-file',
        str(attempt / 'rendezvous')
    ]


def _signal_process_tree(process):
    if os.name == 'nt':
        if process.poll() is None:
            subprocess.run(
                ['taskkill.exe', '/PID', str(process.pid), '/T', '/F'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=True
            )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@contextmanager
def _watch_termination():
    requested = False

    def remember(_signum, _frame):
        nonlocal requested
        requested = True

    def check():
        if requested:
            raise InterruptedError('Launcher received SIGTERM')

    # Record the signal first so a worker spawned during Popen is still tracked for cleanup.
    watch = os.name != 'nt' and current_thread() is main_thread()
    previous = signal.signal(signal.SIGTERM, remember) if watch else None
    try:
        yield check
    finally:
        if watch:
            signal.signal(signal.SIGTERM, previous)


def _wait_for_workers(processes, deadline, check_termination):
    while True:
        check_termination()
        exit_codes = [process.poll() for process in processes]
        for rank, code in enumerate(exit_codes):
            if code not in (None, 0):
                raise RuntimeError(f'Worker rank {rank} exited with status {code}')
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError('Launcher deadline exceeded')
        if None not in exit_codes:
            return
        sleep(min(.05, remaining))


def _verify_result(run, world, digest, preflight):
    if preflight:
        artifacts = {}
        for rank in range(world):
            path = run / f'rank{rank}.json'
            record = json.loads(path.read_text(encoding='utf-8'))
            if (record['status'], record['rank'],
                record['protocol_sha256']) != ('complete', rank, digest):
                raise ValueError('Preflight did not publish matching complete rank records')
            artifacts[path.name] = sha256_file(path)
        return artifacts
    result_path = run / 'result.json'
    record = json.loads(result_path.read_text(encoding='utf-8'))
    if (record['status'], record['plan_sha256'], len(record['ranks']
                                                     )) != ('complete', digest, world):
        raise ValueError('Worker did not publish a matching complete result')
    artifacts, manifest_sha256 = verify_run_artifacts(run)
    return {'result.json': artifacts['result.json'], 'artifacts.json': manifest_sha256}


def launch_attempt(
    plan_path, attempt, *, repository, preflight=False, start=False, campaign_budget=None
):
    """Verify a plan and print its command by default, or run it once with a deadline."""
    plan_path, attempt, repository = (
        Path(path).resolve() for path in (plan_path, attempt, repository)
    )
    load = load_preflight if preflight else load_plan
    plan = load(plan_path, repository=repository)
    request = plan['request']
    if request['runtime']['device'] == 'cuda':
        require_h100(plan['hardware'])
        if start and not sys.platform.startswith('linux'):
            raise ValueError('Supervised H100 launches require Linux')
    world = request['world_size']
    command = _command(plan_path, attempt, 'run-preflight' if preflight else 'run')
    if attempt.exists():
        raise FileExistsError(f'Attempt directory already exists: {attempt}')
    launch = dict(
        workers=[
            dict(
                command=command,
                env=dict(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
            ) for rank in range(world)
        ],
        plan_sha256=content_hash(plan),
        deadline_seconds=request['max_wall_seconds'],
        attempt=str(attempt),
        repository=str(repository)
    )
    if campaign_budget is not None:
        launch['campaign_budget'] = campaign_budget
    if not start:
        return dict(launch, status='dry_run', workers_launched=False)

    with _watch_termination() as check_termination:
        return _execute_attempt(launch, attempt, repository, world, preflight, check_termination)


def _execute_attempt(launch, attempt, repository, world, preflight, check_termination):
    attempt.mkdir(parents=True, exist_ok=False)
    ledger = dict(launch, status='failed', workers_launched=False, failure=None)
    tick = perf_counter()
    deadline = tick + launch['deadline_seconds']
    processes = []
    try:
        for rank, worker in enumerate(launch['workers']):
            check_termination()
            if perf_counter() >= deadline:
                raise TimeoutError('Launcher deadline exceeded during worker startup')
            with (attempt / f'worker{rank}.log').open('xb') as log:
                processes.append(
                    subprocess.Popen(
                        worker['command'],
                        cwd=repository,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=os.name != 'nt',
                        env=dict(os.environ, PYTHONUNBUFFERED='1', **worker['env'])
                    )
                )
                ledger['workers_launched'] = True
        _wait_for_workers(processes, deadline, check_termination)
        ledger['process_wall_seconds'] = perf_counter() - tick
        ledger['artifact_sha256'] = _verify_result(
            attempt / 'run', world, launch['plan_sha256'], preflight
        )
        check_termination()
        ledger['status'] = 'complete'
    except BaseException as exc:
        if isinstance(exc, TimeoutError):
            ledger['status'] = 'timed_out'
        elif isinstance(exc, (InterruptedError, KeyboardInterrupt)):
            ledger['status'] = 'interrupted'
        ledger['failure'] = dict(type=type(exc).__name__, message=str(exc))
        cleanup_failures = []
        if 'process_wall_seconds' not in ledger:
            for process in processes:
                if process.returncode != 0:
                    try:
                        _signal_process_tree(process)
                    except (OSError, subprocess.SubprocessError) as cleanup:
                        cleanup_failures.append(str(cleanup))
            cleanup_deadline = perf_counter() + 5
            for process in processes:
                try:
                    process.wait(timeout=max(0, cleanup_deadline - perf_counter()))
                except subprocess.TimeoutExpired as cleanup:
                    cleanup_failures.append(str(cleanup))
            ledger['process_wall_seconds'] = perf_counter() - tick
        if cleanup_failures:
            ledger['cleanup_failures'] = cleanup_failures
        if not isinstance(exc, Exception):
            raise
    finally:
        ledger['exit_codes'] = [process.poll() for process in processes]
        ledger['wall_seconds'] = perf_counter() - tick
        # A scheduler kill during serialization leaves no published receipt to mistake for success.
        pending = attempt / '.launcher.json.tmp'
        write_json(pending, ledger)
        pending.replace(attempt / 'launcher.json')
    return ledger
