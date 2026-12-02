"""Prepare the two-rank CPU diagnostic; --run explicitly starts local Gloo workers."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import torch

from slowrun.distributed.plan import freeze_diagnostic, write_json
from slowrun.distributed.run import run_plan


def worker(rank, output, repository):
    torch.set_num_threads(1)
    run_plan(
        Path(output) / 'plan.json',
        repository=repository,
        rank=rank,
        world_size=2,
        local_rank=rank,
        init_method=(Path(output).resolve() / 'rendezvous').as_uri()
    )


def execute(output, repository):
    output = Path(output)
    context = mp.get_context('spawn')
    start = perf_counter()
    children = [
        context.Process(
            target=worker, args=(rank, str(output.resolve()), str(Path(repository).resolve()))
        ) for rank in (0, 1)
    ]

    try:
        for child in children:
            child.start()
        for child in children:
            child.join(max(0, 180 - (perf_counter() - start)))
        if any(child.is_alive() for child in children):
            raise TimeoutError('Frozen180-second CPU workflow deadline exceeded')
        if any(child.exitcode != 0 for child in children):
            raise RuntimeError(f'Distributed worker exits {[c.exitcode for c in children]}')
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            if child.pid is not None:
                child.join(5)
        write_json(
            output / 'launcher.json',
            dict(
                wall_seconds=perf_counter() - start,
                exit_codes=[c.exitcode for c in children],
                timer='Parent process spawn through join/cleanup; child phase/setup/train/eval/checkpoint work included, final launcher JSON write excluded.'
            )
        )
    return json.loads((output / 'run/result.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    freeze_diagnostic(args.output, repository=Path.cwd())
    print(
        json.dumps(dict(training_launched=False, plan=str(args.output / 'plan.json'))), flush=True
    )
    if args.run:
        result = execute(args.output, Path.cwd())
        print(
            json.dumps(dict(status=result['status'], report=result['ranks'][0]['report_metrics'])),
            flush=True
        )


if __name__ == '__main__':
    main()
