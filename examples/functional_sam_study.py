"""Freeze five sharpness controls before training; --run opts into a bounded CPU diagnostic."""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun.data.io import sha256_file
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.runner import WallBudget
from slowrun.training import SharpnessSpec

CELLS = ('baseline', 'zero', 'functional', 'sam', 'baseline_workmatched')


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def freeze_workflow(output, repository):
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reference, datasets, counts = diagnostic_protocol(repository)
    raw = reference.to_dict()
    raw['candidates'] = ['live']
    raw['selection'] = dict(kind='fixed', fixed_candidate='live')
    raw['validation'][
        'decision_rule'
    ] = 'Complete finite horizon and decrease clean training CE; exact baseline/zero parity; unchanged strategy tensors before outer step; verify counted 144-forward/reverse work proxy; publish all fixed reports without gain selection.'

    protocols = {}
    for name in CELLS:
        cell = copy.deepcopy(raw)
        if name in ('zero', 'functional', 'sam'):
            cell['training']['step_strategy'] = asdict(
                SharpnessSpec(
                    kind='sam' if name == 'sam' else 'functional_sam',
                    rho=0 if name == 'zero' else 0.05
                )
            )
            cell[
                'rng_policy'
            ] += '; sharpness v1 probe replays each clean CPU microbatch state; success advances one clean sweep; failure restores entry RNG; rho0 ordinary path'
        if name == 'baseline_workmatched':
            cell['training']['epochs'] = 12
        protocols[name] = StudyProtocol.from_dict(cell)
        protocols[name].freeze(output / name / 'protocol.json')

    plan = dict(
        schema_version=1,
        code=code_identity(repository),
        protocols={
            name: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
            for name, p in protocols.items()
        },
        order=list(CELLS),
        total_workflow_seconds=360,
        max_run_seconds=60,
        training_launched=False,
        source='https://arxiv.org/html/2502.02407v1',
        comparison='baseline/zero/functional/sam:36 updates; work-matched baseline:72. Functional/sam/work-matched baseline have 144 model forward/reverse microbatch calls, not certified FLOPs or equal actual wall.',
        costs='Initial preparation and final workflow serialization separately timed; child wall includes snapshots, clean/probe, replay, update and evaluation; repeated probe work creates no new source tokens.'
    )
    write(output / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    write(
        output / 'preparation.json',
        dict(
            initial_plan_preparation_seconds=perf_counter() - start,
            plan_sha256=content_hash(plan),
            timer='Before directory/data/protocol construction through plan serialization; this preparation record excluded.'
        )
    )
    return plan, protocols, datasets, counts


def verify_saved_controls(output, results):
    output = Path(output)
    histories = {}
    for name, r in results.items():
        expected = 72 if name == 'baseline_workmatched' else 36
        if (
            r['status'] != 'complete' or r['applied_updates'] != expected
            or r['attempted_updates'] != expected
            or not r['final_training_ce']['val_loss'] < r['initial_training_ce']['val_loss']
        ):
            raise ValueError('A cell did not complete its frozen finite learning diagnostic')
        histories[name] = json.loads((output / name / 'run/history.json').read_text())
        calls = 144 if name in ('functional', 'sam', 'baseline_workmatched') else 72
        if r['objective_calls'] != calls:
            raise ValueError('Counted model-pass work proxy differs')
        if name != 'baseline_workmatched':
            if any(
                r[key] != results['baseline'][key]
                for key in ('input_token_presentations', 'valid_training_targets', 'microbatches')
            ):
                raise ValueError('Original equal-update work counts differ')
        if name in ('functional', 'sam'):
            strategy = r['step_strategy']
            if any(
                strategy[key] != 72 for key in (
                    'clean_forward_calls', 'probe_forward_calls', 'clean_reverse_calls',
                    'probe_reverse_calls'
                )
            ):
                raise ValueError('Missing clean/probe work')
            if any(
                not row['step_strategy']['original_tensors_unchanged'] or row['step_strategy']
                ['original_fingerprint'] != row['step_strategy']['final_fingerprint']
                for row in histories[name]
            ):
                raise ValueError('Strategy changed original tensors before outer update')
    if (
        results['baseline']['report_metrics'] != results['zero']['report_metrics']
        or [r['loss'] for r in histories['baseline']] != [r['loss'] for r in histories['zero']]
    ):
        raise ValueError('Zero-radius report or loss histories differ')
    weights = [
        torch.load(output / name / 'run/live.pt', weights_only=True)['state_dict']
        for name in ('baseline', 'zero')
    ]
    if any(not torch.equal(v, weights[1][k]) for k, v in weights[0].items()):
        raise ValueError('Zero-radius weights differ')
    return dict(
        all_learning=True,
        zero_loss_weights_reports_exact=True,
        matched_original_counts=True,
        matched_144_forward_reverse_proxy=True,
        original_strategy_tensors_unchanged=True
    )


def execute(output, repository, plan, protocols, datasets, counts):
    output = Path(output)
    budget = WallBudget(plan['total_workflow_seconds'])
    results = {}

    summary = dict(
        schema_version=1,
        status='running',
        validated_revision=plan['code']['commit'],
        plan_sha256=content_hash(plan)
    )

    try:
        if (
            json.loads((output / 'plan.json').read_text()
                       ) != dict(plan=plan, plan_sha256=content_hash(plan))
            or code_identity(repository) != plan['code']
        ):
            raise ValueError('Frozen sharpness plan or source changed')
        for name in plan['order']:
            budget.check()
            for cell, entry in plan['protocols'].items():
                if StudyProtocol.load(output / cell / 'protocol.json'
                                      ).sha256 != entry['protocol_sha256']:
                    raise ValueError('Frozen sharpness protocol changed')
            results[name] = run_study(
                output / name / 'protocol.json',
                datasets,
                counts,
                output / name / 'run',
                repository=repository,
                shared_budget=budget
            )
            if results[name]['status'] != 'complete':
                raise ValueError('Incomplete sharpness comparison cell')
        verification = verify_saved_controls(output, results)
        budget.check()
        summary.update(
            status='complete',
            results=results,
            verification=verification,
            workflow_seconds=budget.elapsed,
            initial_plan_preparation=json.loads((output / 'preparation.json').read_text()),
            note=plan['comparison']
        )
    except BaseException as error:
        summary.update(
            status='failed',
            failure=dict(type=type(error).__name__, message=str(error)),
            results=results,
            workflow_seconds=budget.elapsed
        )
        raise
    finally:
        start = perf_counter()
        write(output / 'result.json', summary)
        files = sorted(p for p in output.rglob('*') if p.is_file())
        write(
            output / 'artifacts.json',
            dict(
                sha256={p.relative_to(output).as_posix(): sha256_file(p)
                        for p in files},
                final_serialization_and_hashing_seconds=perf_counter() - start
            )
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan, protocols, data, counts = freeze_workflow(args.output, Path.cwd())
    print(
        json.dumps(dict(training_launched=False, plan=str(args.output / 'plan.json'))), flush=True
    )
    if args.run:
        r = execute(args.output, Path.cwd(), plan, protocols, data, counts)
        print(
            json.dumps(
                dict(
                    status=r['status'],
                    reports={
                        name: c['report_metrics']
                        for name, c in r['results'].items()
                    },
                    workflow_seconds=r['workflow_seconds']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
