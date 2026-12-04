"""Freeze a same-corpus scorer and four dropout controls; --run opts into CPU training."""

import argparse
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.experiment import DataSpec
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.runner import WallBudget
from slowrun.training import EntropyDropoutSpec, TeacherArtifact, build_entropy_cache

CELLS = ('clean', 'zero', 'targeted', 'random')


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def freeze_workflow(output, repository):
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reference, datasets, counts = diagnostic_protocol(repository)
    student = reference.to_dict()
    student['candidates'] = ['live']
    student['selection'] = dict(kind='fixed', fixed_candidate='live')
    student['validation'][
        'decision_rule'
    ] = '36 complete finite updates; final clean training CE below initial; clean/zero exact parity; targeted/random realized mask counts match; publish all fixed reports without gain requirement.'
    scorer = copy.deepcopy(student)
    scorer['model'] = replace(S.from_dict(student['model']), width=48, depth=3).to_dict()
    scorer['seed'] = 43
    scorer['validation'][
        'decision_rule'
    ] = 'Complete same-corpus clean scorer; only bind actual fixed-live artifact/cache after completion.'
    scorer = StudyProtocol.from_dict(scorer)
    scorer.freeze(output / 'scorer/protocol.json')
    templates = {}
    for name in CELLS:
        raw = copy.deepcopy(student)
        if name != 'clean':
            raw['training']['entropy_dropout'] = asdict(
                EntropyDropoutSpec(
                    mode='random' if name == 'random' else 'targeted',
                    max_rate=0 if name == 'zero' else 0.5
                )
            )
            raw[
                'rng_policy'
            ] += '; entropy dropout v1 isolated CPU SHA256(seed,rank,step,microbatch,substream); zero bypass; random placement exactly matches targeted per-row counts'
        templates[name] = raw

    plan = dict(
        schema_version=1,
        code=code_identity(repository),
        scorer_protocol=scorer.to_dict(),
        scorer_protocol_sha256=scorer.sha256,
        templates=templates,
        order=list(CELLS),
        total_workflow_seconds=360,
        max_run_seconds=60,
        training_launched=False,
        binding='Only actual completed scorer and entropy-cache descriptor fields; all four protocols frozen before any student.',
        source='https://aclanthology.org/2026.emnlp-main.902.pdf',
        costs='Joint scorer/cache charged once; each standalone positive method charges both outside student wall. Preparation/final serialization separately timed.'
    )

    plan = json.loads(json.dumps(plan, allow_nan=False))
    write(output / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    write(
        output / 'preparation.json',
        dict(
            initial_plan_preparation_seconds=perf_counter() - start,
            plan_sha256=content_hash(plan),
            timer='Before directory/data/protocol preparation through completed plan serialization; preparation record itself excluded.'
        )
    )
    return plan, scorer, datasets, counts


def verify_saved_controls(output, results):
    output = Path(output)
    histories = {}
    for name, result in results.items():
        if (
            result['status'] != 'complete' or result['applied_updates'] != 36
            or result['attempted_updates'] != 36 or
            not result['final_training_ce']['val_loss'] < result['initial_training_ce']['val_loss']
        ):
            raise ValueError('A cell did not complete its frozen finite learning diagnostic')
        if name == 'scorer':
            continue
        if any(
            result[key] != results['clean'][key] for key in (
                'input_token_presentations', 'valid_training_targets', 'objective_calls',
                'microbatches'
            )
        ):
            raise ValueError('Student work counts differ')
        histories[name] = json.loads((output / name / 'run/history.json').read_text())
    if (
        results['clean']['report_metrics'] != results['zero']['report_metrics']
        or [r['loss'] for r in histories['clean']] != [r['loss'] for r in histories['zero']]
    ):
        raise ValueError('Clean/zero report or loss histories differ')
    weights = [
        torch.load(output / name / 'run/live.pt', weights_only=True)['state_dict']
        for name in ('clean', 'zero')
    ]
    if any(not torch.equal(value, weights[1][key]) for key, value in weights[0].items()):
        raise ValueError('Clean/zero weights differ')
    for a, b in zip(histories['targeted'], histories['random']):
        for x, y in zip(a['entropy_dropout']['calls'], b['entropy_dropout']['calls']):
            if any(
                x[key] != y[key] for key in (
                    'per_row_counts', 'upper', 'rate', 'gate_sha256', 'source_indices_sha256',
                    'original_labels_sha256', 'original_inputs_sha256'
                )
            ):
                raise ValueError('Targeted/random schedule, source or realized mask counts differ')
    if results['targeted']['entropy_dropout']['selected_positions'] < 1:
        raise ValueError('Positive diagnostic never masked an input')
    return dict(
        all_learning=True,
        matched_counts=True,
        clean_zero_loss_weights_reports_exact=True,
        paired_realized_masks=True
    )


def execute(output, repository, plan, scorer, datasets, counts):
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
            raise ValueError('Frozen entropy plan or source changed')
        if StudyProtocol.load(output / 'scorer/protocol.json'
                              ).sha256 != plan['scorer_protocol_sha256']:
            raise ValueError('Frozen scorer protocol differs from plan')
        budget.check()
        results['scorer'] = run_study(
            output / 'scorer/protocol.json',
            datasets,
            counts,
            output / 'scorer/run',
            repository=repository,
            shared_budget=budget
        )
        if results['scorer']['status'] != 'complete':
            raise ValueError('Incomplete scorer')
        artifact = TeacherArtifact.from_study(
            output / 'scorer/protocol.json', output / 'scorer/run'
        )
        cache = build_entropy_cache(
            artifact,
            datasets['train'],
            DataSpec(**plan['scorer_protocol']['data']),
            counts,
            output / 'cache',
            budget=budget
        )
        cache.verify()
        protocols = {}
        for name in plan['order']:
            raw = copy.deepcopy(plan['templates'][name])
            if name in ('targeted', 'random'):
                raw['training']['entropy_dropout']['cache'] = asdict(cache)
            protocols[name] = StudyProtocol.from_dict(raw)
            protocols[name].freeze(output / name / 'protocol.json')
        matrix = dict(
            plan_sha256=content_hash(plan),
            scorer=asdict(artifact),
            cache=asdict(cache),
            protocols={
                name: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
                for name, p in protocols.items()
            }
        )
        write(output / 'bound_matrix.json', dict(matrix=matrix, matrix_sha256=content_hash(matrix)))
        for name in plan['order']:
            budget.check()
            if (
                json.loads((output / 'bound_matrix.json').read_text()
                           ) != dict(matrix=matrix, matrix_sha256=content_hash(matrix))
                or code_identity(repository) != plan['code']
            ):
                raise ValueError('Bound entropy matrix/source changed')
            for cell, protocol in protocols.items():
                if StudyProtocol.load(output / cell / 'protocol.json').sha256 != protocol.sha256:
                    raise ValueError('A frozen student protocol changed')
            results[name] = run_study(
                output / name / 'protocol.json',
                datasets,
                counts,
                output / name / 'run',
                repository=repository,
                shared_budget=budget
            )
            if results[name]['status'] != 'complete':
                raise ValueError('Incomplete student')
            artifact.verify()
            cache.verify()
            budget.check()
        verification = verify_saved_controls(output, results)
        budget.check()
        summary.update(
            status='complete',
            results=results,
            scorer=asdict(artifact),
            cache=asdict(cache),
            verification=verification,
            matrix_sha256=content_hash(matrix),
            workflow_seconds=budget.elapsed,
            initial_plan_preparation=json.loads((output / 'preparation.json').read_text()),
            note='Scorer/cache charged once jointly; positive methods charge original scorer/cache in addition to their child wall. Same update horizon/time ceiling, not iso-wall production comparison.'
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
    plan, scorer, data, counts = freeze_workflow(args.output, Path.cwd())
    print(
        json.dumps(dict(training_launched=False, plan=str(args.output / 'plan.json'))), flush=True
    )
    if args.run:
        result = execute(args.output, Path.cwd(), plan, scorer, data, counts)
        print(
            json.dumps(
                dict(
                    status=result['status'],
                    reports={
                        name: r['report_metrics']
                        for name, r in result['results'].items()
                    },
                    workflow_seconds=result['workflow_seconds']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
