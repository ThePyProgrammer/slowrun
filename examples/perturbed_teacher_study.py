"""Freeze five paired distillation controls; --run opts into a bounded CPU diagnostic."""

import argparse
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.runner import WallBudget
from slowrun.training import DistillationSpec, ObjectiveSpec, TeacherArtifact, TokenNoiseSpec

CELLS = ('clean', 'zero_sigma', 'teacher_only', 'student_only', 'both')


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def verify_saved_controls(output, results):
    """Frozen acceptance checks on saved artifacts, without additional training."""
    output = Path(output)
    histories = {}
    count_keys = (
        'input_token_presentations', 'valid_training_targets', 'applied_updates', 'objective_calls'
    )
    for name, result in results.items():
        if (
            result['status'] != 'complete' or result['applied_updates'] != 36
            or result['attempted_updates'] != 36 or
            not result['final_training_ce']['val_loss'] < result['initial_training_ce']['val_loss']
        ):
            raise ValueError('A cell did not complete its finite learning diagnostic')
        if name == 'teacher':
            continue
        if not result['distillation']['teacher']['state_unchanged']:
            raise ValueError('Teacher changed')
        if any(result[key] != results['clean'][key] for key in count_keys):
            raise ValueError('Student work counts differ')
        histories[name] = json.loads((output / name / 'run/history.json').read_text())
    if results['clean']['report_metrics'] != results['zero_sigma']['report_metrics']:
        raise ValueError('Clean/zero-noise reports differ')
    if [r['loss'] for r in histories['clean']] != [r['loss'] for r in histories['zero_sigma']]:
        raise ValueError('Clean/zero-noise loss histories differ')
    weights = [
        torch.load(output / name / 'run/live.pt', weights_only=True)['state_dict']
        for name in ('clean', 'zero_sigma')
    ]
    if (
        set(weights[0]) != set(weights[1])
        or any(not torch.equal(value, weights[1][key]) for key, value in weights[0].items())
    ):
        raise ValueError('Clean/zero-noise checkpoint weights differ')
    for name, history in histories.items():
        for index, row in enumerate(history):
            reference = histories['clean'][index]['distillation']['calls']
            for stream, call in enumerate(row['distillation']['calls']):
                if any(
                    call[key] != reference[stream][key]
                    for key in ('original_labels_sha256', 'original_inputs_sha256')
                ):
                    raise ValueError('Original input/label hashes differ across controls')
                if name == 'clean':
                    continue
                metrics = call['perturbation']
                if metrics['stage'] != ('early' if index < 18 else 'clean'):
                    raise ValueError('Wrong noise stage')
                for side in ('teacher', 'student'):
                    expected = index < 18 and name in (side + '_only', 'both')
                    if (metrics[side] is not None) != expected:
                        raise ValueError('Wrong active noise side')
                    if not expected:
                        continue
                    paired = histories['both'][index]['distillation']['calls'][stream][
                        'perturbation'][side]
                    if any(
                        metrics[side][key] != paired[key] for key in
                        ('seeds', 'ids_sha256', 'coefficients_sha256', 'eligible_sha256')
                    ):
                        raise ValueError('Independent-side draws differ from both control')
    return dict(
        all_learning=True,
        matched_student_counts=True,
        clean_zero_loss_weights_report_exact=True,
        scheduled_sides_and_paired_draws=True,
        original_input_label_hashes_matched=True,
        all_teachers_unchanged=True
    )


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
    ] = 'Complete 36 updates; finite final clean training CE below initial; exact clean/zero-sigma parity; unchanged teacher; matched original counts. Publish all fixed reports, no gain requirement.'
    teacher = copy.deepcopy(student)
    teacher['model'] = replace(S.from_dict(teacher['model']), width=48, depth=3).to_dict()
    teacher['seed'] = 43
    teacher['validation'][
        'decision_rule'
    ] = 'Complete same-corpus clean teacher; bind fixed live artifact before freezing all five students.'
    teacher = StudyProtocol.from_dict(teacher)
    teacher.freeze(output / 'teacher/protocol.json')
    noise = TokenNoiseSpec(until_update=18)
    variants = dict(
        clean=None,
        zero_sigma=replace(noise, sigma=0),
        teacher_only=replace(noise, mode='teacher'),
        student_only=replace(noise, mode='student'),
        both=noise
    )
    templates = {}
    for name, perturbation in variants.items():
        raw = copy.deepcopy(student)
        raw['training']['objective'] = asdict(
            ObjectiveSpec(
                distillation=DistillationSpec(
                    alpha=0.5,
                    temperature=2,
                    tokenizer_sha256=datasets['train'].tokenizer_sha256,
                    training_cache_sha256=datasets['train'].identity()['cache_sha256'],
                    perturbation=perturbation
                )
            )
        )
        raw[
            'rng_policy'
        ] += '; distillation v1 alpha0 skips teacher loading/inference; private eval/no-grad teacher load/inference preserves CPU RNG'
        if perturbation is not None:
            raw[
                'rng_policy'
            ] += '; token noise v1 isolated CPU SHA256(seed,rank,step,microbatch,side,substream); zero/disabled/late bypass; independent teacher/student streams'
        templates[name] = raw

    plan = dict(
        schema_version=1,
        code=code_identity(repository),
        teacher_protocol=teacher.to_dict(),
        teacher_protocol_sha256=teacher.sha256,
        student_templates=templates,
        order=list(CELLS),
        total_workflow_seconds=360,
        max_run_seconds=60,
        training_launched=False,
        teacher_binding='Only the actual TeacherArtifact fields replace each null teacher; freeze all five complete protocols before any student run.',
        metrics=dict(
            ce='nats/token', bpb='bits/byte', sigma='token-space Gaussian coefficient scale'
        ),
        source='https://arxiv.org/html/2611.11598v1',
        cost_scope='Initial plan preparation separately timed outside shared execution budget; original teacher once jointly, once per standalone method; final serialization/hashing separate.'
    )
    # asdict preserves tuples; compare the same JSON representation on reload.
    plan = json.loads(json.dumps(plan, allow_nan=False))
    write(output / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    write(
        output / 'preparation.json',
        dict(
            initial_plan_preparation_seconds=perf_counter() - start,
            timer='Before directory/data/protocol preparation through completed plan serialization; this preparation record excluded.',
            plan_sha256=content_hash(plan)
        )
    )
    return plan, teacher, datasets, counts


def execute(output, repository, plan, teacher, datasets, counts):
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
        saved = json.loads((output / 'plan.json').read_text())
        if (
            saved != dict(plan=plan, plan_sha256=content_hash(plan))
            or code_identity(repository) != plan['code']
        ):
            raise ValueError('Frozen perturbation plan or source changed')
        if StudyProtocol.load(output / 'teacher/protocol.json'
                              ).sha256 != plan['teacher_protocol_sha256']:
            raise ValueError('Teacher protocol differs from frozen plan')
        budget.check()
        result = run_study(
            output / 'teacher/protocol.json',
            datasets,
            counts,
            output / 'teacher/run',
            repository=repository,
            shared_budget=budget
        )
        results['teacher'] = result
        if result['status'] != 'complete':
            raise ValueError('Incomplete teacher cannot supervise students')
        artifact = TeacherArtifact.from_study(
            output / 'teacher/protocol.json', output / 'teacher/run'
        )
        protocols = {}
        for name in plan['order']:
            raw = copy.deepcopy(plan['student_templates'][name])
            raw['training']['objective']['distillation']['teacher'] = asdict(artifact)
            protocols[name] = StudyProtocol.from_dict(raw)
            protocols[name].freeze(output / name / 'protocol.json')
        matrix = dict(
            plan_sha256=content_hash(plan),
            teacher=asdict(artifact),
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
                raise ValueError('Bound matrix or source changed')
            for cell, protocol in protocols.items():
                if StudyProtocol.load(output / cell / 'protocol.json').sha256 != protocol.sha256:
                    raise ValueError('A frozen student protocol changed')
            result = run_study(
                output / name / 'protocol.json',
                datasets,
                counts,
                output / name / 'run',
                repository=repository,
                shared_budget=budget
            )
            results[name] = result
            if result['status'] != 'complete':
                raise ValueError('A student did not complete its frozen horizon')
            artifact.verify()
            budget.check()
        verification = verify_saved_controls(output, results)
        budget.check()
        summary.update(
            status='complete',
            results=results,
            teacher=asdict(artifact),
            matrix_sha256=content_hash(matrix),
            verification=verification,
            workflow_seconds=budget.elapsed,
            sum_run_wall_seconds=sum(
                r['timings']['wall_through_scoring_seconds'] for r in results.values()
            ),
            initial_plan_preparation=json.loads((output / 'preparation.json').read_text()),
            note='Equal update horizon and wall ceiling; measured wall differs. No report selection, iso-wall throughput or Tiny Track gain claim.'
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
    plan, teacher, data, counts = freeze_workflow(args.output, Path.cwd())
    print(
        json.dumps(
            dict(
                training_launched=False,
                plan=str(args.output / 'plan.json'),
                teacher_binding='pending_actual_teacher_hash'
            )
        ),
        flush=True
    )
    if args.run:
        result = execute(args.output, Path.cwd(), plan, teacher, data, counts)
        print(
            json.dumps(
                dict(
                    status=result['status'],
                    report={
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
