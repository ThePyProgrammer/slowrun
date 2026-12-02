"""Freeze a same-corpus teacher and student template; --run opts into CPU training."""

import argparse
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun import specs as S
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.runner import WallBudget
from slowrun.training import DistillationSpec, ObjectiveSpec, TeacherArtifact


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def freeze_workflow(output, repository):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reference, datasets, byte_counts = diagnostic_protocol(repository)
    student = reference.to_dict()
    student['candidates'] = ['live']
    student['selection'] = dict(kind='fixed', fixed_candidate='live')
    student['validation'][
        'decision_rule'
    ] = 'Complete 36 updates and clean training CE decreases; original labels and fixed clean evaluator. No report selection or gain requirement.'
    teacher = reference.to_dict()
    teacher['model'] = replace(S.from_dict(teacher['model']), width=48, depth=3).to_dict()
    teacher['seed'] = 43
    teacher['candidates'] = ['live']
    teacher['selection'] = dict(kind='fixed', fixed_candidate='live')
    teacher['validation'][
        'decision_rule'
    ] = 'Complete same-corpus teacher; freeze fixed live artifact before any student training.'
    zero = copy.deepcopy(student)
    zero['training']['objective'] = asdict(
        ObjectiveSpec(distillation=DistillationSpec(alpha=0, temperature=2))
    )

    protocols = {
        name: StudyProtocol.from_dict(raw)
        for name, raw in (('teacher', teacher), ('ce', student), ('alpha0', zero))
    }
    for name, protocol in protocols.items():
        protocol.freeze(output / name / 'protocol.json')
    positive = dict(
        alpha=0.5,
        temperature=2.0,
        temperature_squared=True,
        anneal='constant',
        tokenizer_sha256=datasets['train'].tokenizer_sha256,
        training_cache_sha256=datasets['train'].identity()['cache_sha256']
    )

    plan = dict(
        schema_version=1,
        code=code_identity(repository),
        protocols={
            name: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
            for name, p in protocols.items()
        },
        student_template=student,
        distillation_template=positive,
        teacher_binding='Only actual TeacherArtifact fields may be bound after completed teacher training; freeze full positive student protocol before any student runs',
        total_workflow_seconds=240,
        max_run_seconds=60,
        training_launched=False,
        metrics=dict(clean_ce='nats/token', bpb='bits/byte'),
        source='https://github.com/qlabs-eng/slowrun/blob/4eb2cce258b9edb97862f65349e130507d7c433c/unlimited/train.py'
    )
    write(output / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    return plan, protocols, datasets, byte_counts


def execute(output, repository, plan, protocols, datasets, byte_counts):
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
        envelope = json.loads((output / 'plan.json').read_text())
        if content_hash(
            envelope['plan']
        ) != envelope['plan_sha256'] or envelope['plan'] != plan or code_identity(repository
                                                                                  ) != plan['code']:
            raise ValueError('Frozen distillation plan or source changed')
        for name, entry in plan['protocols'].items():
            if StudyProtocol.load(output / name / 'protocol.json'
                                  ).sha256 != entry['protocol_sha256']:
                raise ValueError('Frozen teacher/control protocol differs from declared plan')
        budget.check()
        teacher = run_study(
            output / 'teacher/protocol.json',
            datasets,
            byte_counts,
            output / 'teacher/run',
            repository=repository,
            shared_budget=budget
        )
        results['teacher'] = teacher
        if teacher['status'] != 'complete':
            raise ValueError('Incomplete teacher cannot supervise a student')
        artifact = TeacherArtifact.from_study(
            output / 'teacher/protocol.json', output / 'teacher/run'
        )
        positive = copy.deepcopy(plan['student_template'])
        positive['training']['objective'] = asdict(
            ObjectiveSpec(
                distillation=DistillationSpec(**plan['distillation_template'], teacher=artifact)
            )
        )
        protocols = {**protocols, 'distilled': StudyProtocol.from_dict(positive)}
        protocols['distilled'].freeze(output / 'distilled/protocol.json')
        bound = dict(
            plan_sha256=content_hash(plan),
            artifact=asdict(artifact),
            protocols={
                name: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
                for name, p in protocols.items()
            }
        )
        write(output / 'bound_matrix.json', dict(matrix=bound, matrix_sha256=content_hash(bound)))
        for name in ('ce', 'alpha0', 'distilled'):
            budget.check()
            if StudyProtocol.load(output / name / 'protocol.json').sha256 != protocols[name].sha256:
                raise ValueError('Frozen student protocol changed before execution')
            result = run_study(
                output / name / 'protocol.json',
                datasets,
                byte_counts,
                output / name / 'run',
                repository=repository,
                shared_budget=budget
            )
            results[name] = result
            if result['status'] != 'complete':
                raise ValueError('Student did not complete its frozen horizon')
            artifact.verify()
            budget.check()
        total = sum(
            result['timings']['wall_through_scoring_seconds'] for result in results.values()
        )
        summary.update(
            status='complete',
            results=results,
            artifact=asdict(artifact),
            matrix_sha256=content_hash(bound),
            workflow_seconds=budget.elapsed,
            sum_run_wall_seconds=total,
            note='Joint workflow charges teacher training once; a standalone distilled method additionally charges original teacher training outside student wall. No cost or gain per minute claim.'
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
        from slowrun.data.io import sha256_file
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
    plan, protocols, datasets, counts = freeze_workflow(args.output, Path.cwd())
    print(
        json.dumps(
            dict(
                training_launched=False,
                plan=str(args.output / 'plan.json'),
                positive_binding='pending_actual_teacher_hash'
            )
        ),
        flush=True
    )
    if args.run:
        result = execute(args.output, Path.cwd(), plan, protocols, datasets, counts)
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
