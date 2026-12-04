"""Freeze fixed-mask and exact active-capacity dense controls; --run opts into CPU training."""

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun import build_gpt, specs as S
from slowrun.data.io import sha256_file
from slowrun.models.checkpoint import load_model
from slowrun.models.sparsity import sparsity_report, validate_fixed_masks
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.runner import WallBudget

CELLS = ('dense', 'zero', 'sparse25', 'dense_match25', 'sparse50', 'dense_match50')


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def freeze_workflow(output, repository):
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reference, datasets, counts = diagnostic_protocol(repository)
    raw = reference.to_dict()
    model = S.from_dict(raw['model'])
    raw['candidates'] = ['live']
    raw['selection'] = dict(kind='fixed', fixed_candidate='live')
    raw['validation'][
        'decision_rule'
    ] = '36 complete finite updates and decrease clean train CE; exact dense/zero parity; fixed inactive zeros/hash invariants; exact active-capacity dense counts. Publish all fixed reports without gain or sparse-speed claim.'
    variants = dict(
        dense=model,
        zero=replace(model, sparsity=S.FixedSparsity(rate=0)),
        sparse25=replace(model, sparsity=S.FixedSparsity(rate=0.25)),
        sparse50=replace(model, sparsity=S.FixedSparsity(rate=0.5))
    )
    variants['dense_match25'] = replace(
        model, block=replace(model.block, mlp=S.SquaredReLU(hidden_ratio=2.5))
    )
    variants['dense_match50'] = replace(
        model, block=replace(model.block, mlp=S.SquaredReLU(hidden_ratio=1.0))
    )

    protocols = {}
    capacity = {}
    for name in CELLS:
        cell = copy.deepcopy(raw)
        cell['model'] = variants[name].to_dict()
        if variants[name].sparsity is not None:
            cell[
                'rng_policy'
            ] += '; fixed sparsity v1 isolated CPU SHA256(seed,canonical parameter name,shape), exact per-matrix count; rate0 no masks/draws'
        protocols[name] = StudyProtocol.from_dict(cell)
        protocols[name].freeze(output / name / 'protocol.json')
        with torch.device('meta'):
            metadata = build_gpt(variants[name])
        capacity[name] = sparsity_report(metadata)
    for suffix in ('25', '50'):
        if capacity['sparse' + suffix]['structural_active_parameters'] != capacity[
            'dense_match' + suffix]['total_parameters']:
            raise ValueError(
                'Declared dense control does not exactly match structural active capacity'
            )

    plan = dict(
        schema_version=1,
        code=code_identity(repository),
        protocols={
            n: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
            for n, p in protocols.items()
        },
        order=list(CELLS),
        capacity=capacity,
        total_workflow_seconds=420,
        max_run_seconds=60,
        training_launched=False,
        source='https://arxiv.org/html/2606.01155v1',
        source_code_commit='94414a83665d80bf15d3e081bbdf02c1a64118c1',
        comparison='Same-shape dense/zero/sparse25/sparse50 and exactly structural-active-capacity matched dense controls. Dense kernels/full storage; neither equal capacity nor masks imply equal compute or speed.',
        costs='Initial preparation and final serialization separately timed; model mask construction, verification, optimizer and dense matmuls included in child/workflow wall.'
    )
    # Metadata construction timers are empirical, not part of the capacity identity.
    plan = json.loads(json.dumps(plan, allow_nan=False))
    write(output / 'plan.json', dict(plan=plan, plan_sha256=content_hash(plan)))
    write(
        output / 'preparation.json',
        dict(
            initial_plan_preparation_seconds=perf_counter() - start,
            plan_sha256=content_hash(plan),
            timer='Before directory/data/protocol/metadata preparation through plan serialization; preparation record excluded.'
        )
    )
    return plan, protocols, datasets, counts


def verify_saved_controls(output, results):
    output = Path(output)
    histories = {}
    for name, r in results.items():
        if (
            r['status'] != 'complete' or r['applied_updates'] != 36 or r['attempted_updates'] != 36
            or not r['final_training_ce']['val_loss'] < r['initial_training_ce']['val_loss']
        ):
            raise ValueError('A sparse comparison cell did not complete/learn')
        if any(
            r[key] != results['dense'][key] for key in (
                'input_token_presentations', 'valid_training_targets', 'microbatches',
                'objective_calls'
            )
        ):
            raise ValueError('Sparse comparison original work counts differ')
        histories[name] = json.loads((output / name / 'run/history.json').read_text())
        if name.startswith('sparse'):
            if r['fixed_sparsity']['completed_mask_checks'] != 36:
                raise ValueError('Missing sparse invariant checks')
            model = load_model(output / name / 'run/live.pt')
            validate_fixed_masks(model)
            report = sparsity_report(model)
            if report['masks'] != r['fixed_sparsity']['model']['masks']:
                raise ValueError('Checkpoint fixed topology differs')
    if (
        results['dense']['report_metrics'] != results['zero']['report_metrics']
        or [row['loss']
            for row in histories['dense']] != [row['loss'] for row in histories['zero']]
    ):
        raise ValueError('Dense/zero reports or loss histories differ')
    weights = [
        torch.load(output / n / 'run/live.pt', weights_only=True)['state_dict']
        for n in ('dense', 'zero')
    ]
    if (
        weights[0].keys() != weights[1].keys()
        or any(not torch.equal(v, weights[1][k]) for k, v in weights[0].items())
    ):
        raise ValueError('Dense/zero tensor states differ')
    return dict(
        all_learning=True,
        matched_original_counts=True,
        zero_loss_state_reports_exact=True,
        fixed_masks_preserved=True,
        checkpoint_inactive_weights_zero=True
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
            raise ValueError('Frozen sparse plan or source changed')
        for name in plan['order']:
            budget.check()
            for cell, entry in plan['protocols'].items():
                if StudyProtocol.load(output / cell / 'protocol.json'
                                      ).sha256 != entry['protocol_sha256']:
                    raise ValueError('Frozen sparse protocol changed')
            results[name] = run_study(
                output / name / 'protocol.json',
                datasets,
                counts,
                output / name / 'run',
                repository=repository,
                shared_budget=budget
            )
            if results[name]['status'] != 'complete':
                raise ValueError('Incomplete sparse comparison')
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
        result = execute(args.output, Path.cwd(), plan, protocols, data, counts)
        print(
            json.dumps(
                dict(
                    status=result['status'],
                    reports={
                        n: r['report_metrics']
                        for n, r in result['results'].items()
                    },
                    workflow_seconds=result['workflow_seconds']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
