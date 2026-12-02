"""Freeze two independent CPU studies; --run explicitly trains and calibrates."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.evaluation import (
    CheckpointMember, EnsembleContract, FitSpec, cache_checkpoint, fit_ensemble, evaluate_ensemble,
    ensemble_metrics
)
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.protocol import hardware_identity, training_from_dict
from slowrun.studies.runner import WallBudget


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def freeze_members(output, repository):
    """No training/model allocation; both horizons freeze before either run."""
    base, datasets, byte_counts = diagnostic_protocol(repository)
    resolved = base.to_dict()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    protocols = {}
    for name, seed, width, depth in (('seed42_w32_d2', 42, 32, 2), ('seed43_w48_d3', 43, 48, 3)):
        protocol = StudyProtocol.create(
            model=replace(S.from_dict(resolved['model']), width=width, depth=depth),
            training=training_from_dict(resolved['training']),
            data=DataSpec(**resolved['data']),
            runtime=RuntimeSpec(),
            datasets=datasets,
            byte_counts=byte_counts,
            repository=repository,
            source_commit=code_identity(repository)['commit'],
            seed=seed,
            max_wall_seconds=60,
            candidates=('live', ),
            selection='fixed',
            fixed_candidate='live',
            decision_rule='Complete all 36 updates with finite clean metrics; freeze live member before ensemble calibration. No report-driven member selection or benchmark gain claim.'
        )
        protocol.freeze(output / name / 'protocol.json')
        protocols[name] = protocol
    write(
        output / 'training_matrix.json',
        dict(
            schema_version=1,
            protocols={
                name: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
                for name, p in protocols.items()
            },
            training_launched=False,
            ensemble_protocol='Freeze actual checkpoint hashes after training, before any ensemble cache inference/fitting'
        )
    )
    return protocols, datasets, byte_counts


def run_ensemble(output, repository, protocols, datasets, byte_counts, training_results):
    """Freeze actual inputs, fit on calibration, save weights, then score report."""
    output, repository = Path(output), Path(repository)
    p = next(iter(protocols.values())).to_dict()
    data = DataSpec(**p['data'])
    members = [
        CheckpointMember.from_path(
            output / name / 'run/live.pt',
            member_id=name,
            tokenizer_sha256=datasets['calibration'].tokenizer_sha256
        ) for name in protocols
    ]
    contract = EnsembleContract.create(
        context_length=p['model']['context_length'],
        batch_size=data.batch_size,
        document_attention=data.document_attention,
        tokenizer_sha256=members[0].tokenizer_sha256,
        byte_counts=byte_counts
    )
    specs = {'uniform': FitSpec(method='uniform'), 'fitted': FitSpec()}
    frozen = dict(
        schema_version=1,
        code=code_identity(repository),
        hardware=hardware_identity(RuntimeSpec()),
        members=[asdict(m) for m in members],
        contract=contract.to_dict(),
        splits={role: datasets[role].identity()
                for role in ('calibration', 'report')},
        data=p['data'],
        fit_specs={
            name: asdict(spec)
            for name, spec in specs.items()
        },
        training_protocol_sha256={
            name: protocol.sha256
            for name, protocol in protocols.items()
        },
        budget=dict(
            max_wall_seconds=60,
            timer='Starts before revalidation; includes cache loading/inference/serialization, fitting, selection serialization, report inference/scoring and hashes; final manifest serialization separately timed',
            checks='Work boundaries; individual operations cannot be interrupted'
        ),
        reporting=['all members', 'uniform', 'fitted'],
        metrics=dict(ce='nats/token', bpb='bits/byte'),
        rule='Save uniform/fitted weights before report inference. Require finite complete metrics and valid simplex weights, not improvement. Never select on report.',
        reference_contract='docs/validation/evaluation/checkpoint_ensembles/protocol.md'
    )
    protocol_path = output / 'ensemble_protocol.json'
    write(protocol_path, dict(protocol=frozen, protocol_sha256=content_hash(frozen)))

    budget = WallBudget(60)

    result = dict(
        schema_version=1,
        status='running',
        ensemble_protocol_sha256=content_hash(frozen),
        validated_revision=frozen['code']['commit']
    )

    try:
        loaded = json.loads(protocol_path.read_text(encoding='utf-8'))
        if loaded['protocol_sha256'] != content_hash(loaded['protocol']):
            raise ValueError('Ensemble protocol changed')
        if code_identity(repository) != frozen['code'] or hardware_identity(RuntimeSpec()
                                                                            ) != frozen['hardware']:
            raise ValueError('Ensemble code/hardware changed after freezing')
        if any(
            datasets[role].identity() != identity for role, identity in frozen['splits'].items()
        ):
            raise ValueError('Ensemble split changed after freezing')
        budget.check()
        cache_rows, serialization_seconds = [], 0.0

        def collect(role):
            nonlocal serialization_seconds
            caches = []
            for member in members:
                budget.check()
                cache = cache_checkpoint(
                    member, datasets[role], data, byte_counts, contract, role=role
                )
                path = output / f'{role}_{member.member_id}.pt'
                start = perf_counter()
                cache.save(path)
                cache_rows.append(
                    dict(
                        file=path.name,
                        file_sha256=sha256_file(path),
                        file_bytes=path.stat().st_size,
                        cache_sha256=cache.sha256,
                        metadata=cache.metadata
                    )
                )
                serialization_seconds += perf_counter() - start
                caches.append(cache)
                budget.check()
            return caches

        calibration = collect('calibration')
        selections = {}
        for name, spec in specs.items():
            budget.check()
            selection = fit_ensemble(calibration, spec)
            start = perf_counter()
            selection.save(output / f'{name}_selection.json')
            serialization_seconds += perf_counter() - start
            selections[name] = selection
            budget.check()
        # This event order is intentional: neither fitter receives report arrays.
        report = collect('report')
        start = perf_counter()
        result.update(
            report_metrics={
                name: evaluate_ensemble(selection, report)
                for name, selection in selections.items()
            },
            member_report_metrics={
                member.member_id: ensemble_metrics([cache], [1])
                for member, cache in zip(members, report)
            },
            selections={
                name: selection.to_dict()
                for name, selection in selections.items()
            },
            caches=cache_rows,
            event_order=[
                'freeze training protocols', 'train both members', 'freeze ensemble protocol',
                'cache calibration', 'fit uniform and EM', 'save both selections', 'cache report',
                'score all declared outputs'
            ]
        )
        scoring_seconds = perf_counter() - start
        budget.check()
        result.update(
            status='complete',
            costs=dict(
                pipeline_wall_seconds=budget.elapsed,
                member_training_wall_seconds=sum(
                    r['timings']['wall_through_scoring_seconds'] for r in training_results.values()
                ),
                training_final_serialization_and_hashing_seconds=sum(
                    json.loads((output / name / 'run/artifacts.json'
                                ).read_text())['final_serialization_and_hashing_seconds']
                    for name in protocols
                ),
                checkpoint_load_seconds=sum(
                    c['metadata']['costs']['checkpoint_load_seconds'] for c in cache_rows
                ),
                inference_seconds=sum(
                    c['metadata']['costs']['inference_seconds'] for c in cache_rows
                ),
                selection_seconds=sum(
                    s.to_dict()['selection_seconds'] for s in selections.values()
                ),
                cache_and_selection_serialization_hash_seconds=serialization_seconds,
                report_scoring_seconds=scoring_seconds,
                inference_forward_calls=sum(
                    c['metadata']['costs']['forward_calls'] for c in cache_rows
                ),
                inference_input_token_visits=sum(
                    c['metadata']['costs']['input_token_visits'] for c in cache_rows
                ),
                cache_tensor_bytes=sum(
                    c['metadata']['costs']['tensor_storage_bytes'] for c in cache_rows
                ),
                cache_file_bytes=sum(c['file_bytes'] for c in cache_rows),
                checkpoint_file_bytes=sum(Path(m.path).stat().st_size for m in members)
            ),
            limitations='Authored ASCII CPU FP32 diagnostic; single fixed independent pair, not allocation/snapshot sweep or FineWeb/Tiny gain. Declared hashes/ranges cannot certify semantic disjointness.'
        )
    except BaseException as error:
        result.update(
            status='failed',
            failure=dict(type=type(error).__name__, message=str(error)),
            elapsed_seconds=budget.elapsed
        )
        raise
    finally:
        start = perf_counter()
        write(output / 'ensemble_result.json', result)
        paths = sorted(p for p in output.rglob('*') if p.is_file())
        write(
            output / 'artifacts.json',
            dict(
                sha256={path.relative_to(output).as_posix(): sha256_file(path)
                        for path in paths},
                final_serialization_and_hashing_seconds=perf_counter() - start
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocols, datasets, byte_counts = freeze_members(args.output, Path.cwd())
    print(
        json.dumps(
            dict(
                training_launched=False, training_matrix=str(args.output / 'training_matrix.json')
            )
        ),
        flush=True
    )
    if args.run:
        results = {}
        for name in protocols:
            result = run_study(
                args.output / name / 'protocol.json',
                datasets,
                byte_counts,
                args.output / name / 'run',
                repository=Path.cwd()
            )
            if result['status'] != 'complete':
                raise RuntimeError('Incomplete member cannot enter the ensemble')
            results[name] = result
            print(
                json.dumps(
                    dict(member=name, status=result['status'], report=result['report_metrics'])
                ),
                flush=True
            )
        result = run_ensemble(args.output, Path.cwd(), protocols, datasets, byte_counts, results)
        print(
            json.dumps(
                dict(
                    status=result['status'], report=result['report_metrics'], costs=result['costs']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
