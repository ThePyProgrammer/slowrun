"""Freeze three fixed-evaluator window controls; explicitly opt in with --run."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from slowrun import specs as S
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.studies import StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.protocol import training_from_dict
from slowrun.training import AttentionWindowSchedule, WindowStage


def freeze_matrix(output, repository):
    reference, datasets, byte_counts = diagnostic_protocol(repository)
    base = reference.to_dict()
    model = S.from_dict(base['model'])
    model = replace(
        model,
        block=replace(
            model.block,
            attention=replace(
                model.block.attention,
                windows=S.WindowPattern(pattern='SSSL', short_fraction=1.0, last_full=True)
            )
        )
    )
    original = training_from_dict(base['training'])
    schedules = dict(
        static=None,
        constant=AttentionWindowSchedule((WindowStage(0, 16, 16), )),
        short_to_full=AttentionWindowSchedule((WindowStage(0, 4, 8), WindowStage(18, 16, 16)))
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    protocols = {}
    for name, schedule in schedules.items():
        protocols[name] = StudyProtocol.create(
            model=model,
            training=replace(original, attention_windows=schedule),
            data=DataSpec(**base['data']),
            runtime=RuntimeSpec(),
            datasets=datasets,
            byte_counts=byte_counts,
            repository=repository,
            source_commit=code_identity(repository)['commit'],
            seed=42,
            max_wall_seconds=60,
            candidates=('live', ),
            selection='fixed',
            fixed_candidate='live',
            decision_rule='Complete 36 updates; constant schedule matches static exactly; static/scheduled clean training CE decreases. Report all declared cells without gain requirement or report-driven selection.'
        )
    for name, protocol in protocols.items():
        protocol.freeze(output / name / 'protocol.json')

    manifest = dict(
        schema_version=1,
        cells={
            name: dict(protocol=p.to_dict(), protocol_sha256=p.sha256)
            for name, p in protocols.items()
        },
        training_launched=False,
        source='https://github.com/qlabs-eng/slowrun/blob/a51d5e0e90d53bc6c8988d24a7bc9971ffa710f3/two_hour/train.py',
        contract='docs/validation/runtime/attention_windows/protocol.md',
        comparison='Matched seed/update/input counts, fixed live candidate and static full-context evaluator; eager CPU timing is not a sparse-kernel speed claim'
    )
    with (output / 'matrix.json').open('x', encoding='utf-8') as file:
        json.dump(
            dict(matrix=manifest, matrix_sha256=content_hash(manifest)),
            file,
            indent=2,
            allow_nan=False
        )
    return protocols, datasets, byte_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', choices=('static', 'constant', 'short_to_full', 'all'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocols, datasets, byte_counts = freeze_matrix(args.output, Path.cwd())
    print(
        json.dumps(dict(training_launched=False, cells=3, matrix=str(args.output / 'matrix.json'))),
        flush=True
    )
    if args.run:
        for name in protocols if args.run == 'all' else (args.run, ):
            result = run_study(
                args.output / name / 'protocol.json',
                datasets,
                byte_counts,
                args.output / name / 'run',
                repository=Path.cwd()
            )
            print(
                json.dumps(
                    dict(
                        cell=name,
                        status=result['status'],
                        report=result['report_metrics'],
                        wall_seconds=result['timings']['wall_through_scoring_seconds'],
                        windows=result.get('attention_windows')
                    )
                ),
                flush=True
            )


if __name__ == '__main__':
    main()
