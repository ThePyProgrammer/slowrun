"""Freeze six authored-text corruption/CE/MTP protocols; training is opt-in."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from slowrun.studies import StudyProtocol, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.protocol import training_from_dict
from slowrun.training import CorruptionSpec, ObjectiveSpec

NAMES = tuple(f'{kind}_r{rate:02d}' for kind in ('ce', 'mtp') for rate in (0, 5, 15))


def freeze_matrix(output, repository):
    """Freeze every cell and a hash-bound manifest before returning run inputs."""
    protocol, datasets, byte_counts = diagnostic_protocol(repository)
    payload = protocol.to_dict()
    training = training_from_dict(payload['training'])

    protocols = {}
    for kind in ('ce', 'mtp'):
        for percent in (0, 5, 15):
            name = f'{kind}_r{percent:02d}'
            variant = replace(
                training,
                objective=ObjectiveSpec(kind=kind),
                corruption=CorruptionSpec(
                    vocab_size=256, protected_ids=(), rate=percent / 100, seed=payload['seed']
                )
            )
            cell = dict(
                payload,
                training=asdict(variant),
                rng_policy=payload['rng_policy'] +
                '; input corruption v1 uses isolated CPU generators keyed by configured seed/rank/epoch/step/stream'
            )
            protocols[name] = StudyProtocol.from_dict(cell)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    entries = []
    for name, cell in protocols.items():
        cell.freeze(output / name / 'protocol.json')
        entries.append(
            dict(
                name=name,
                objective=cell.to_dict()['training']['objective']['kind'],
                replacement_rate=cell.to_dict()['training']['corruption']['rate'],
                protocol_file=f'{name}/protocol.json',
                protocol_sha256=cell.sha256
            )
        )

    manifest = dict(
        schema_version=1,
        purpose='authored-text implementation readiness, not the Tiny campaign',
        comparison_owner='https://github.com/ThePyProgrammer/slowrun/issues/18',
        entries=entries,
        training_launched=False,
        selection='fixed live checkpoint; no report-set selection',
        source='https://arxiv.org/html/2606.16246v1',
        note='MTP is existing shared-head MTP, not the paper offset-conditioning task; evaluation remains clean.'
    )
    with (output / 'manifest.json').open('x', encoding='utf-8') as file:
        json.dump(
            dict(manifest=manifest, manifest_sha256=content_hash(manifest)),
            file,
            indent=2,
            allow_nan=False
        )
    return protocols, datasets, byte_counts, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--run', choices=NAMES, help='Run only this cell after all six protocols are frozen'
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, datasets, byte_counts, manifest = freeze_matrix(args.output, Path.cwd())
    print(
        json.dumps(
            dict(
                manifest=str(args.output / 'manifest.json'),
                cells=len(manifest['entries']),
                training_launched=False
            )
        ),
        flush=True
    )
    if args.run:
        result = run_study(
            args.output / args.run / 'protocol.json',
            datasets,
            byte_counts,
            args.output / args.run / 'run',
            repository=Path.cwd()
        )
        print(
            json.dumps(
                dict(
                    cell=args.run,
                    status=result['status'],
                    initial_clean_train_ce=result['initial_training_ce']['val_loss'],
                    final_clean_train_ce=result['final_training_ce']['val_loss'],
                    clean_report=result['report_metrics'],
                    corruption=result['corruption']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
