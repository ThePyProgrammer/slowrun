"""Freeze MIR/CE controls and campaign design; opt in to one readiness cell."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from slowrun import specs as S
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.studies import StudyData, StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_inputs, diagnostic_protocol
from slowrun.studies.protocol import training_from_dict
from slowrun.training import MIRSpec, ObjectiveSpec

NAMES = ('ce', 'mir0', 'mir', 'ce_equal_passes')


def freeze_matrix(output, repository):
    reference, _, _ = diagnostic_protocol(repository)
    base = reference.to_dict()
    original, _ = diagnostic_inputs()
    tokenizer = content_hash(
        dict(kind='ascii-byte-with-mir-mask-v1', natural_ids=256, mask_token_id=256)
    )
    datasets = {
        name:
        StudyData(
            split.payload,
            corpus_id=split.corpus_id,
            dataset_revision=split.dataset_revision,
            tokenizer_sha256=tokenizer,
            start_token=split.start_token
        )
        for name, split in original.items()
    }
    byte_counts = torch.cat((torch.ones(256, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)))
    model = replace(S.from_dict(base['model']), vocab_size=257)
    training, data = training_from_dict(base['training']), DataSpec(**base['data'])

    protocols = {}
    for name in NAMES:
        mir = MIRSpec(257, 256, (256, ),
                      weight=0 if name == 'mir0' else 0.4) if name in ('mir0', 'mir') else None
        settings = replace(
            training,
            objective=ObjectiveSpec(mir=mir),
            epochs=training.epochs * 2 if name == 'ce_equal_passes' else training.epochs
        )
        protocols[name] = StudyProtocol.create(
            model=model,
            training=settings,
            data=data,
            runtime=RuntimeSpec(),
            datasets=datasets,
            byte_counts=byte_counts,
            repository=repository,
            source_commit=code_identity(repository)['commit'],
            seed=42,
            max_wall_seconds=60,
            candidates=('live', 'ema', 'recency_average'),
            curve_every_epochs=1,
            decision_rule='Readiness: final clean training CE < initial clean training CE. Curves use train/calibration; report is separate. No gain per minute or Tiny claim.'
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    entries = []
    for name, protocol in protocols.items():
        protocol.freeze(output / name / 'protocol.json')
        entries.append(
            dict(name=name, protocol_file=f'{name}/protocol.json', protocol_sha256=protocol.sha256)
        )

    manifest = dict(
        schema_version=1,
        purpose='MIR CE readiness and frozen comparison design',
        entries=entries,
        training_launched=False,
        source='https://arxiv.org/html/2606.06888v2',
        comparison_owner='https://github.com/ThePyProgrammer/slowrun/issues/18',
        comparisons=[
            dict(kind='equal_updates', members=['ce', 'mir'], updates=36),
            dict(
                kind='equal_forward_calls',
                members=['ce_equal_passes', 'mir'],
                forward_calls=144,
                limitation='Equal model-call count is not equal wall time or identical optimizer/schedule work'
            ),
            dict(
                kind='equal_wall_time',
                status='design_only_requires_target_hardware_pilot',
                owner='#3/#18',
                rule='On declared hardware, pilot complete update/curve/checkpoint costs, freeze feasible per-method horizons and the same total wall budget before comparison; include both MIR passes and all selection/evaluation costs; interrupted budgets remain incomplete'
            )
        ],
        limitation='Only CE/MIR readiness runs authorized here; lambda0/equal-pass controls remain unexecuted.'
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
    parser.add_argument('--run', choices=NAMES)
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
                    report=result['report_metrics'],
                    mir=result.get('mir'),
                    curve_points=len(result['learning_curves'])
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
