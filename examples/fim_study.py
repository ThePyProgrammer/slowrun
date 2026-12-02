"""Freeze standalone FIM CE protocols; only an explicitly selected cell trains."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from slowrun import specs as S
from slowrun.experiment import DataSpec, FIMSpec, RuntimeSpec
from slowrun.studies import StudyData, StudyProtocol, code_identity, content_hash, run_study
from slowrun.studies.__main__ import diagnostic_inputs, diagnostic_protocol
from slowrun.studies.protocol import training_from_dict

RATES = dict(off=(0, 0), psm=(1, 0), spm=(0, 1), fim50=(0.25, 0.25))


def freeze_matrix(output, repository):
    reference, _, _ = diagnostic_protocol(repository)
    base = reference.to_dict()
    original, _ = diagnostic_inputs()
    tokenizer = content_hash(
        dict(
            kind='ascii-byte-with-fim-v1',
            natural_ids=256,
            prefix_id=256,
            suffix_id=257,
            middle_id=258,
            forward_id=259,
            padding_id=260
        )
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
    byte_counts = torch.cat((torch.ones(256, dtype=torch.int64), torch.zeros(5, dtype=torch.int64)))
    model = replace(S.from_dict(base['model']), vocab_size=261)
    training, data = training_from_dict(base['training']), DataSpec(**base['data'])

    protocols = {}
    for name, (psm, spm) in RATES.items():
        policy = FIMSpec(
            256, 257, 258, 259, 260, psm_rate=psm, spm_rate=spm, protected_ids=(10, ), seed=42
        )
        protocols[name] = StudyProtocol.create(
            model=model,
            training=training,
            data=replace(data, fim=policy),
            runtime=RuntimeSpec(),
            datasets=datasets,
            byte_counts=byte_counts,
            repository=repository,
            source_commit=code_identity(repository)['commit'],
            seed=42,
            max_wall_seconds=60,
            candidates=('live', 'ema', 'recency_average'),
            decision_rule='Readiness: final clean unmarked forward training CE < initial clean training CE; no FIM/Tiny improvement claim.'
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
        purpose='Standalone FIM CE readiness, not an efficacy comparison',
        entries=entries,
        training_launched=False,
        source='https://arxiv.org/html/2606.16246v1',
        author_source='https://github.com/michaelchen-lab/data-augmentations-for-pretraining/blob/ff8dafcc5602d155aa62d199486769c683cc6665/src/model.py',
        limitation='Enabled fragment packing/controls change the update horizon; #18 needs matched controls.',
        comparison_owner='https://github.com/ThePyProgrammer/slowrun/issues/18'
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
    parser.add_argument('--run', choices=tuple(RATES))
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
                    data_accounting=result.get('training_data_accounting')
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
