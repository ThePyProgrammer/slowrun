"""Freeze an isolated stochastic-depth candidate; --run opts into CPU learning."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from slowrun import specs as S
from slowrun.studies import StudyProtocol, run_study
from slowrun.studies.__main__ import diagnostic_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-rate', type=float, default=0.05)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol, datasets, byte_counts = diagnostic_protocol(Path.cwd())
    payload = protocol.to_dict()
    model = S.from_dict(payload['model'])
    model = replace(
        model,
        block=replace(model.block, stochastic_depth=S.StochasticDepth(max_rate=args.max_rate))
    )
    model.validate()
    payload['model'] = model.to_dict()
    protocol = StudyProtocol.from_dict(payload)
    path = protocol.freeze(args.output / 'protocol.json')
    print(
        json.dumps(dict(protocol=str(path), sha256=protocol.sha256, training_launched=False)),
        flush=True
    )
    if args.run:
        result = run_study(path, datasets, byte_counts, args.output / 'run', repository=Path.cwd())
        print(
            json.dumps(
                dict(
                    status=result['status'],
                    initial_train_ce=result['initial_training_ce']['val_loss'],
                    final_train_ce=result['final_training_ce']['val_loss'],
                    report=result['report_metrics']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
