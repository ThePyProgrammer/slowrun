"""Prepare a frozen plan, or run it under torchrun (no implicit training)."""

import argparse
import json
from pathlib import Path

import torch

from .plan import freeze_diagnostic, freeze_plan
from .fineweb import inspect_fineweb
from .rehearsal import prepare_rehearsal, run_rehearsal
from .run import run_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument(
        '--request',
        type=Path,
        help='Fully resolved request with verified data provenance and byte-count file'
    )
    execute = sub.add_parser('run')
    execute.add_argument('--plan', type=Path, required=True)
    rehearse = sub.add_parser('rehearse', help='Freeze or run the two-rank authored-text rehearsal')
    rehearse.add_argument('--output', type=Path, required=True)
    rehearse.add_argument('--run', action='store_true')
    inspect = sub.add_parser(
        'inspect-fineweb', help='Verify existing offline FineWeb and GPT-2 assets'
    )
    inspect.add_argument('--cache', type=Path, required=True)
    inspect.add_argument('--tokenizer-assets', type=Path, required=True)
    inspect.add_argument('--output', type=Path, required=True)
    inspect.add_argument('--epochs', type=int, required=True)
    inspect.add_argument('--batch-size', type=int, default=32)
    inspect.add_argument('--context-length', type=int, default=2048)
    inspect.add_argument('--world-size', type=int, default=8)
    inspect.add_argument('--accumulation-steps', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'prepare':
        if args.request:
            freeze_plan(args.output, json.loads(args.request.read_text()), repository=Path.cwd())
        else:
            freeze_diagnostic(args.output, repository=Path.cwd())
        print(json.dumps(dict(training_launched=False, plan=str(args.output / 'plan.json'))))
    elif args.command == 'rehearse':
        if not (args.output / 'rehearsal.json').is_file():
            prepare_rehearsal(args.output, repository=Path.cwd())
        if args.run:
            result = run_rehearsal(args.output, repository=Path.cwd())
            print(json.dumps(result, indent=2))
        else:
            print(json.dumps(dict(training_launched=False, output=str(args.output))))
    elif args.command == 'inspect-fineweb':
        record = inspect_fineweb(
            args.cache,
            args.tokenizer_assets,
            args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            context_length=args.context_length,
            world_size=args.world_size,
            accumulation_steps=args.accumulation_steps
        )
        print(
            json.dumps(dict(training_launched=False, expected_updates=record['expected_updates']))
        )
    else:
        result = run_plan(args.plan, repository=Path.cwd())
        if result['rank'] == 0:
            print(
                json.dumps(
                    dict(
                        status=result['status'],
                        updates=result['applied_updates'],
                        **{
                            result['evaluation_split']:
                            result[f"{result['evaluation_split']}_metrics"]
                        }
                    )
                )
            )


if __name__ == '__main__':
    main()
