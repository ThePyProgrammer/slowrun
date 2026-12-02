"""Prepare a frozen plan, or run it under torchrun (no implicit training)."""

import argparse
import json
from pathlib import Path

import torch

from .plan import freeze_diagnostic, freeze_plan
from .run import run_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument(
        '--request',
        type=Path,
        help='Fully resolved request with existing train/report caches and byte-count file'
    )
    execute = sub.add_parser('run')
    execute.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'prepare':
        if args.request:
            freeze_plan(args.output, json.loads(args.request.read_text()), repository=Path.cwd())
        else:
            freeze_diagnostic(args.output, repository=Path.cwd())
        print(json.dumps(dict(training_launched=False, plan=str(args.output / 'plan.json'))))
    else:
        result = run_plan(args.plan, repository=Path.cwd())
        if result['rank'] == 0:
            print(
                json.dumps(
                    dict(
                        status=result['status'],
                        report=result['report_metrics'],
                        updates=result['applied_updates']
                    )
                )
            )


if __name__ == '__main__':
    main()
