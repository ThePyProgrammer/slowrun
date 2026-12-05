"""Prepare a frozen plan, or run it under torchrun (no implicit training)."""

import argparse
import json
from pathlib import Path

import torch

from slowrun.experiment import RuntimeSpec
from .campaign import freeze_campaign, freeze_campaign_cell, report_campaign, select_campaign
from .plan import freeze_diagnostic, freeze_plan
from .fineweb import inspect_fineweb, prepare_screening_inputs
from .preflight import freeze_preflight, run_preflight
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
    execute.add_argument('--run-directory', type=Path)
    preflight = sub.add_parser('prepare-preflight', help='Freeze a pinned-source parity check')
    preflight.add_argument('--output', type=Path, required=True)
    preflight.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    preflight.add_argument('--backend', choices=('sdpa', 'fa3'), default='sdpa')
    preflight.add_argument('--compile', action='store_true')
    preflight.add_argument('--fp8', action='store_true')
    preflight.add_argument('--full-size', action='store_true')
    preflight.add_argument('--world-size', type=int, default=1)
    preflight.add_argument('--batch-size', type=int, default=2)
    preflight.add_argument('--steps', type=int, default=3)
    preflight.add_argument('--seed', type=int, default=42)
    preflight.add_argument('--schedule-updates', type=int, default=100)
    preflight.add_argument('--rtol', type=float)
    preflight.add_argument('--atol', type=float)
    preflight.add_argument('--max-wall-seconds', type=float, default=120)
    check = sub.add_parser('run-preflight')
    check.add_argument('--plan', type=Path, required=True)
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
    split = sub.add_parser(
        'prepare-screening-inputs', help='Stage a document-disjoint calibration cache'
    )
    split.add_argument('--inputs', type=Path, required=True)
    split.add_argument('--output', type=Path, required=True)
    split.add_argument('--calibration-tokens', type=int, required=True)
    campaign = sub.add_parser(
        'prepare-campaign', help='Freeze the campaign cell matrix without a GPU'
    )
    campaign.add_argument('--request', type=Path, required=True)
    campaign.add_argument('--output', type=Path, required=True)
    cell = sub.add_parser(
        'prepare-campaign-cell', help='Freeze one campaign cell on its actual node'
    )
    cell.add_argument('--campaign', type=Path, required=True)
    cell.add_argument('--cell', required=True)
    cell.add_argument('--output', type=Path, required=True)
    cell.add_argument('--selection', type=Path)
    cell.add_argument('--screening-results', type=Path)
    select = sub.add_parser(
        'select-campaign', help='Read completed calibration cells and freeze a selection'
    )
    select.add_argument('--campaign', type=Path, required=True)
    select.add_argument('--results', type=Path, required=True)
    select.add_argument('--output', type=Path, required=True)
    report = sub.add_parser('report-campaign', help='Aggregate the selected matched report cells')
    report.add_argument('--campaign', type=Path, required=True)
    report.add_argument('--selection', type=Path, required=True)
    report.add_argument('--screening-results', type=Path, required=True)
    report.add_argument('--results', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'prepare':
        if args.request:
            freeze_plan(args.output, json.loads(args.request.read_text()), repository=Path.cwd())
        else:
            freeze_diagnostic(args.output, repository=Path.cwd())
        print(json.dumps(dict(training_launched=False, plan=str(args.output / 'plan.json'))))
    elif args.command == 'prepare-preflight':
        if args.device == 'cuda' and (args.rtol is None or args.atol is None):
            parser.error('CUDA preflight requires explicit --rtol and --atol')
        runtime = RuntimeSpec(
            args.device, 'bf16' if args.device == 'cuda' else 'fp32', args.backend, args.compile
        )
        request = dict(
            runtime=vars(runtime),
            world_size=args.world_size,
            batch_size=args.batch_size,
            steps=args.steps,
            seed=args.seed,
            schedule_updates=args.schedule_updates,
            fp8=args.fp8,
            full_size=args.full_size,
            max_wall_seconds=args.max_wall_seconds,
            rtol=1e-3 if args.rtol is None else args.rtol,
            atol=5e-4 if args.atol is None else args.atol
        )
        freeze_preflight(args.output, repository=Path.cwd(), request=request)
        print(json.dumps(dict(plan=str(args.output / 'preflight.json'))))
    elif args.command == 'run-preflight':
        result = run_preflight(args.plan, repository=Path.cwd())
        print(json.dumps(result, indent=2))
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
    elif args.command == 'prepare-screening-inputs':
        staged = prepare_screening_inputs(
            args.inputs, args.output, calibration_tokens=args.calibration_tokens
        )
        print(json.dumps(dict(calibration_tokens=staged['calibration_actual_tokens'])))
    elif args.command == 'prepare-campaign':
        protocol = freeze_campaign(
            args.output,
            json.loads(args.request.read_text(encoding='utf-8')),
            repository=Path.cwd()
        )
        print(json.dumps(dict(cells=list(protocol['cells']))))
    elif args.command == 'prepare-campaign-cell':
        freeze_campaign_cell(
            args.campaign,
            args.cell,
            args.output,
            repository=Path.cwd(),
            selection=args.selection,
            screening_results=args.screening_results
        )
    elif args.command == 'select-campaign':
        selected = select_campaign(args.campaign, args.results, args.output, repository=Path.cwd())
        print(json.dumps(selected['selected']))
    elif args.command == 'report-campaign':
        result = report_campaign(
            args.campaign,
            args.selection,
            args.screening_results,
            args.results,
            args.output,
            repository=Path.cwd()
        )
        print(json.dumps(result['effects'], indent=2))
    else:
        result = run_plan(args.plan, repository=Path.cwd(), run_directory=args.run_directory)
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
