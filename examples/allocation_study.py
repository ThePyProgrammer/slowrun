"""Freeze a bounded forty-cell plan; --run executes a conditional CPU diagnostic."""

import argparse
from dataclasses import asdict, replace
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from slowrun import specs as S
from slowrun.data.io import sha256_file
from slowrun.evaluation import (
    CheckpointMember, EnsembleContract, FitSpec, cache_checkpoint, fit_ensemble, evaluate_ensemble
)
from slowrun.experiment import DataSpec
from slowrun.studies import StudyProtocol, code_identity, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.allocation import (
    UNITS, AllocationCell, AllocationRecord, CalibrationObservation, CalibrationScore,
    CostComponents, fit_transfer, fit_runtime, fit_loss, predict_hyperparameters, predict_runtime,
    predict_loss, suggest_allocation
)
from slowrun.studies.runner import WallBudget, StudyBudgetExceeded

LR_GRID = (0.5, 1.0)
DECAY_GRID = (0.0, 0.1)
RUN_SECONDS = 10
STUDY_SECONDS = 180
PRODUCTION_SECONDS = 30
THRESHOLDS = dict(excess_ce=0.05, loss_mae=0.10, runtime_mare=0.50)


def write(path, value):
    """Replace complete progress records, never expose half-written JSON."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def freeze_plan(output, repository):
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base, datasets, byte_counts = diagnostic_protocol(repository)

    protocols = {}
    cells = {}

    entries = []
    for phase, width, epochs in [('fitting', w, r)
                                 for w, r in product((16, 32), (2, 4))] + [('heldout', 24, 3)]:
        for lr, decay, seed in product(LR_GRID, DECAY_GRID, (42, 43)):
            name = f'w{width}_e{epochs}_lr{lr:g}_wd{decay:g}_s{seed}'
            raw = base.to_dict()
            raw['model'] = replace(S.from_dict(raw['model']), width=width, depth=2).to_dict()
            raw['training']['epochs'] = epochs
            raw['training']['optimizer'].update(lr_multiplier=lr, weight_decay=decay)
            raw['seed'] = seed
            raw['budget']['max_wall_seconds'] = RUN_SECONDS
            raw['candidates'] = ['live']
            raw['selection'] = dict(kind='fixed', fixed_candidate='live')
            raw['validation'][
                'decision_rule'
            ] = 'Complete fixed live checkpoint; calibration-only allocation. No report-based choices or benchmark claim.'
            protocol = StudyProtocol.from_dict(raw)
            protocol.freeze(output / name / 'protocol.json')
            cell = AllocationCell.from_protocol(
                name, f'w{width}_e{epochs}', protocol, datasets, phase=phase
            )
            protocols[name] = protocol
            cells[name] = cell
            entries.append(
                dict(
                    cell=asdict(cell),
                    protocol_file=f'{name}/protocol.json',
                    predicted=dict(
                        training_seconds=0.5 + cell.work_flops / 1e9,
                        source='Unmeasured planning proposal: 0.5 seconds + proxy FLOPs/1e9; not a fitted estimate or bound'
                    ),
                    measured=None,
                    status='planned'
                )
            )
    value = dict(
        schema_version=1,
        units=UNITS,
        kind='allocation_diagnostic_plan',
        code=code_identity(repository),
        hardware=base.to_dict()['hardware'],
        entries=entries,
        study_seconds=STUDY_SECONDS,
        run_seconds=RUN_SECONDS,
        production_seconds=PRODUCTION_SECONDS,
        thresholds=THRESHOLDS,
        member_counts=[1, 2],
        lr_grid=list(LR_GRID),
        decay_grid=list(DECAY_GRID),
        conditional_rule='Run sixteen fitting seed42 cells, four fitting winners at seed43, four heldout seed42 cells and prescribed heldout seed43; others remain pruned unless needed for frozen final materialization',
        fallback='w16_e2_lr1_wd0_s42',
        training_launched=False,
        timer='Execution starts before first frozen-cell validation; preparation/final manifest serialization separate; boundary checks cannot preempt a Torch call',
        limits='One authored-text CPU ladder, local fits only; no empirical scaling/GPU/equal-budget gain claim',
        preparation_seconds=perf_counter() - start
    )
    record = AllocationRecord.create(value)
    record.save(output / 'plan.json')
    return record, protocols, cells, datasets, byte_counts


def execute(output, repository, plan, protocols, cells, datasets, byte_counts):
    output = Path(output)
    repository = Path(repository)
    budget = WallBudget(STUDY_SECONDS)
    ledger = {
        entry['cell']['cell_id']: {
            **entry, 'status': 'not_attempted'
        }
        for entry in plan.to_dict()['entries']
    }
    observed = {}
    caches = {}
    training = {}
    selections = {}
    score_rows = {}

    result = dict(
        schema_version=1,
        status='running',
        validated_revision=plan.to_dict()['code']['commit'],
        plan_sha256=plan.sha256,
        promotion=None,
        scaling_conclusions_pending=True
    )
    data = DataSpec(**next(iter(protocols.values())).to_dict()['data'])
    contract = EnsembleContract.create(
        context_length=16,
        batch_size=data.batch_size,
        document_attention=data.document_attention,
        tokenizer_sha256=datasets['calibration'].tokenizer_sha256,
        byte_counts=byte_counts
    )

    def persist():
        write(output / 'ledger.json', list(ledger.values()))

    def run_cell(name, purpose):
        if name in observed:
            return observed[name]
        row = ledger[name]
        started = perf_counter()
        try:
            budget.check()
            if budget.seconds - budget.elapsed < RUN_SECONDS:
                row.update(
                    status='budget_pruned',
                    reason='Cannot reserve a complete cell cap within remaining study time'
                )
                raise StudyBudgetExceeded(row['reason'])
            row.update(status='running', purpose=purpose)
            persist()
            record = run_study(
                output / name / 'protocol.json',
                datasets,
                byte_counts,
                output / name / 'run',
                repository=repository
            )
            if record['status'] != 'complete':
                raise ValueError('Required training horizon is incomplete')
            artifact = json.loads(
                (output / name / 'run/artifacts.json').read_text(encoding='utf-8')
            )
            wall = record['timings']['wall_through_scoring_seconds'] + artifact[
                'final_serialization_and_hashing_seconds']
            member = CheckpointMember.from_path(
                output / name / 'run/live.pt',
                member_id=name,
                tokenizer_sha256=contract.tokenizer_sha256
            )
            start = perf_counter()
            cache = cache_checkpoint(
                member, datasets['calibration'], data, byte_counts, contract, role='calibration'
            )
            cache_inference_elapsed = perf_counter() - start
            start = perf_counter()
            cache.save(output / name / 'calibration.pt')
            digest = sha256_file(output / name / 'calibration.pt')
            serialization = perf_counter() - start
            observation = CalibrationObservation.from_cache(cells[name], cache, wall_seconds=wall)
            row.update(
                status='complete',
                measured=dict(
                    training_wall_seconds=wall,
                    calibration_ce=observation.calibration_ce,
                    calibration_generation_seconds=cache_inference_elapsed,
                    calibration_serialization_seconds=serialization,
                    calibration_cache_sha256=cache.sha256,
                    calibration_file_sha256=digest,
                    checkpoint_sha256=member.sha256,
                    applied_updates=record['applied_updates'],
                    planned_updates=record['planned_updates'],
                    input_presentations=record['input_token_presentations'],
                    valid_targets=record['valid_training_targets'],
                    stage_wall_seconds=perf_counter() - started
                )
            )
            observed[name] = observation
            caches[name] = cache
            training[name] = record
            budget.check()
            return observation
        except BaseException as error:
            if row['status'] != 'budget_pruned':
                row['status'] = 'failed'
            row.update(
                failure=dict(type=type(error).__name__, message=str(error)),
                attempted_wall_seconds=perf_counter() - started
            )
            raise
        finally:
            persist()

    def score(name, members):
        key = (name, members)
        if key in score_rows:
            return score_rows[key]
        names = [name] if members == 1 else [name, name.replace('_s42', '_s43')]
        for member in names:
            run_cell(member, 'predeclared replica or frozen final materialization')
        budget.check()
        start = perf_counter()
        selection = fit_ensemble(
            [caches[n] for n in names], FitSpec(method='uniform' if members == 1 else 'em')
        )
        selection.save(output / f'selection_{name}_M{members}.json')
        elapsed = perf_counter() - start
        cell = cells[name]
        row = dict(
            cell_id=name,
            members=members,
            member_ids=names,
            calibration_ce=selection.to_dict()['calibration_loss_history'][-1],
            selection=selection.to_dict(),
            selection_sha256=selection.sha256,
            selection_seconds=elapsed
        )
        selections[key] = selection
        score_rows[key] = row
        budget.check()
        return row

    try:
        frozen = AllocationRecord.load(output / 'plan.json')
        if frozen.sha256 != plan.sha256 or code_identity(repository) != frozen.to_dict()['code']:
            raise ValueError('Frozen allocation plan or code changed')
        if any(
            StudyProtocol.load(output / name / 'protocol.json') != p
            for name, p in protocols.items()
        ):
            raise ValueError('A training cell changed after freezing')
        fitting = [c for c in cells.values() if c.phase == 'fitting' and c.seed == 42]
        heldout = [c for c in cells.values() if c.phase == 'heldout' and c.seed == 42]
        for cell in fitting:
            run_cell(cell.cell_id, 'fitting joint grid')
        winners = []
        for rung in sorted({c.rung_id for c in fitting}):
            winner = min(
                (observed[c.cell_id] for c in fitting if c.rung_id == rung),
                key=lambda o: (o.calibration_ce, o.cell.cell_id)
            )
            winners.append(winner)
            for members in (1, 2):
                score(winner.cell.cell_id, members)
        transfer = fit_transfer(
            [observed[c.cell_id] for c in fitting], lr_grid=LR_GRID, decay_grid=DECAY_GRID
        )
        runtime = fit_runtime(list(observed.values()))
        source_score = next(iter(observed.values())).split_sha256
        loss = fit_loss(
            [
                CalibrationScore(
                    cells[row['cell_id']].parameters, cells[row['cell_id']].epochs, row['members'],
                    row['calibration_ce'], cells[row['cell_id']].recipe_sha256, source_score
                ) for row in score_rows.values()
            ]
        )
        for name, fit in (('transfer', transfer), ('runtime', runtime), ('loss', loss)):
            fit.save(output / f'{name}_fit.json')
        reference = heldout[0]
        prescribed = predict_hyperparameters(transfer, reference.parameters, reference.epochs)
        prescribed_cell = next(
            c for c in heldout
            if (c.lr_multiplier,
                c.weight_decay) == (prescribed['lr_multiplier'], prescribed['weight_decay'])
        )
        heldout_predictions = dict(
            prescription=prescribed,
            cell_id=prescribed_cell.cell_id,
            losses={
                str(m): predict_loss(loss, reference.parameters, reference.epochs, m)
                for m in (1, 2)
            },
            runtimes={c.cell_id: predict_runtime(runtime, c)
                      for c in heldout},
            thresholds=THRESHOLDS,
            fit_sha256=dict(transfer=transfer.sha256, runtime=runtime.sha256, loss=loss.sha256)
        )
        # No held-out outcomes have been generated or passed to any fitter yet.
        write(output / 'heldout_predictions.json', heldout_predictions)
        for cell in heldout:
            run_cell(cell.cell_id, 'held-out joint-grid validation; never refit')
        heldout_scores = {m: score(prescribed_cell.cell_id, m) for m in (1, 2)}
        best = min(
            (observed[c.cell_id] for c in heldout),
            key=lambda o: (o.calibration_ce, o.cell.cell_id)
        )
        runtime_names = [c.cell_id
                         for c in heldout] + [prescribed_cell.cell_id.replace('_s42', '_s43')]
        runtime_predictions = {n: predict_runtime(runtime, cells[n]) for n in runtime_names}
        metrics = dict(
            excess_ce=observed[prescribed_cell.cell_id].calibration_ce - best.calibration_ce,
            loss_mae=sum(
                abs(
                    heldout_predictions['losses'][str(m)]['ce']
                    - heldout_scores[m]['calibration_ce']
                ) for m in (1, 2)
            ) / 2,
            runtime_mare=sum(
                abs(runtime_predictions[n]['seconds'] - observed[n].wall_seconds)
                / observed[n].wall_seconds for n in runtime_names
            ) / len(runtime_names),
            runtime_reserve_coverage=sum(
                observed[n].wall_seconds <= runtime_predictions[n]['reserved_seconds']
                for n in runtime_names
            ) / len(runtime_names),
            log_lr_error=abs(
                math.log(prescribed['continuous_lr_multiplier'] / best.cell.lr_multiplier)
            ),
            transformed_decay_error=abs(
                math.log1p(prescribed['continuous_weight_decay'] / 0.1)
                - math.log1p(best.cell.weight_decay / 0.1)
            )
        )
        promoted = all(metrics[key] <= threshold for key, threshold in THRESHOLDS.items())
        result['promotion'] = dict(
            promoted=promoted,
            metrics=metrics,
            thresholds=THRESHOLDS,
            note='Local readiness gate only; held-out values never refit the models'
        )
        write(output / 'heldout_validation.json', result['promotion'])
        fitting_rows = [
            row for row in ledger.values() if row['measured'] and row['cell']['phase'] == 'fitting'
        ]
        max_inference = max(
            row['measured']['calibration_generation_seconds'] for row in fitting_rows
        )
        max_serialization = max(
            row['measured']['calibration_serialization_seconds'] for row in fitting_rows
        )
        max_selection = max(
            row['selection_seconds'] for row in score_rows.values()
            if cells[row['cell_id']].phase == 'fitting'
        )
        proposal_cells = [c for c in cells.values() if c.seed == 42]
        extras = {
            (c.cell_id, m):
            CostComponents(2 * m * max_inference, max_selection, 2 * m * max_serialization, 0, 0)
            for c, m in product(proposal_cells, (1, 2))
        }
        suggestion = suggest_allocation(
            proposal_cells, [1, 2],
            transfer,
            runtime,
            loss,
            production_seconds=PRODUCTION_SECONDS,
            extras=extras
        )
        suggestion.save(output / 'suggestion.json')
        proposed = suggestion.to_dict()['selected']
        chosen = proposed if promoted and proposed else dict(
            cell_id=plan.to_dict()['fallback'], members=1
        )
        result['suggestion'] = suggestion.to_dict()
        result['final_choice'] = dict(
            cell_id=chosen['cell_id'],
            members=chosen['members'],
            basis='promoted local proposal' if promoted and proposed else
            'predeclared fallback; empirical transfer conclusions pending'
        )
        write(output / 'final_choice.json', result['final_choice'])
        chosen_score = score(chosen['cell_id'], chosen['members'])
        selected = selections[(chosen['cell_id'], chosen['members'])]
        members = chosen_score['member_ids']
        original_cost = sum(
            observed[n].wall_seconds + ledger[n]['measured']['calibration_generation_seconds']
            + ledger[n]['measured']['calibration_serialization_seconds'] for n in members
        ) + chosen_score['selection_seconds']
        # Charge reused training/caches at their original costs, reserving room
        # for final scoring; this is separate from the whole search's spent time.
        if original_cost >= PRODUCTION_SECONDS:
            raise StudyBudgetExceeded(
                'Original selected training/cache costs exceed production ceiling'
            )
        start = perf_counter()
        reports = []
        for name in members:
            budget.check()
            member = CheckpointMember.from_path(
                output / name / 'run/live.pt',
                member_id=name,
                tokenizer_sha256=contract.tokenizer_sha256
            )
            cache = cache_checkpoint(
                member, datasets['report'], data, byte_counts, contract, role='report'
            )
            cache.save(output / name / 'final_report.pt')
            reports.append(cache)
        report = evaluate_ensemble(selected, reports)
        write(output / 'final_report.json', report)
        report_seconds = perf_counter() - start
        charged = original_cost + report_seconds
        if charged > PRODUCTION_SECONDS:
            raise StudyBudgetExceeded('Measured selected allocation exceeds production ceiling')
        budget.check()
        result.update(
            status='complete',
            report_metrics=report,
            selected_weights=selected.to_dict()['weights'],
            measured_production_seconds=charged,
            original_training_cache_selection_seconds=original_cost,
            final_report_seconds=report_seconds,
            study_wall_seconds=budget.elapsed,
            scoring=list(score_rows.values()),
            fits=dict(transfer=transfer.to_dict(), runtime=runtime.to_dict(), loss=loss.to_dict()),
            scaling_conclusions_pending=True,
            limitations='One small authored CPU ladder; empirical reserves are not certified. Report scores never enter fitting/selection. No equal-budget or GPU gain established.'
        )
    except BaseException as error:
        result.update(
            status='budget_exceeded' if isinstance(error, StudyBudgetExceeded) else 'failed',
            failure=dict(type=type(error).__name__, message=str(error)),
            study_wall_seconds=budget.elapsed
        )
        raise
    finally:
        for row in ledger.values():
            if row['status'] == 'not_attempted':
                row.update(
                    status='pruned',
                    reason='Conditional grid cell not needed'
                    if result['status'] == 'complete' else 'Study stopped before this cell'
                )
        persist()
        result['ledger_counts'] = {
            status: sum(row['status'] == status for row in ledger.values())
            for status in sorted({row['status']
                                  for row in ledger.values()})
        }
        result['spent_complete_training_seconds'] = sum(o.wall_seconds for o in observed.values())
        result['ledger'] = list(ledger.values())
        start = perf_counter()
        write(output / 'result.json', result)
        files = sorted(p for p in output.rglob('*') if p.is_file() and p.name != 'artifacts.json')
        write(
            output / 'artifacts.json',
            dict(
                sha256={p.relative_to(output).as_posix(): sha256_file(p)
                        for p in files},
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
    plan, protocols, cells, datasets, counts = freeze_plan(args.output, Path.cwd())
    print(
        json.dumps(
            dict(
                mode='frozen_dry_run',
                cells=len(cells),
                training_launched=False,
                plan_sha256=plan.sha256
            )
        ),
        flush=True
    )
    if args.run:
        result = execute(args.output, Path.cwd(), plan, protocols, cells, datasets, counts)
        print(
            json.dumps(
                dict(
                    status=result['status'],
                    promotion=result['promotion'],
                    choice=result['final_choice'],
                    report=result['report_metrics'],
                    study_seconds=result['study_wall_seconds'],
                    ledger=result['ledger_counts']
                )
            ),
            flush=True
        )


if __name__ == '__main__':
    main()
