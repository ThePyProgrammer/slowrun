"""Freeze the Tiny campaign matrix and aggregate completed, matched runs."""

from contextlib import nullcontext
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

from slowrun import specs as S
from slowrun.studies import code_identity, content_hash
from slowrun.studies.protocol import training_from_dict, validate_study_splits
from slowrun.training.config import CorruptionSpec
from .launch import launch_attempt
from .plan import freeze_plan, require_h100, runtime_identity, training_budget, write_json
from .run import verify_run_artifacts

REPORT_SEEDS = 3
# Two-sided 95% Student t critical value for exactly three paired seeds (df=2).
T_CRITICAL = 4.302652729749464
DATA_FIELDS = {'caches', 'dataset_provenance'}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_envelope(path, value):
    write_json(path, dict(payload=value, sha256=content_hash(value)))


def _read_envelope(path):
    envelope = _read(path)
    payload = envelope['payload']
    if content_hash(payload) != envelope['sha256']:
        raise ValueError(f'Frozen campaign record changed: {path}')
    return payload


def _recipes(model, training, protected_ids):
    block = model.block
    recipes = {
        'base-mtp': ('control', None, model, training),
        'base-ce': (
            'control', None, model,
            replace(training, objective=replace(training.objective, kind='ce', backend='torch'))
        ),
        'iha': (
            'iha', 'base-mtp',
            replace(
                model,
                block=replace(
                    block, attention=replace(block.attention, head_mixing=S.HeadMixing())
                )
            ), training
        )
    }
    for tag, rate in (('025', 0.025), ('050', 0.05), ('100', 0.10)):
        recipes[f'depth-{tag}'] = (
            'depth', 'base-mtp',
            replace(model,
                    block=replace(block,
                                  stochastic_depth=S.StochasticDepth(max_rate=rate))), training
        )
    for objective in ('ce', 'mtp'):
        control = f'base-{objective}'
        clean = recipes[control][3]
        for tag, rate in (('05', 0.05), ('15', 0.15)):
            noise = CorruptionSpec(model.vocab_size, tuple(protected_ids), rate=rate)
            recipes[f'corrupt-{objective}-{tag}'] = (
                'corruption', control, model, replace(clean, corruption=noise)
            )
    return recipes


def freeze_campaign(path, config, *, repository):
    """Freeze recipe/seed/decision choices while CUDA node validation remains separate."""
    screen = config['screen_request']
    report = config['report_request']
    seeds = config['report_seeds']
    screen_seed = config['screen_seed']
    if (
        len(seeds) != REPORT_SEEDS or len(set([*seeds, screen_seed])) != REPORT_SEEDS + 1
        or any(type(seed) is not int or not 0 <= seed < 2 ** 63 for seed in [*seeds, screen_seed])
    ):
        raise ValueError('Freeze one screen seed and three distinct paired report seeds')
    if set(screen['caches']) != {'train', 'calibration', 'report'} or set(report['caches']
                                                                          ) != {'train', 'report'}:
        raise ValueError(
            'Provide a distinct calibration cache for screening and a separate report request'
        )
    if any(base['caches'].keys() != base['dataset_provenance'].keys() for base in (screen, report)):
        raise ValueError('Declare dataset provenance for every cache')
    for base in (screen, report):
        validate_study_splits(base['dataset_provenance'].values())
    if (
        {
            k: v
            for k, v in screen.items() if k not in DATA_FIELDS
        } != {
            k: v
            for k, v in report.items() if k not in DATA_FIELDS
        } or screen['dataset_provenance']['report'] != report['dataset_provenance']['report']
    ):
        raise ValueError('Keep the same configuration and report identity across stages')
    for name in ('screen_updates', 'report_updates'):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f'Freeze a positive integer {name}')
    timed = training_budget(
        dict(
            training_budget=config['training_budget'], max_wall_seconds=report['max_wall_seconds']
        )
    )
    cuda = report['runtime']['device'] == 'cuda'
    authorized_seconds = config.get('authorized_campaign_seconds')
    if timed is None or cuda and timed['seconds'] != 900:
        raise ValueError('Freeze a training-only budget of 900 seconds for the target campaign')
    if cuda and (
        report['world_size'] != 8 or type(authorized_seconds) not in (int, float)
        or not math.isfinite(authorized_seconds) or authorized_seconds <= report['max_wall_seconds']
    ):
        raise ValueError(
            'CUDA campaign requires eight ranks and an explicitly authorized total budget'
        )

    model = S.from_dict(screen['model']).validate()
    training = training_from_dict(screen['training'])
    if (
        not isinstance(model.block, S.Block) or model.block.attention.head_mixing is not None
        or model.block.stochastic_depth is not None or training.corruption is not None
        or training.objective.kind != 'mtp' or training.objective.alignment != 'upstream_flat'
    ):
        raise ValueError('Start with the unmodified upstream-flat MTP control')
    recipes = _recipes(model, training, config['protected_token_ids'])
    cells = {}
    for variant, (family, control, spec, train) in recipes.items():

        def add(mode, seed, base, limit):
            name = f'{mode}-{seed}-{variant}'
            request = deepcopy(base)
            request.update(
                model=spec.to_dict(),
                training=asdict(train),
                candidate='live',
                evaluation_split='calibration' if mode == 'screen' else 'report',
                score_training_cache=False,
                max_steps=limit,
                training_budget=timed if mode == 'time' else None
            )
            request['distributed']['seed'] = seed
            cells[name] = dict(
                mode=mode,
                seed=seed,
                variant=variant,
                family=family,
                control=control,
                request=request
            )

        add('screen', screen_seed, screen, config['screen_updates'])
        for seed in seeds:
            add('updates', seed, report, config['report_updates'])
            add('time', seed, report, None)
    protocol = dict(
        schema_version=1,
        code=code_identity(repository),
        cells=cells,
        report_seeds=seeds,
        training_budget=timed,
        authorized_campaign_seconds=authorized_seconds,
        training_launched=False,
        calibration_rule='Lowest negative matched CE delta per family with name as tie-break.',
        report_rule='Three paired seeds; negative upper 95% paired t interval in both modes to promote.'
    )
    # Normalize dataclass tuples through JSON so matching compares the exact serialized requests.
    protocol = json.loads(json.dumps(protocol, allow_nan=False))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_envelope(path, protocol)
    return protocol


def _campaign(path, repository):
    protocol = _read_envelope(path)
    if protocol['schema_version'] != 1 or protocol['code'] != code_identity(repository):
        raise ValueError('Campaign schema or code identity differs')
    return protocol


def _require_matched_hardware(records):
    hardware = [record['hardware'] for record in records.values()]
    if hardware and any(item != hardware[0] for item in hardware[1:]):
        raise ValueError('Campaign results use different frozen hardware fingerprints')


def _read_result(root, name, cell, code, *, verify_payloads=True):
    directory = Path(root) / name
    plan = _read(directory / 'plan.json')
    attempts = [directory / 'run', *sorted((directory / 'attempts').glob('*'))]
    completed, incomplete = [], []
    for attempt in attempts:
        if not attempt.is_dir():
            continue
        managed = (attempt / 'run').is_dir() or (attempt / 'worker0.log').is_file()
        run = attempt / 'run' if managed else attempt
        ledger_path = attempt / 'launcher.json'
        ledger = _read(ledger_path) if managed and ledger_path.is_file() else None
        if managed and (ledger is None or ledger['status'] != 'complete'):
            finished = False
        else:
            finished = (run / 'result.json').is_file() and (run / 'artifacts.json').is_file()
        if finished:
            completed.append((run, ledger))
        else:
            ranks, partial = [], []
            for path in sorted(run.glob('rank*.json')):
                try:
                    ranks.append(_read(path))
                except json.JSONDecodeError:
                    partial.append(path.name)
            incomplete.append(
                dict(
                    path=attempt.relative_to(directory).as_posix(),
                    rank_wall_max_seconds=max((row['wall_seconds'] for row in ranks), default=None),
                    rank_status=[row['status'] for row in ranks],
                    partial_rank_records=partial
                )
            )
    if len(completed) != 1:
        raise ValueError(f'Expected exactly one completed attempt for campaign cell: {name}')
    run, ledger = completed[0]
    manifest, manifest_sha = verify_run_artifacts(run, verify_payloads=verify_payloads)
    if ledger is not None and (
        ledger['plan_sha256'] != plan['plan_sha256'] or ledger['artifact_sha256'] != {
            'result.json': manifest['result.json'],
            'artifacts.json': manifest_sha
        }
    ):
        raise ValueError(f'Campaign launcher evidence differs from the result: {name}')
    result = _read(run / 'result.json')
    if (
        content_hash(plan['plan']) != plan['plan_sha256']
        or plan['plan']['request'] != cell['request'] or plan['plan']['code'] != code
        or result['plan_sha256'] != plan['plan_sha256'] or result['status'] != 'complete'
    ):
        raise ValueError(f'Campaign result is incomplete or does not match its cell: {name}')
    hardware = plan['plan']['hardware']
    if cell['request']['runtime']['device'] == 'cuda':
        require_h100(hardware)
    ranks = result['ranks']
    expected = cell['request']['world_size']
    if len(ranks) != expected or any(row['status'] != 'complete' for row in ranks):
        raise ValueError(f'Campaign result has incomplete rank records: {name}')
    split = cell['request']['evaluation_split']
    rank = ranks[0]
    scores = rank[f'{split}_metrics']
    if any(
        row[f'{split}_metrics'] != scores or row['applied_updates'] != rank['applied_updates']
        for row in ranks
    ):
        raise ValueError(f'Campaign ranks disagree on score or applied updates: {name}')
    if any(not math.isfinite(scores[k]) for k in ('val_loss', 'val_bpb')):
        raise ValueError(f'Campaign result has nonfinite scoring metrics: {name}')
    seconds = max(row['training_seconds'] for row in ranks)
    updates = rank['applied_updates']
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f'Campaign result has invalid training time: {name}')
    if cell['mode'] == 'time':
        if not 0 < seconds <= cell['request']['training_budget']['seconds'] or updates < 1:
            raise ValueError(f'Campaign result missed its training cap: {name}')
    elif updates != cell['request']['max_steps']:
        raise ValueError(f'Campaign result missed its update count: {name}')
    return dict(
        scores=scores,
        hardware=hardware,
        updates=updates,
        training_seconds=seconds,
        training_stop_reason=rank.get('training_stop_reason'),
        attempt=run.relative_to(directory).as_posix(),
        incomplete_attempts=incomplete,
        rank_wall_max_seconds=max(row['wall_seconds'] for row in ranks),
        rank_peak_memory=[
            dict(
                allocated=row.get('peak_allocated_bytes'), reserved=row.get('peak_reserved_bytes')
            ) for row in ranks
        ],
        plan_sha256=plan['plan_sha256'],
        result_sha256=manifest['result.json'],
        artifact_manifest_sha256=manifest_sha
    )


def _delta(candidate, baseline):
    keys = ('evaluated_tokens', 'evaluated_bytes')
    cand, control = candidate['scores'], baseline['scores']
    if any(cand[key] != control[key] for key in keys):
        raise ValueError('Matched campaign cells must score the same number of tokens and bytes')
    return cand['val_loss'] - control['val_loss']


def _selection(protocol, results, *, verify_payloads=True):
    cells = {name: cell for name, cell in protocol['cells'].items() if cell['mode'] == 'screen'}
    records = {
        name: _read_result(results, name, cell, protocol['code'], verify_payloads=verify_payloads)
        for name, cell in cells.items()
    }
    _require_matched_hardware(records)
    candidates = {}
    for name, cell in cells.items():
        if cell['control'] is not None:
            control = f"screen-{cell['seed']}-{cell['control']}"
            delta = _delta(records[name], records[control])
            candidates.setdefault(cell['family'], []).append((delta, cell['variant']))
    selected = {
        family: min(variants)[1]
        for family, variants in candidates.items() if min(variants)[0] < 0
    }
    return dict(campaign_sha256=content_hash(protocol), selected=selected, screening=records)


def select_campaign(path, results, output, *, repository):
    selection = _selection(_campaign(path, repository), results)
    _write_envelope(Path(output), selection)
    return selection


def _checked_selection(protocol, path, results, *, verify_payloads=True):
    saved = _read_envelope(path)
    if saved != _selection(protocol, results, verify_payloads=verify_payloads):
        raise ValueError('Frozen selection differs from the recorded calibration results')
    return saved


def _report_cells(protocol, selection):
    variants = set(selection['selected'].values())
    controls = {
        cell['control']
        for cell in protocol['cells'].values() if cell['variant'] in variants
    }
    return {
        name: cell
        for name, cell in protocol['cells'].items()
        if cell['mode'] != 'screen' and cell['variant'] in (variants | controls)
    }


def _cell_for_stage(protocol, name, selection, screening_results):
    cell = protocol['cells'][name]
    choice = None
    if cell['mode'] != 'screen':
        if selection is None or screening_results is None:
            raise ValueError(
                'Report cells require the frozen selection and its calibration records'
            )
        # The saved selection binds verified results and artifact inventories. Recheck the small
        # records here and rehash the checkpoint payloads when producing the final report.
        choice = _checked_selection(protocol, selection, screening_results, verify_payloads=False)
        if name not in _report_cells(protocol, choice):
            raise ValueError('Report cell is outside the frozen selection')
    return cell, choice


def freeze_campaign_cell(path, name, output, *, repository, selection=None, screening_results=None):
    protocol = _campaign(path, repository)
    cell, choice = _cell_for_stage(protocol, name, selection, screening_results)
    request = cell['request']
    if request['runtime']['device'] == 'cuda':
        hardware = runtime_identity('cuda', request['world_size'])
        require_h100(hardware)
        if cell['mode'] != 'screen':
            _require_matched_hardware(dict(choice['screening'], target={'hardware': hardware}))
    return freeze_plan(output, request, repository=repository)


def _scheduler_seconds(protocol, root, accounting):
    if accounting['campaign_sha256'] != content_hash(protocol):
        raise ValueError('Scheduler accounting belongs to a different campaign')
    charged = accounting['attempt_wall_seconds']
    overhead = accounting['other_wall_seconds']
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in [overhead, *charged.values()]
    ):
        raise ValueError('Scheduler accounting requires nonnegative finite wall seconds')
    seen = set()
    charged_floor = 0
    launcher_walls = []
    for name in protocol['cells']:
        folder = root / name
        if (folder / 'run').exists():
            raise ValueError(
                'Supervised campaigns require all attempts in the shared results directory'
            )
        for attempt in (folder / 'attempts').glob('*'):
            if not attempt.is_dir():
                continue
            key = f'{name}/{attempt.name}'
            seen.add(key)
            ledger = attempt / 'launcher.json'
            if key not in charged:
                raise ValueError(f'Missing scheduler wall for prior attempt: {key}')
            if ledger.is_file():
                receipt = _read(ledger)
                process_wall = receipt.get('process_wall_seconds', 0)
                if charged[key] < process_wall:
                    raise ValueError(f'Scheduler wall is below recorded process wall: {key}')
                launcher_walls.append(receipt.get('wall_seconds', process_wall))
                prior_budget = receipt.get('campaign_budget')
                if prior_budget is not None:
                    if prior_budget['campaign_sha256'] != accounting['campaign_sha256']:
                        raise ValueError(f'Launcher receipt belongs to a different campaign: {key}')
                    charged_floor = max(
                        charged_floor,
                        math.fsum(
                            [prior_budget['scheduler_wall_seconds_before_launch'], charged[key]]
                        )
                    )
    if seen != charged.keys():
        raise ValueError('Scheduler attempt identities differ from the shared campaign results')
    used = math.fsum([overhead, *charged.values()])
    if max(charged_floor, math.fsum(launcher_walls)) - used > 1e-9:
        raise ValueError('Scheduler accounting is below already recorded campaign wall')
    return used


@contextmanager
def _launch_lock(path):
    path.mkdir()
    try:
        yield
    finally:
        path.rmdir()


def launch_campaign_cell(
    path, name, root, attempt, scheduler_wall, *, repository, selection=None, start=False
):
    """Check cumulative scheduler charges and reserve one frozen attempt before dispatch."""
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', attempt) is None:
        raise ValueError('Use a simple attempt identifier')
    protocol = _campaign(path, repository)
    root = Path(root).resolve()
    cell, _ = _cell_for_stage(protocol, name, selection, root)
    folder = root / name
    plan_path = folder / 'plan.json'
    envelope = _read(plan_path)
    if envelope['plan']['request'] != cell['request'] or envelope['plan']['code'] != protocol['code'
                                                                                              ]:
        raise ValueError('Plan does not match the frozen campaign cell')
    cap = protocol['authorized_campaign_seconds']
    if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
        raise ValueError('Freeze an authorized campaign wall budget before dispatch')
    with _launch_lock(root / '.launch-lock') if start else nullcontext():
        accounting = _read(scheduler_wall)
        used = _scheduler_seconds(protocol, root, accounting)
        reservation = cell['request']['max_wall_seconds']
        if used + reservation > cap:
            raise ValueError('Remaining campaign wall budget cannot cover the next attempt ceiling')
        for ledger in (folder / 'attempts').glob('*/launcher.json'):
            if _read(ledger)['status'] == 'complete':
                raise ValueError(f'Campaign cell already has a completed attempt: {name}')
        result = launch_attempt(
            plan_path,
            folder / 'attempts' / attempt,
            repository=repository,
            start=start,
            campaign_budget=dict(
                campaign_sha256=accounting['campaign_sha256'],
                scheduler_wall_sha256=content_hash(accounting),
                scheduler_wall_seconds_before_launch=used,
                authorized_campaign_seconds=cap
            )
        )
    return result


def report_campaign(path, selection, screening_results, results, output, *, repository):
    protocol = _campaign(path, repository)
    choice = _checked_selection(protocol, selection, screening_results)
    cells = _report_cells(protocol, choice)
    records = {
        name: _read_result(results, name, cell, protocol['code'])
        for name, cell in cells.items()
    }
    _require_matched_hardware({**choice['screening'], **records})
    effects = {}
    for family, variant in choice['selected'].items():
        effects[family] = {}
        for mode in ('updates', 'time'):
            pairs = []
            for seed in protocol['report_seeds']:
                name = f'{mode}-{seed}-{variant}'
                control = f"{mode}-{seed}-{cells[name]['control']}"
                pairs.append(
                    dict(
                        seed=seed,
                        candidate=name,
                        baseline=control,
                        ce_delta=_delta(records[name], records[control])
                    )
                )
            deltas = [pair['ce_delta'] for pair in pairs]
            center = mean(deltas)
            half_width = T_CRITICAL * stdev(deltas) / math.sqrt(REPORT_SEEDS)
            effects[family][mode] = dict(
                pairs=pairs,
                mean_ce_delta=center,
                interval_95=[center - half_width, center + half_width]
            )
        effects[family]['promotion_rule_met'] = all(
            effects[family][mode]['interval_95'][1] < 0 for mode in ('updates', 'time')
        )
    result = dict(
        campaign_sha256=content_hash(protocol),
        selection_sha256=content_hash(choice),
        cells=records,
        effects=effects,
        unit='nats/token'
    )
    known_attempts = [*choice['screening'].values(), *records.values()]
    result['observed_rank_wall_seconds'] = math.fsum(
        seconds for record in known_attempts for seconds in (
            record['rank_wall_max_seconds'],
            *(attempt['rank_wall_max_seconds'] for attempt in record['incomplete_attempts'])
        ) if seconds is not None
    )
    result['incomplete_attempts_without_wall_time'] = sum(
        attempt['rank_wall_max_seconds'] is None for record in known_attempts
        for attempt in record['incomplete_attempts']
    )
    _write_envelope(Path(output), result)
    return result
