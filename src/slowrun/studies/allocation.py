"""Finite, calibration-only allocation proposals with empirical local cost fits.

These models interpolate a declared experiment grid. They do not certify runtime
bounds, reproduce published scaling coefficients, or execute suggested runs.
"""

from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path

import torch

from slowrun import build_gpt, specs as S
from slowrun.evaluation import ensemble_metrics
from slowrun.experiment import DataSpec
from .protocol import canonical_json, content_hash, training_from_dict

UNITS = dict(
    parameters='parameters',
    epochs='epochs',
    loss='nats/token',
    time='seconds',
    work='approximate_dense_FLOPs',
    lr='library_lr_multiplier',
    decay='library_peak_weight_decay'
)


def _number(value, name, *, positive=False):
    if (
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')


def _integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer in declared units')


def _sha(value):
    if (
        not isinstance(value, str) or len(value) != 64
        or any(c not in '0123456789abcdef' for c in value)
    ):
        raise ValueError('A full SHA-256 identity is required')


def parameter_count(spec):
    """Count each actual parameter once, with no parameter storage or RNG change."""
    with torch.random.fork_rng(devices=[]), torch.device('meta'):
        model = build_gpt(spec, backend='sdpa')
    return sum(parameter.numel() for parameter in model.parameters())


def dense_work(
    parameters,
    input_presentations,
    *,
    recurrent_passes=1,
    objective_forwards=1,
    teacher_flops=0,
    auxiliary_flops=0
):
    for value, name in (
        (parameters, 'parameters'), (input_presentations, 'input presentations'),
        (recurrent_passes, 'recurrent passes'), (objective_forwards, 'objective forwards')
    ):
        _integer(value, name)
    _number(teacher_flops, 'teacher FLOPs')
    _number(auxiliary_flops, 'auxiliary FLOPs')
    return 6 * parameters * input_presentations * recurrent_passes * objective_forwards + teacher_flops + auxiliary_flops


@dataclass(frozen=True)
class AllocationCell:
    cell_id: str
    rung_id: str
    parameters: int
    epochs: int
    lr_multiplier: float
    weight_decay: float
    seed: int
    phase: str
    input_presentations: int
    work_flops: float
    protocol_sha256: str
    recipe_sha256: str
    parameter_unit: str = 'parameters'
    time_unit: str = 'seconds'
    work_unit: str = 'approximate_dense_FLOPs'

    def validate(self):
        if (
            not self.cell_id or not self.rung_id or self.phase not in ('fitting', 'heldout')
            or self.parameter_unit != UNITS['parameters'] or self.time_unit != UNITS['time']
            or self.work_unit != UNITS['work'] or type(self.seed) is not int or self.seed < 0
        ):
            raise ValueError('Invalid cell IDs, phase, units or seed')
        for value, name in (
            (self.parameters, 'parameters'), (self.epochs, 'epochs'),
            (self.input_presentations, 'input presentations')
        ):
            _integer(value, name)
        _number(self.lr_multiplier, 'learning-rate multiplier', positive=True)
        _number(self.weight_decay, 'weight decay')
        _number(self.work_flops, 'FLOPs', positive=True)
        _sha(self.protocol_sha256)
        _sha(self.recipe_sha256)
        return self

    @classmethod
    def from_protocol(
        cls, cell_id, rung_id, protocol, datasets, *, phase, declared_parameters=None
    ):
        protocol.validate()
        p = protocol.to_dict()
        spec = S.from_dict(p['model'])
        training = training_from_dict(p['training'])
        data = DataSpec(**p['data'])
        # The generic proxy accepts explicit extra work; this convenience adapter
        # deliberately supports only work that the saved plain-CE example measures.
        if (
            training.objective.kind != 'ce' or training.objective.mir is not None
            or training.objective.distillation is not None
            or (spec.sparsity is not None and spec.sparsity.rate > 0) or training.meta.every
            or training.corruption is not None or training.attention_windows is not None
            or training.step_strategy is not None or data.transform_specs
            or p['runtime']['device'] != 'cpu' or p['runtime']['precision'] != 'fp32'
            or not isinstance(spec.topology, S.Sequential)
        ):
            raise ValueError(
                'Protocol adapter requires plain CPU FP32 CE without transforms/meta/recurrence'
            )
        count = parameter_count(spec)
        if declared_parameters is not None and declared_parameters != count:
            raise ValueError('Declared parameter count differs from the actual resolved model')
        if datasets['train'].identity() != p['splits']['train']:
            raise ValueError('Training source differs from the frozen protocol')
        loader = datasets['train'].batches(spec, data, training=True)
        presentations = sum(batch['tokens'].numel() for batch in loader.batches()) * training.epochs
        recipe = dict(
            model={
                k: v
                for k, v in p['model'].items() if k not in ('width', 'depth')
            },
            training={
                **p['training'], 'epochs': None,
                'optimizer': {
                    **p['training']['optimizer'], 'lr_multiplier': None,
                    'weight_decay': None
                }
            },
            data=p['data'],
            runtime=p['runtime'],
            hardware=p['hardware'],
            splits=p['splits'],
            byte_counts=p['byte_counts'],
            evaluation=p['evaluation'],
            provenance=p['provenance']
        )
        return cls(
            cell_id, rung_id, count, training.epochs, training.optimizer.lr_multiplier,
            training.optimizer.weight_decay, p['seed'], phase, presentations,
            dense_work(count, presentations), protocol.sha256, content_hash(recipe)
        ).validate()


@dataclass(frozen=True)
class CalibrationObservation:
    cell: AllocationCell
    calibration_ce: float
    wall_seconds: float
    split_sha256: str
    cache_sha256: str
    split_role: str = 'calibration'

    @classmethod
    def from_cache(cls, cell, cache, *, wall_seconds):
        if cache.metadata['role'] != 'calibration':
            raise ValueError('Only calibration caches can become allocation observations')
        loss = ensemble_metrics([cache], [1])['val_loss']
        return cls(cell, loss, wall_seconds, content_hash(cache.metadata['split']),
                   cache.sha256).validate()

    def validate(self):
        if self.split_role != 'calibration':
            raise ValueError('Report observations are forbidden')
        self.cell.validate()
        _number(self.calibration_ce, 'calibration CE')
        _number(self.wall_seconds, 'complete wall seconds', positive=True)
        _sha(self.split_sha256)
        _sha(self.cache_sha256)
        return self


def _observations(observations):
    if not observations:
        raise ValueError('Fitting needs calibration observations')
    # Roles are checked before reading any loss/cost fields.
    if any(o.split_role != 'calibration' or o.cell.phase != 'fitting' for o in observations):
        raise ValueError('Fitting accepts fitting-rung calibration observations only')
    for observation in observations:
        observation.validate()
    if (
        len({o.cell.cell_id
             for o in observations}) != len(observations)
        or len({o.cell.recipe_sha256
                for o in observations}) != 1 or len({o.split_sha256
                                                     for o in observations}) != 1
    ):
        raise ValueError('Duplicate cells or incompatible recipe/hardware/split contracts')


def _regress(x, y):
    # x: [observations, features]; y: [observations] or [observations, outputs].
    # Least squares contracts features with coefficients, leaving observation residuals.
    x = torch.tensor(x, dtype=torch.float64)
    y = torch.tensor(y, dtype=torch.float64)
    if x.size(0) <= x.size(1) or int(torch.linalg.matrix_rank(x)) != x.size(1):
        raise ValueError('Insufficient independent fit data or rank')
    coefficients = torch.linalg.lstsq(x, y, driver='gelsd').solution
    if not torch.isfinite(coefficients).all():
        raise ValueError('Nonfinite fit coefficients')
    residual = x @ coefficients - y
    return coefficients, dict(mae=float(residual.abs().mean()), max_abs=float(residual.abs().max()))


def _rectangle(points):
    ns = sorted({p[0] for p in points})
    rs = sorted({p[1] for p in points})
    if len(ns) < 2 or len(rs) < 2 or set(points) != set(product(ns, rs)):
        raise ValueError(
            'Local fitting needs a complete size/epoch rectangle with at least four rungs'
        )
    return dict(parameters=[ns[0], ns[-1]], epochs=[rs[0], rs[-1]])


def _inside(value, bounds, name):
    _number(value, name, positive=True)
    if not bounds[0] <= value <= bounds[1]:
        raise ValueError(f'{name} outside fitted range; extrapolation forbidden')


@dataclass(frozen=True)
class AllocationRecord:
    """Detached canonical JSON; persistence detects edits and uses exclusive files."""
    _json: str

    @classmethod
    def create(cls, value):
        if value.get('schema_version') != 1 or value.get('units') != UNITS:
            raise ValueError('Unknown allocation record schema/units')
        return cls(canonical_json(value))

    def to_dict(self):
        return json.loads(self._json)

    @property
    def sha256(self):
        return content_hash(self.to_dict())

    def save(self, path):
        with Path(path).open('x', encoding='utf-8') as file:
            json.dump(
                dict(record=self.to_dict(), sha256=self.sha256), file, indent=2, allow_nan=False
            )

    @classmethod
    def load(cls, path):
        envelope = json.loads(Path(path).read_text(encoding='utf-8'))
        result = cls.create(envelope['record'])
        if result.sha256 != envelope['sha256']:
            raise ValueError('Frozen allocation record changed')
        return result


def fit_transfer(observations, *, lr_grid, decay_grid, decay_scale=0.1):
    _observations(observations)
    _number(decay_scale, 'decay scale', positive=True)
    for value in lr_grid:
        _number(value, 'LR grid', positive=True)
    for value in decay_grid:
        _number(value, 'decay grid')
    if len(set(lr_grid)) < 2 or len(set(decay_grid)) < 2:
        raise ValueError('Joint tuning requires at least two LR and decay values')
    groups = {}
    for o in observations:
        groups.setdefault((o.cell.parameters, o.cell.epochs), []).append(o)
    bounds = _rectangle(groups)
    winners = []
    grid = set(product(lr_grid, decay_grid))
    for group in groups.values():
        if {(o.cell.lr_multiplier, o.cell.weight_decay) for o in group} != grid:
            raise ValueError('Each fitting rung needs the complete joint LR/decay grid')
        winners.append(min(group, key=lambda o: (o.calibration_ce, o.cell.cell_id)))
    winners.sort(key=lambda o: (o.cell.parameters, o.cell.epochs))
    n0, r0 = bounds['parameters'][0], bounds['epochs'][0]
    x = [[1, math.log(o.cell.parameters / n0), math.log(o.cell.epochs / r0)] for o in winners]
    y = [
        [math.log(o.cell.lr_multiplier),
         math.log1p(o.cell.weight_decay / decay_scale)] for o in winners
    ]
    coefficients, errors = _regress(x, y)
    return AllocationRecord.create(
        dict(
            schema_version=1,
            units=UNITS,
            kind='local_hyperparameter_transfer',
            coefficients=coefficients.T.tolist(),
            reference_parameters=n0,
            reference_epochs=r0,
            bounds=bounds,
            lr_grid=sorted(set(lr_grid)),
            decay_grid=sorted(set(decay_grid)),
            decay_scale=decay_scale,
            winner_cell_ids=[o.cell.cell_id for o in winners],
            errors=errors,
            recipe_sha256=winners[0].cell.recipe_sha256,
            split_sha256=winners[0].split_sha256,
            observation_sha256=content_hash([asdict(o) for o in observations])
        )
    )


def predict_hyperparameters(fit, parameters, epochs):
    p = fit.to_dict()
    if p['kind'] != 'local_hyperparameter_transfer':
        raise ValueError('Expected a transfer fit')
    _integer(parameters, 'parameters')
    _integer(epochs, 'epochs')
    _inside(parameters, p['bounds']['parameters'], 'parameters')
    _inside(epochs, p['bounds']['epochs'], 'epochs')
    x = [
        1,
        math.log(parameters / p['reference_parameters']),
        math.log(epochs / p['reference_epochs'])
    ]
    predictions = [sum(a * b for a, b in zip(row, x)) for row in p['coefficients']]
    lr = math.exp(predictions[0])
    decay = math.expm1(predictions[1]) * p['decay_scale']
    # Floating point regression of a boundary optimum may miss by a few ulps.
    for value, grid, name in ((lr, p['lr_grid'], 'LR'), (decay, p['decay_grid'], 'decay')):
        if value < grid[0] - 1e-12 or value > grid[-1] + 1e-12:
            raise ValueError(f'{name} prescription outside tuned grid')
    lr = max(p['lr_grid'][0], min(p['lr_grid'][-1], lr))
    decay = max(p['decay_grid'][0], min(p['decay_grid'][-1], decay))
    pair = min(
        product(p['lr_grid'], p['decay_grid']),
        key=lambda pair: (
            (math.log(pair[0]) - predictions[0]) ** 2 +
            (math.log1p(pair[1] / p['decay_scale']) - predictions[1]) ** 2, pair
        )
    )
    return dict(
        lr_multiplier=pair[0],
        weight_decay=pair[1],
        continuous_lr_multiplier=lr,
        continuous_weight_decay=decay
    )


def fit_runtime(observations):
    # Fit [intercept, normalized work] using only nonnegative coefficient candidates.
    _observations(observations)
    work = [o.cell.work_flops for o in observations]
    scale = min(work)
    x = torch.tensor([[1, w / scale] for w in work], dtype=torch.float64)
    y = torch.tensor([o.wall_seconds for o in observations], dtype=torch.float64)
    if len(observations) < 3 or int(torch.linalg.matrix_rank(x)) != 2:
        raise ValueError(
            'Runtime fit needs independent work levels and at least three observations'
        )
    candidates = []
    for mask in ((0, ), (1, ), (0, 1)):
        coefficients = torch.zeros(2, dtype=torch.float64)
        coefficients[list(mask)] = torch.linalg.lstsq(x[:, list(mask)], y, driver='gelsd').solution
        if torch.all(coefficients >= 0):
            candidates.append((float(((x @ coefficients - y) ** 2).sum()), mask, coefficients))
    if not candidates:
        raise ValueError('No nonnegative runtime fit')
    _, _, coefficients = min(candidates, key=lambda c: (c[0], c[1]))
    residual = (x @ coefficients - y).abs()
    return AllocationRecord.create(
        dict(
            schema_version=1,
            units=UNITS,
            kind='local_runtime',
            coefficients=coefficients.tolist(),
            reference_flops=scale,
            work_range=[min(work), max(work)],
            errors=dict(mae=float(residual.mean()), max_abs=float(residual.max())),
            recipe_sha256=observations[0].cell.recipe_sha256,
            observation_sha256=content_hash([asdict(o) for o in observations])
        )
    )


def predict_runtime(fit, cell):
    cell.validate()
    p = fit.to_dict()
    if p['kind'] != 'local_runtime' or p['recipe_sha256'] != cell.recipe_sha256:
        raise ValueError('Runtime model or recipe/hardware contract differs')
    _inside(cell.work_flops, p['work_range'], 'work FLOPs')
    for coefficient in p['coefficients']:
        _number(coefficient, 'runtime coefficient')
    for value in p['errors'].values():
        _number(value, 'runtime residual error')
    point = p['coefficients'][0] + p['coefficients'][1] * cell.work_flops / p['reference_flops']
    return dict(
        seconds=point,
        empirical_reserve_seconds=p['errors']['max_abs'],
        reserved_seconds=point + p['errors']['max_abs'],
        certified_bound=False
    )


@dataclass(frozen=True)
class CalibrationScore:
    parameters: int
    epochs: int
    members: int
    calibration_ce: float
    recipe_sha256: str
    split_sha256: str
    phase: str = 'fitting'
    split_role: str = 'calibration'


def fit_loss(scores):
    if not scores or any(s.phase != 'fitting' or s.split_role != 'calibration' for s in scores):
        raise ValueError('Loss fitting accepts fitting-rung calibration scores only')
    for s in scores:
        for value, name in (
            (s.parameters, 'parameters'), (s.epochs, 'epochs'), (s.members, 'members')
        ):
            _integer(value, name)
        _number(s.calibration_ce, 'CE')
        _sha(s.recipe_sha256)
        _sha(s.split_sha256)
    if len({s.recipe_sha256 for s in scores}) != 1 or len({s.split_sha256 for s in scores}) != 1:
        raise ValueError('Loss scores have incompatible contracts')
    bounds = _rectangle({(s.parameters, s.epochs) for s in scores})
    ms = sorted({s.members for s in scores})
    keys = {(s.parameters, s.epochs, s.members) for s in scores}
    if (
        len(ms) < 2 or len(keys) != len(scores) or keys != set(
            product(sorted({s.parameters
                            for s in scores}), sorted({s.epochs
                                                       for s in scores}), ms)
        )
    ):
        raise ValueError('Loss fit needs a complete size/epoch/member grid')
    n0, r0 = bounds['parameters'][0], bounds['epochs'][0]
    x = [
        [1, math.log(s.parameters / n0),
         math.log(s.epochs / r0), 1 - 1 / s.members] for s in scores
    ]
    coefficients, errors = _regress(x, [s.calibration_ce for s in scores])
    return AllocationRecord.create(
        dict(
            schema_version=1,
            units=UNITS,
            kind='local_calibration_loss',
            coefficients=coefficients.tolist(),
            reference_parameters=n0,
            reference_epochs=r0,
            bounds={
                **bounds, 'members': [ms[0], ms[-1]]
            },
            errors=errors,
            recipe_sha256=scores[0].recipe_sha256,
            split_sha256=scores[0].split_sha256,
            observation_sha256=content_hash([asdict(s) for s in scores])
        )
    )


def predict_loss(fit, parameters, epochs, members):
    p = fit.to_dict()
    if p['kind'] != 'local_calibration_loss':
        raise ValueError('Expected local loss fit')
    for value, name in ((parameters, 'parameters'), (epochs, 'epochs'), (members, 'members')):
        _integer(value, name)
        _inside(value, p['bounds'][name], name)
    for value in p['errors'].values():
        _number(value, 'loss residual error')
    x = [
        1,
        math.log(parameters / p['reference_parameters']),
        math.log(epochs / p['reference_epochs']), 1 - 1 / members
    ]
    value = sum(a * b for a, b in zip(x, p['coefficients']))
    _number(value, 'predicted CE')
    return dict(ce=value, empirical_max_abs_error=p['errors']['max_abs'], certified_bound=False)


@dataclass(frozen=True)
class CostComponents:
    inference_seconds: float
    selection_seconds: float
    serialization_seconds: float
    communication_seconds: float
    teacher_seconds: float

    def total(self):
        for key, value in asdict(self).items():
            _number(value, key)
        return sum(asdict(self).values())


def suggest_allocation(
    cells, member_counts, transfer, runtime, loss, *, production_seconds, extras
):
    """Enumerate all cells/pairs, returning a proposal, never an executed result."""
    _number(production_seconds, 'production ceiling', positive=True)
    if not cells or not member_counts:
        raise ValueError('Finite nonempty candidate grid is required')
    for count in member_counts:
        _integer(count, 'members')
    if (
        len({c.cell_id
             for c in cells}) != len(cells) or len(set(member_counts)) != len(member_counts)
    ):
        raise ValueError('Duplicate candidate declarations')
    if set(extras) != {(c.cell_id, m) for c in cells for m in member_counts}:
        raise ValueError('Explicit cost contributions are required for every candidate')
    if len({fit.to_dict()['recipe_sha256'] for fit in (transfer, runtime, loss)}) != 1:
        raise ValueError('Fit recipe contracts differ')
    if transfer.to_dict()['split_sha256'] != loss.to_dict()['split_sha256']:
        raise ValueError('Fit calibration splits differ')

    # Enumerate every declared option before choosing by predicted CE/cost; no run is launched.
    ledger = []
    for cell, members in product(cells, member_counts):
        cell.validate()
        if cell.recipe_sha256 != transfer.to_dict()['recipe_sha256']:
            raise ValueError('Candidate recipe/hardware differs from fitted models')
        row = dict(
            candidate_id=f'{cell.cell_id}/M{members}',
            cell_id=cell.cell_id,
            members=members,
            status='pruned',
            predicted=None,
            measured=None
        )
        extra = extras[(cell.cell_id, members)]
        extra_total = extra.total()
        try:
            hp = predict_hyperparameters(transfer, cell.parameters, cell.epochs)
            if (cell.lr_multiplier, cell.weight_decay) != (hp['lr_multiplier'], hp['weight_decay']):
                row['reason'] = 'not the transferred joint LR/decay pair'
                ledger.append(row)
                continue
            time = predict_runtime(runtime, cell)
            quality = predict_loss(loss, cell.parameters, cell.epochs, members)
            seconds = members * time['reserved_seconds'] + extra_total
            row['predicted'] = dict(
                total_seconds=seconds, training=time, extras=asdict(extra), **quality
            )
            if seconds > production_seconds:
                row['reason'] = 'predicted reserved cost exceeds production ceiling'
            else:
                row.update(status='feasible', reason=None)
        except ValueError as error:
            row['reason'] = str(error)
        ledger.append(row)
    feasible = [row for row in ledger if row['status'] == 'feasible']
    selected = min(
        feasible,
        key=lambda row:
        (row['predicted']['ce'], row['predicted']['total_seconds'], row['candidate_id'])
    ) if feasible else None
    return AllocationRecord.create(
        dict(
            schema_version=1,
            units=UNITS,
            kind='suggested_allocation',
            status='suggested' if selected else 'no_feasible_allocation',
            selected=selected,
            ledger=ledger,
            production_seconds=production_seconds,
            certified_bound=False,
            fit_sha256=dict(transfer=transfer.sha256, runtime=runtime.sha256, loss=loss.sha256)
        )
    )
