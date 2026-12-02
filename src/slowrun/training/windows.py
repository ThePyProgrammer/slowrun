"""Planned-update attention windows, scoped to training and eager execution."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json

from slowrun.models.validation import layer_specs, window_size


@dataclass(frozen=True)
class WindowStage:
    start_update: int
    short_window: int
    long_window: int

    def validate(self):
        if type(self.start_update) is not int or self.start_update < 0:
            raise ValueError('Stage start_update must be a nonnegative integer')
        if (
            type(self.short_window) is not int or type(self.long_window) is not int
            or not 1 <= self.short_window <= self.long_window
        ):
            raise ValueError('Stage bounds require positive integer short_window <= long_window')


@dataclass(frozen=True)
class AttentionWindowSchedule:
    stages: tuple[WindowStage, ...]
    last_full: bool = True

    def __post_init__(self):
        object.__setattr__(
            self, 'stages',
            tuple(
                WindowStage(**stage) if isinstance(stage, dict) else stage for stage in self.stages
            )
        )

    def validate(self, *, context_length=None, total_steps=None):
        if not self.stages or type(self.last_full) is not bool:
            raise ValueError('Declare nonempty window stages and explicit last_full bool')
        for stage in self.stages:
            if not isinstance(stage, WindowStage):
                raise ValueError('Stages must be WindowStage records')
            stage.validate()
        starts = [stage.start_update for stage in self.stages]
        if starts[0] != 0 or any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError('Window stages must start at zero and increase strictly')
        if context_length is not None:
            if type(context_length) is not int or context_length < 1:
                raise ValueError('Context length must be a positive integer')
            if any(stage.long_window > context_length for stage in self.stages):
                raise ValueError('Scheduled windows cannot exceed configured context length')
        if total_steps is not None:
            if type(total_steps) is not int or total_steps < 1 or starts[-1] >= total_steps:
                raise ValueError(
                    'Window stage boundaries must lie inside the original planned horizon'
                )
        return self

    @property
    def sha256(self):
        self.validate()
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()


def validate_window_runtime(schedule, model_spec, runtime, *, total_steps=None):
    if schedule is None:
        return
    schedule.validate(context_length=model_spec.context_length, total_steps=total_steps)
    if runtime.compile:
        raise ValueError(
            'Attention-window schedules require eager execution; compiled stage costs are pending validation'
        )


def resolve_attention_windows(model, schedule, *, step, total_steps):
    schedule.validate(context_length=model.spec.context_length, total_steps=total_steps)
    if type(step) is not int or not 0 <= step < total_steps:
        raise ValueError('Window schedule step must be inside the original planned horizon')

    # Select a stage on planned updates, then expand short/long choices to physical layers.
    index = max(i for i, stage in enumerate(schedule.stages) if stage.start_update <= step)
    stage = schedule.stages[index]
    windows = []
    for i, block in enumerate(layer_specs(model.spec)):
        _, long = window_size(block.attention, i, model.spec.depth, model.spec.context_length)
        value = stage.long_window if long else stage.short_window
        if schedule.last_full and i == model.spec.depth - 1:
            value = model.spec.context_length
        windows.append(value)
    return dict(
        schedule_sha256=schedule.sha256,
        stage_index=index,
        start_update=stage.start_update,
        attempted_update=step + 1,
        planned_updates=total_steps,
        short_window=stage.short_window,
        long_window=stage.long_window,
        last_full=schedule.last_full,
        per_layer=windows,
        evaluation_per_layer=[block.attention.window for block in model.blocks],
        convention='previous-key distance; W permits at most W+1 keys including self',
        execution='eager',
        compiled_stage_cost='pending_not_executed'
    )


@contextmanager
def temporary_attention_windows(model, windows):
    """Restore nested training-only overrides, including on backward exceptions."""
    if (
        len(windows) != len(model.blocks)
        or any(type(w) is not int or not 1 <= w <= model.spec.context_length for w in windows)
    ):
        raise ValueError('Supply one positive in-context window per physical layer')
    modules = [block.attention for block in model.blocks]
    previous = [module.training_window for module in modules]
    try:
        for module, value in zip(modules, windows):
            module.training_window = value
        yield
    finally:
        for module, value in zip(modules, previous):
            module.training_window = value
