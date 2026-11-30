"""Training choices are independent of model architecture and hardware."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OptimizerSpec:
    matrix_lr: float = 0.04
    embedding_lr: float = 0.15
    readout_lr: float = 0.001
    scalar_lr: float = 0.25
    lr_multiplier: float = 1.0
    weight_decay: float = 0.8
    row_equilibrate: bool = False
    # The source IHA LR is independent of the global LR multiplier.
    head_mix_lr: float = 0.02


@dataclass(frozen=True)
class ObjectiveSpec:
    kind: str = "ce"
    predict: int = 3
    weights: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    alignment: str = "upstream_flat"
    anneal_fraction: float = 0.66
    backend: str = "torch"


@dataclass(frozen=True)
class ScheduleSpec:
    warmup_ratio: float = 0.0
    warmdown_ratio: float = 0.5
    final_fraction: float = 0.0
    weight_decay_schedule: bool = False
    wd_phase1_epoch: float = 2.0
    wd_phase2_epoch: float = 8.0
    wd_mid: float = 0.1
    wd_end: float = 0.93
    swa_last_epochs: int = 0


@dataclass(frozen=True)
class MetaGradientSpec:
    every: int = 0
    distance: float = 0.5
    scope: str = "mlp"


@dataclass(frozen=True)
class TrainingSpec:
    epochs: int = 16
    accumulation_steps: int = 1
    optimizer: OptimizerSpec = field(default_factory=OptimizerSpec)
    objective: ObjectiveSpec = field(default_factory=ObjectiveSpec)
    schedule: ScheduleSpec = field(default_factory=ScheduleSpec)
    meta: MetaGradientSpec = field(default_factory=MetaGradientSpec)
    ema_every: int = 0
    ema_decay_per_epoch: float = 0.15
    recurrence_transition_fraction: float = 0.3
    grad_clip: float | None = None

    def validate(self):
        if self.epochs < 1 or self.accumulation_steps < 1 or self.ema_every < 0:
            raise ValueError("Epochs/accumulation must be positive and EMA frequency nonnegative")
        if not 0 < self.ema_decay_per_epoch < 1 or not 0 <= self.recurrence_transition_fraction <= 1:
            raise ValueError("Invalid EMA decay or recurrence transition fraction")
        if self.meta.every < 0 or self.meta.distance < 0 or self.meta.scope not in ("mlp", "all"):
            raise ValueError("Invalid meta-gradient configuration")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("Gradient clipping must be positive")
        return self
