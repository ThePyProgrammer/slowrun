"""Training choices are independent of model architecture and hardware."""

from dataclasses import dataclass, field
import math

from .windows import AttentionWindowSchedule


@dataclass(frozen=True)
class CorruptionSpec:
    """Single-pass input noise over an explicitly declared tokenizer vocabulary."""

    vocab_size: int
    protected_ids: tuple[int, ...]
    rate: float = 0.05
    kind: str = "replace"
    mask_token_id: int | None = None
    seed: int = 42

    def __post_init__(self):
        object.__setattr__(self, "protected_ids", tuple(self.protected_ids))

    def validate(self, *, model_vocab_size=None):
        if type(self.vocab_size) is not int or self.vocab_size < 1:
            raise ValueError("Corruption vocab_size must be the positive real tokenizer vocabulary size")
        if model_vocab_size is not None and self.vocab_size != model_vocab_size:
            raise ValueError("Corruption vocabulary must equal the model's logical vocabulary, not its padded head")
        if type(self.rate) not in (int, float) or not math.isfinite(self.rate) or not 0 <= self.rate <= 1:
            raise ValueError("Corruption rate must be finite and in [0, 1]")
        if self.kind not in ("replace", "mask"):
            raise ValueError("Corruption kind must be replace or mask")
        if (any(type(i) is not int or not 0 <= i < self.vocab_size for i in self.protected_ids)
                or len(set(self.protected_ids)) != len(self.protected_ids)):
            raise ValueError("Protected IDs must be unique real tokenizer IDs")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Corruption seed must be a nonnegative 63-bit integer")
        if self.mask_token_id is not None and (type(self.mask_token_id) is not int or
                self.mask_token_id not in self.protected_ids):
            raise ValueError("Mask token must be an existing declared protected tokenizer ID")
        if self.kind == "mask" and self.mask_token_id is None:
            raise ValueError("Mask corruption requires an existing mask_token_id")
        if self.kind == "replace" and len(self.protected_ids) == self.vocab_size:
            raise ValueError("Random replacement needs at least one non-special tokenizer ID")
        return self


@dataclass(frozen=True)
class MIRSpec:
    """Clean CE plus weight * masked-context CE; explicitly registered mask ID."""

    vocab_size: int
    mask_token_id: int
    protected_ids: tuple[int, ...]
    weight: float = 0.4
    min_rate: float = 0.0
    max_rate: float = 0.5
    seed: int = 42

    def __post_init__(self):
        object.__setattr__(self, "protected_ids", tuple(self.protected_ids))

    def masking_spec(self):
        return CorruptionSpec(self.vocab_size, self.protected_ids, rate=1, kind="mask",
                              mask_token_id=self.mask_token_id, seed=self.seed)

    def validate(self, *, model_vocab_size=None):
        self.masking_spec().validate(model_vocab_size=model_vocab_size)
        if type(self.weight) not in (int, float) or not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("MIR weight must be finite and nonnegative")
        if (any(type(p) not in (int, float) or not math.isfinite(p) for p in (self.min_rate, self.max_rate))
                or not 0 <= self.min_rate <= self.max_rate <= 1):
            raise ValueError("MIR rates require finite 0 <= min_rate <= max_rate <= 1")
        return self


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
    mir: MIRSpec | None = None

    def __post_init__(self):
        if isinstance(self.mir, dict):
            object.__setattr__(self, "mir", MIRSpec(**self.mir))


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
    corruption: CorruptionSpec | None = None
    attention_windows: AttentionWindowSchedule | None = None

    def validate(self):
        if self.attention_windows is not None:
            if not isinstance(self.attention_windows,AttentionWindowSchedule):
                raise ValueError('attention_windows must be an AttentionWindowSchedule or None')
            self.attention_windows.validate()
            if self.objective.backend != 'torch':
                raise ValueError('Attention-window schedules support only eager Torch objectives')
        if self.objective.mir is not None:
            if not isinstance(self.objective.mir, MIRSpec):
                raise ValueError("objective.mir must be an MIRSpec or None")
            self.objective.mir.validate()
            if self.objective.kind != "ce" or self.objective.backend != "torch":
                raise ValueError("MIR supports only the Torch CE objective")
            if self.corruption is not None or self.meta.every:
                raise ValueError("MIR cannot combine with single-pass corruption or meta-gradient training")
        if self.corruption is not None:
            if not isinstance(self.corruption, CorruptionSpec):
                raise ValueError("corruption must be a CorruptionSpec or None")
            self.corruption.validate()
            if self.objective.backend != "torch":
                raise ValueError("Input corruption supports only the Torch objective backend; no FP8 fallback")
        if self.epochs < 1 or self.accumulation_steps < 1 or self.ema_every < 0:
            raise ValueError("Epochs/accumulation must be positive and EMA frequency nonnegative")
        if not 0 < self.ema_decay_per_epoch < 1 or not 0 <= self.recurrence_transition_fraction <= 1:
            raise ValueError("Invalid EMA decay or recurrence transition fraction")
        if self.meta.every < 0 or self.meta.distance < 0 or self.meta.scope not in ("mlp", "all"):
            raise ValueError("Invalid meta-gradient configuration")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("Gradient clipping must be positive")
        return self
