"""Training choices are independent of model architecture and hardware."""

from dataclasses import dataclass, field
import math

from .windows import AttentionWindowSchedule
from .teacher import TeacherArtifact, require_sha
from .entropy_cache import EntropyCacheArtifact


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
            raise ValueError(
                "Corruption vocab_size must be the positive real tokenizer vocabulary size"
            )
        if model_vocab_size is not None and self.vocab_size != model_vocab_size:
            raise ValueError(
                "Corruption vocabulary must equal the model's logical vocabulary, not its padded head"
            )
        if (
            type(self.rate) not in (int, float) or not math.isfinite(self.rate)
            or not 0 <= self.rate <= 1
        ):
            raise ValueError("Corruption rate must be finite and in [0, 1]")
        if self.kind not in ("replace", "mask"):
            raise ValueError("Corruption kind must be replace or mask")
        if (
            any(type(i) is not int or not 0 <= i < self.vocab_size for i in self.protected_ids)
            or len(set(self.protected_ids)) != len(self.protected_ids)
        ):
            raise ValueError("Protected IDs must be unique real tokenizer IDs")
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 63:
            raise ValueError("Corruption seed must be a nonnegative 63-bit integer")
        if (
            self.mask_token_id is not None and
            (type(self.mask_token_id) is not int or self.mask_token_id not in self.protected_ids)
        ):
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
        return CorruptionSpec(
            self.vocab_size,
            self.protected_ids,
            rate=1,
            kind="mask",
            mask_token_id=self.mask_token_id,
            seed=self.seed
        )

    def validate(self, *, model_vocab_size=None):
        self.masking_spec().validate(model_vocab_size=model_vocab_size)
        if (
            type(self.weight) not in (int, float) or not math.isfinite(self.weight)
            or self.weight < 0
        ):
            raise ValueError("MIR weight must be finite and nonnegative")
        if (
            any(
                type(p) not in (int, float) or not math.isfinite(p)
                for p in (self.min_rate, self.max_rate)
            ) or not 0 <= self.min_rate <= self.max_rate <= 1
        ):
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
class TokenNoiseSpec:
    """Early additive sparse token-space noise; sigma is a coefficient scale."""

    mode: str = 'both'
    sigma: float = 0.4
    k: int = 8
    until_update: int = 0
    seed: int = 1729
    protected_ids: tuple[int, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'protected_ids', tuple(self.protected_ids))

    def validate(self, *, vocab_size=None, total_steps=None):
        if (
            self.mode not in ('none', 'teacher', 'student', 'both')
            or type(self.sigma) not in (int, float) or not math.isfinite(self.sigma)
            or self.sigma < 0 or type(self.k) is not int or self.k < 1
            or type(self.until_update) is not int or self.until_update < 0
            or type(self.seed) is not int or not 0 <= self.seed < 2 ** 63
        ):
            raise ValueError('Invalid token-noise side, sigma, k, transition or seed')
        if (
            any(type(i) is not int or i < 0 for i in self.protected_ids)
            or len(set(self.protected_ids)) != len(self.protected_ids)
        ):
            raise ValueError('Token-noise protected IDs must be unique nonnegative integers')
        if (
            vocab_size is not None and (
                any(i >= vocab_size
                    for i in self.protected_ids) or len(self.protected_ids) >= vocab_size
            )
        ):
            raise ValueError(
                'Token noise needs real protected IDs and at least one unprotected vocabulary ID'
            )
        if (
            total_steps is not None and
            (type(total_steps) is not int or total_steps < 1 or self.until_update >= total_steps)
        ):
            raise ValueError(
                'Token-noise transition must leave a clean stage inside the original planned horizon'
            )
        return self

    def active(self, side, step):
        return self.sigma > 0 and self.mode in (side, 'both') and 0 <= step < self.until_update


@dataclass(frozen=True)
class DistillationSpec:
    alpha: float = 0.5
    temperature: float = 1.0
    temperature_squared: bool = True
    anneal: str = 'constant'
    teacher: TeacherArtifact | None = None
    tokenizer_sha256: str = ''
    training_cache_sha256: str = ''
    perturbation: TokenNoiseSpec | None = None

    def __post_init__(self):
        if isinstance(self.teacher, dict):
            object.__setattr__(self, 'teacher', TeacherArtifact(**self.teacher))
        if isinstance(self.perturbation, dict):
            object.__setattr__(self, 'perturbation', TokenNoiseSpec(**self.perturbation))

    def validate(self):
        if (
            type(self.alpha) not in (int, float) or not math.isfinite(self.alpha)
            or not 0 <= self.alpha <= 1 or type(self.temperature) not in (int, float)
            or not math.isfinite(self.temperature) or self.temperature <= 0
            or type(self.temperature_squared) is not bool
            or self.anneal not in ('constant', 'linear')
        ):
            raise ValueError('Invalid distillation alpha, temperature or annealing convention')
        if self.perturbation is not None:
            if not isinstance(self.perturbation, TokenNoiseSpec):
                raise ValueError('Invalid token-noise config')
            self.perturbation.validate()
            if self.alpha == 0 and self.perturbation.sigma > 0 and self.perturbation.mode != 'none':
                raise ValueError('Positive token noise requires a positive base distillation alpha')
        if self.teacher is not None:
            if not isinstance(self.teacher, TeacherArtifact):
                raise ValueError('Teacher must be a TeacherArtifact')
            self.teacher.validate()
        if self.alpha > 0:
            if self.teacher is None:
                raise ValueError(
                    'Positive distillation requires a verified same-corpus teacher artifact'
                )
            require_sha(self.tokenizer_sha256)
            require_sha(self.training_cache_sha256)
            if (
                self.tokenizer_sha256 != self.teacher.tokenizer_sha256
                or self.training_cache_sha256 != self.teacher.training_cache_sha256
            ):
                raise ValueError('Student tokenizer/cache declarations differ from teacher')
        return self

    def effective_alpha(self, step, total_steps):
        self.validate()
        if type(step) is not int or type(total_steps) is not int or not 0 <= step < total_steps:
            raise ValueError('Distillation index must be inside original planned horizon')
        return self.alpha * (
            1 - step / (total_steps - 1)
        ) if self.anneal == 'linear' and total_steps > 1 else self.alpha


@dataclass(frozen=True)
class ObjectiveSpec:
    kind: str = "ce"
    predict: int = 3
    weights: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    alignment: str = "upstream_flat"
    anneal_fraction: float = 0.66
    backend: str = "torch"
    mir: MIRSpec | None = None
    distillation: DistillationSpec | None = None

    def __post_init__(self):
        if isinstance(self.distillation, dict):
            object.__setattr__(self, 'distillation', DistillationSpec(**self.distillation))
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
class EntropyDropoutSpec:
    mode: str = 'targeted'
    max_rate: float = 0.5
    fraction: float = 0.5
    midpoint: float = 0.5
    sharpness: float = 12.0
    seed: int = 1729
    protected_ids: tuple[int, ...] = ()
    cache: EntropyCacheArtifact | None = None

    def __post_init__(self):
        object.__setattr__(self, 'protected_ids', tuple(self.protected_ids))
        if isinstance(self.cache, dict):
            object.__setattr__(self, 'cache', EntropyCacheArtifact(**self.cache))

    def validate(self, *, vocab_size=None):
        if (
            self.mode not in ('targeted', 'random') or any(
                type(x) not in (int, float) or not math.isfinite(x)
                for x in (self.max_rate, self.fraction, self.midpoint, self.sharpness)
            ) or not 0 <= self.max_rate <= 1 or not 0 <= self.fraction <= 1
            or not 0 <= self.midpoint <= 1 or self.sharpness <= 0 or type(self.seed) is not int
            or not 0 <= self.seed < 2 ** 63
        ):
            raise ValueError('Invalid entropy dropout rates, mode, schedule or seed')
        if (
            len(set(self.protected_ids)) != len(self.protected_ids) or any(
                type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size)
                for i in self.protected_ids
            )
        ):
            raise ValueError('Invalid entropy dropout protected IDs')
        if self.max_rate > 0:
            if not isinstance(self.cache, EntropyCacheArtifact):
                raise ValueError('Positive entropy dropout needs a cache artifact')
            self.cache.validate()
        return self

    def upper(self, step, total_steps):
        if type(step) is not int or type(total_steps) is not int or not 0 <= step < total_steps:
            raise ValueError('Entropy dropout index must be inside original planned horizon')
        f = step / (total_steps - 1) if total_steps > 1 else 0
        return self.max_rate * 0.5 * (1 + math.tanh(0.5 * self.sharpness * (f - self.midpoint)))


@dataclass(frozen=True)
class SharpnessSpec:
    """Finite-perturbation functional VJP or ordinary-SAM diagnostic."""

    kind: str = 'functional_sam'
    rho: float = 0.05
    epsilon: float = 1e-12
    norm: str = 'global_l2'
    preconditioner: str = 'identity'
    parameter_scope: str = 'all_trainable'
    rng_policy: str = 'replay_clean'

    def validate(self):
        if (
            self.kind not in ('functional_sam', 'sam') or type(self.rho) not in (int, float)
            or not math.isfinite(self.rho) or self.rho < 0
            or type(self.epsilon) not in (int, float) or not math.isfinite(self.epsilon)
            or self.epsilon <= 0
            or (self.norm, self.preconditioner, self.parameter_scope,
                self.rng_policy) != ('global_l2', 'identity', 'all_trainable', 'replay_clean')
        ):
            raise ValueError(
                'Invalid sharpness strategy/radius/epsilon or unsupported geometry/RNG policy'
            )
        return self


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
    entropy_dropout: EntropyDropoutSpec | None = None
    step_strategy: SharpnessSpec | None = None

    def validate(self):
        if self.step_strategy is not None:
            if not isinstance(self.step_strategy, SharpnessSpec):
                raise ValueError('Invalid training step strategy')
            self.step_strategy.validate()
            if (
                self.objective.kind != 'ce' or self.objective.backend != 'torch'
                or self.objective.mir is not None or self.objective.distillation is not None
                or self.meta.every or self.corruption is not None
                or self.attention_windows is not None or self.entropy_dropout is not None
            ):
                raise ValueError(
                    'Sharpness strategies require plain Torch CE without meta/MTP/FP8 or other policies'
                )
        if self.entropy_dropout is not None:
            if not isinstance(self.entropy_dropout, EntropyDropoutSpec):
                raise ValueError('Invalid entropy dropout config')
            self.entropy_dropout.validate()
            if (
                self.objective.kind != 'ce' or self.objective.backend != 'torch'
                or self.objective.mir is not None or self.objective.distillation is not None
                or self.meta.every or self.corruption is not None
                or self.attention_windows is not None
            ):
                raise ValueError(
                    'Entropy dropout requires plain Torch CE without other training policies'
                )
        if self.objective.distillation is not None:
            if not isinstance(self.objective.distillation, DistillationSpec):
                raise ValueError('Invalid distillation config')
            self.objective.distillation.validate()
            if (
                self.objective.kind != 'ce' or self.objective.backend != 'torch'
                or self.objective.mir is not None or self.meta.every or self.corruption is not None
                or self.attention_windows is not None
            ):
                raise ValueError(
                    'Distillation requires plain Torch CE without MTP/MIR/meta/corruption/window schedules'
                )
        if self.attention_windows is not None:
            if not isinstance(self.attention_windows, AttentionWindowSchedule):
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
                raise ValueError(
                    "MIR cannot combine with single-pass corruption or meta-gradient training"
                )
        if self.corruption is not None:
            if not isinstance(self.corruption, CorruptionSpec):
                raise ValueError("corruption must be a CorruptionSpec or None")
            self.corruption.validate()
            if self.objective.backend != "torch":
                raise ValueError(
                    "Input corruption supports only the Torch objective backend; no FP8 fallback"
                )
        if self.epochs < 1 or self.accumulation_steps < 1 or self.ema_every < 0:
            raise ValueError("Epochs/accumulation must be positive and EMA frequency nonnegative")
        if (
            not 0 < self.ema_decay_per_epoch < 1
            or not 0 <= self.recurrence_transition_fraction <= 1
        ):
            raise ValueError("Invalid EMA decay or recurrence transition fraction")
        if self.meta.every < 0 or self.meta.distance < 0 or self.meta.scope not in ("mlp", "all"):
            raise ValueError("Invalid meta-gradient configuration")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("Gradient clipping must be positive")
        return self
