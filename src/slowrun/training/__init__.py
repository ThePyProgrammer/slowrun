"""Reusable training algorithms, independent of a particular model architecture.

optim updates explicit parameter groups; schedules controls training phases;
averaging manages parameter snapshots and EMA; meta handles temporary adaptation;
losses implements training objectives. Recipe packages assemble these components
into training loops and choose model-specific parameter groups.
"""

from .averaging import (
    ParameterEMA,
    average_checkpoints,
    load_parameters,
    parameter_snapshot,
)
from .losses import shared_mtp_loss
from .meta import split_episode, temporary_adaptation
from .optim import MuonAdamW
from .config import (
    CorruptionSpec,
    MIRSpec,
    DistillationSpec,
    TokenNoiseSpec,
    EntropyDropoutSpec,
    SharpnessSpec,
    MetaGradientSpec,
    ObjectiveSpec,
    OptimizerSpec,
    ScheduleSpec,
    TrainingSpec,
)
from .corruption import CorruptionResult, InputCorruption, corruption_seed
from .objectives import CrossEntropy, SharedHeadMTP, build_objective
from .mir import MaskedBatch, MaskedInputRegularization
from .parameter_groups import build_optimizer
from .trainer import FitResult, Trainer
from .windows import AttentionWindowSchedule, WindowStage, resolve_attention_windows, temporary_attention_windows
from .teacher import TeacherArtifact, FrozenTeacher
from .distillation import DistillationObjective, distillation_loss
from .entropy_cache import EntropyCacheArtifact, build_entropy_cache, categorical_entropy
from .entropy_dropout import EntropyInputDropout
from .sharpness import sharpness_gradients

__all__ = [
    "MuonAdamW",
    "ParameterEMA",
    "average_checkpoints",
    "load_parameters",
    "parameter_snapshot",
    "shared_mtp_loss",
    "split_episode",
    "temporary_adaptation",
    "CrossEntropy",
    "SharedHeadMTP",
    "build_objective",
    "build_optimizer",
    "FitResult",
    "MetaGradientSpec",
    "ObjectiveSpec",
    "OptimizerSpec",
    "ScheduleSpec",
    "Trainer",
    "TrainingSpec",
    "CorruptionSpec",
    "CorruptionResult",
    "InputCorruption",
    "corruption_seed",
    "MIRSpec",
    "MaskedBatch",
    "MaskedInputRegularization",
    "AttentionWindowSchedule",
    "WindowStage",
    "resolve_attention_windows",
    "temporary_attention_windows",
    "DistillationSpec",
    "TeacherArtifact",
    "FrozenTeacher",
    "DistillationObjective",
    "distillation_loss",
    "TokenNoiseSpec",
    "EntropyDropoutSpec",
    "EntropyCacheArtifact",
    "build_entropy_cache",
    "categorical_entropy",
    "EntropyInputDropout",
    "SharpnessSpec",
    "sharpness_gradients",
]
