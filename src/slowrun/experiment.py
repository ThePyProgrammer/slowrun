"""Independent data, evaluation, and runtime choices for experiment recipes."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class R2LSpec:
    """Document-local reversal with explicitly registered direction tokens."""

    forward_id: int
    reverse_id: int
    padding_id: int
    probability: float = 0.5
    protected_ids: tuple[int, ...] = ()
    seed: int = 42

    def __post_init__(self):
        object.__setattr__(self, "protected_ids", tuple(self.protected_ids))

    @property
    def reserved_ids(self):
        return (self.forward_id, self.reverse_id, self.padding_id)

    def validate(self, *, vocab_size=None):
        if (
            type(self.probability) not in (int, float) or not math.isfinite(self.probability)
            or not 0 <= self.probability <= 1
        ):
            raise ValueError("R2L probability must be finite and in [0, 1]")
        ids = (*self.reserved_ids, *self.protected_ids)
        if (
            any(
                type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size)
                for i in ids
            ) or len(set(self.reserved_ids)) != 3
            or len(set(self.protected_ids)) != len(self.protected_ids)
        ):
            raise ValueError(
                "Direction/padding IDs must be distinct real vocabulary IDs; protected IDs must be unique"
            )
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 63:
            raise ValueError("R2L seed must be a nonnegative 63-bit integer")
        return self


@dataclass(frozen=True)
class FIMSpec:
    """Independent fragment-local PSM/SPM with registered logical-vocabulary IDs."""

    prefix_id: int
    suffix_id: int
    middle_id: int
    forward_id: int
    padding_id: int
    psm_rate: float = 0.25
    spm_rate: float = 0.25
    protected_ids: tuple[int, ...] = ()
    seed: int = 42

    def __post_init__(self):
        object.__setattr__(self, "protected_ids", tuple(self.protected_ids))

    @property
    def marker_ids(self):
        return (self.prefix_id, self.suffix_id, self.middle_id, self.forward_id)

    @property
    def reserved_ids(self):
        return (*self.marker_ids, self.padding_id)

    @property
    def probability(self):
        return self.psm_rate + self.spm_rate

    def validate(self, *, vocab_size=None):
        if (
            any(
                type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                for p in (self.psm_rate, self.spm_rate)
            ) or self.probability > 1
        ):
            raise ValueError("FIM rates must be finite, nonnegative and sum to at most one")
        ids = (*self.reserved_ids, *self.protected_ids)
        if (
            any(
                type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size)
                for i in ids
            ) or len(set(self.reserved_ids)) != 5
            or len(set(self.protected_ids)) != len(self.protected_ids)
        ):
            raise ValueError(
                "FIM marker/padding IDs must be distinct real IDs; protected IDs must be unique"
            )
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 63:
            raise ValueError("FIM seed must be a nonnegative 63-bit integer")
        return self


def validate_transform_training(spec, training):
    """Common explicit training contract for opt-in document-transform loaders."""
    objective = training.objective
    if objective.mir is not None:
        raise ValueError("MIR cannot combine with document transforms in the initial contract")
    if (
        objective.backend != "torch"
        or (objective.kind == "mtp" and objective.alignment != "document")
    ):
        raise ValueError("Document transforms require Torch and document-aligned MTP")
    if (
        training.corruption is not None and not set((*spec.reserved_ids, *spec.protected_ids))
        <= set(training.corruption.protected_ids)
    ):
        raise ValueError(
            "Corruption must protect all document-transform marker/padding/protected IDs"
        )


@dataclass(frozen=True)
class DataSpec:
    batch_size: int = 32
    format: str = "documents"
    document_shuffle: bool = True
    document_attention: bool = False
    train_tokens: int = 100_000_000
    val_tokens: int = 10_000_000
    r2l: R2LSpec | None = None
    fim: FIMSpec | None = None

    def __post_init__(self):
        if isinstance(self.r2l, dict):
            object.__setattr__(self, "r2l", R2LSpec(**self.r2l))
        if isinstance(self.fim, dict):
            object.__setattr__(self, "fim", FIMSpec(**self.fim))

    @property
    def transform_specs(self):
        return tuple(spec for spec in (self.r2l, self.fim) if spec is not None)

    @property
    def active_transform(self):
        return next((spec for spec in self.transform_specs if spec.probability > 0), None)

    def validate(self, *, vocab_size=None, context_length=None):
        for value, cls in ((self.r2l, R2LSpec), (self.fim, FIMSpec)):
            if value is not None:
                if not isinstance(value, cls):
                    raise ValueError(f"Document policy must be a {cls.__name__} or None")
                value.validate(vocab_size=vocab_size)
        if sum(spec.probability > 0 for spec in self.transform_specs) > 1:
            raise ValueError(
                "FIM and R2L cannot both be enabled; combined transforms need a separate protocol"
            )
        if (
            self.active_transform is not None
            and (self.format != "documents" or not self.document_attention)
        ):
            raise ValueError(
                "Enabled document transforms require document format and document-aware attention"
            )
        if (
            self.fim is not None and self.fim.probability > 0 and context_length is not None
            and context_length < 5
        ):
            raise ValueError("Enabled FIM requires context_length >= 5")
        return self


@dataclass(frozen=True)
class EvaluationSpec:
    mode: str = "standard"
    stride: int = 512
    lora_rank: int = 8
    adaptation_steps: int = 1
    adaptation_lr: float = 0.001


@dataclass(frozen=True)
class RuntimeSpec:
    device: str = "cpu"
    precision: str = "fp32"
    attention_backend: str = "sdpa"
    compile: bool = False


def build_batches(
    data,
    model_spec,
    data_spec=None,
    *,
    training=True,
    rank=0,
    world_size=1,
    include_source_indices=False
):
    """Bridge data choices to existing loaders without a model-specific config."""
    from types import SimpleNamespace
    from .data import ChunkedDataLoader, PackedData

    data_spec = data_spec or DataSpec()
    data_spec.validate(vocab_size=model_spec.vocab_size, context_length=model_spec.context_length)
    if (
        include_source_indices and (
            not training or not data_spec.document_attention or data_spec.format != 'documents'
            or data_spec.transform_specs
        )
    ):
        raise ValueError('Source indices require untransformed document-aware training batches')

    # Enabled training transforms have their own loaders; zero/off and evaluation bypass them.
    if training and data_spec.fim is not None and data_spec.fim.probability > 0:
        from .data.fim import FIMBatches
        return FIMBatches(data, model_spec, data_spec, rank=rank, world_size=world_size)
    if training and data_spec.r2l is not None and data_spec.r2l.probability > 0:
        from .data.reversal import R2LBatches
        return R2LBatches(data, model_spec, data_spec, rank=rank, world_size=world_size)
    if data_spec.format == "chunks":
        return ChunkedDataLoader(
            data, data_spec.batch_size, model_spec.context_length, rank=rank, world_size=world_size
        )
    if data_spec.format != "documents":
        raise ValueError("Data format must be documents or chunks")
    if data_spec.document_attention:
        from .data.document_batches import DocumentBatches
        return DocumentBatches(
            data,
            model_spec,
            data_spec,
            training=training,
            rank=rank,
            world_size=world_size,
            include_source_indices=include_source_indices
        )
    cfg = SimpleNamespace(
        device_batch_size=data_spec.batch_size,
        sequence_len=model_spec.context_length,
        vocab_size=model_spec.vocab_size
    )
    return PackedData(
        data, cfg, training and data_spec.document_shuffle, rank=rank, world_size=world_size
    )
