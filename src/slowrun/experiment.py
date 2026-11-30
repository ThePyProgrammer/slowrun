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
        if (type(self.probability) not in (int, float) or not math.isfinite(self.probability)
                or not 0 <= self.probability <= 1):
            raise ValueError("R2L probability must be finite and in [0, 1]")
        ids = (*self.reserved_ids, *self.protected_ids)
        if (any(type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size) for i in ids)
                or len(set(self.reserved_ids)) != 3 or len(set(self.protected_ids)) != len(self.protected_ids)):
            raise ValueError("Direction/padding IDs must be distinct real vocabulary IDs; protected IDs must be unique")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("R2L seed must be a nonnegative 63-bit integer")
        return self


@dataclass(frozen=True)
class DataSpec:
    batch_size: int = 32
    format: str = "documents"
    document_shuffle: bool = True
    document_attention: bool = False
    train_tokens: int = 100_000_000
    val_tokens: int = 10_000_000
    r2l: R2LSpec | None = None

    def __post_init__(self):
        if isinstance(self.r2l, dict):
            object.__setattr__(self, "r2l", R2LSpec(**self.r2l))

    def validate(self, *, vocab_size=None):
        if self.r2l is not None:
            if not isinstance(self.r2l, R2LSpec):
                raise ValueError("r2l must be an R2LSpec or None")
            self.r2l.validate(vocab_size=vocab_size)
            if self.r2l.probability > 0 and (self.format != "documents" or not self.document_attention):
                raise ValueError("Enabled R2L requires document format and document-aware attention")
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


def build_batches(data, model_spec, data_spec=None, *, training=True, rank=0, world_size=1):
    """Bridge data choices to existing loaders without a model-specific config."""
    from types import SimpleNamespace
    from .data import ChunkedDataLoader, PackedData

    data_spec = data_spec or DataSpec()
    data_spec.validate(vocab_size=model_spec.vocab_size)
    if training and data_spec.r2l is not None and data_spec.r2l.probability > 0:
        from .data.reversal import R2LBatches
        return R2LBatches(data, model_spec, data_spec, rank=rank, world_size=world_size)
    if data_spec.format == "chunks":
        return ChunkedDataLoader(data, data_spec.batch_size, model_spec.context_length,
                                 rank=rank, world_size=world_size)
    if data_spec.format != "documents":
        raise ValueError("Data format must be documents or chunks")
    if data_spec.document_attention:
        from .data.document_batches import DocumentBatches
        return DocumentBatches(data, model_spec, data_spec, training=training, rank=rank, world_size=world_size)
    cfg = SimpleNamespace(device_batch_size=data_spec.batch_size, sequence_len=model_spec.context_length,
                          vocab_size=model_spec.vocab_size)
    return PackedData(data, cfg, training and data_spec.document_shuffle, rank=rank, world_size=world_size)
