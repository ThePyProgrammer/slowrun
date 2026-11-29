"""Independent data, evaluation, and runtime choices for experiment recipes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DataSpec:
    batch_size: int = 32
    format: str = "documents"
    document_shuffle: bool = True
    document_attention: bool = False
    train_tokens: int = 100_000_000
    val_tokens: int = 10_000_000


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
