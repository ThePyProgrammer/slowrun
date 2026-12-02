"""Opt-in source-traced distributed training. Importing initializes no group."""

from .collectives import DistributedError, distributed_session
from .config import DistributedConfig
from .data import SourcePackedStream
from .optim import ShardedMuonAdamW
from .trainer import DistributedTrainer

__all__ = [
    'DistributedError', 'distributed_session', 'DistributedConfig', 'SourcePackedStream',
    'ShardedMuonAdamW', 'DistributedTrainer'
]
