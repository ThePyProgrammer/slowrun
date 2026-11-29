"""Compatibility imports for the portable Tiny Track recipe.

New code can import the model, optimizer grouping, training, and generation from
slowrun.qlabs.model, .optim, .train, and .inference respectively. Existing
candidate imports continue to refer to the same shared implementations.
Upstream attribution is recorded in slowrun/THIRD_PARTY_NOTICES.
"""

from slowrun.data import PackedData, prepare_data, token_byte_counts
from slowrun.data.io import load_tensors, sha256_file
from slowrun.evaluation import evaluate
from slowrun.nn import apply_rotary, flash_attn_func, rms_norm as norm
from slowrun.runtime import amp_context, gradient_accumulation_steps, resolve_device, seed_everything, synchronize
from slowrun.runtime.logging import module_summary
from slowrun.training.averaging import ParameterEMA, average_checkpoints, load_parameters, parameter_snapshot
from slowrun.training.losses import shared_mtp_loss
from slowrun.training.meta import split_episode, temporary_adaptation
from slowrun.training.optim import POLAR_COEFFS, MuonAdamW, muon_direction
from slowrun.training.schedules import iteration_count, mtp_schedule, schedule

from .config import TinyConfig, preset
from .inference import generate
from .model import Attention, Block, GPT, LinearT, MLP
from .optim import build_optimizer
from .provenance import BOS_ID, CANONICAL_VAL_TOKENS, RECORD, UPSTREAM_COMMIT
from .train import probe, train, train_update
