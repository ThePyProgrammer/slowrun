"""Score token losses and evaluate models without changing their training mode.

metrics contains model-independent loss accounting; evaluator drives finite
batches through a supplied model. Tokenizer byte tables live in slowrun.data
and are also available here for compatibility with the original helper API.
"""

from slowrun.data.tokenizer import token_byte_counts

from .evaluator import evaluate, evaluate_batches
from .metrics import LossMetrics
from .composable import evaluate_model
from .documents import evaluate_documents
from .mixtures import evaluate_soup
from .ensembles import (CheckpointMember, EnsembleContract, TokenLogProbs, FitSpec,
                        EnsembleSelection, cache_checkpoint, fit_ensemble, evaluate_ensemble, ensemble_metrics)

__all__ = ["LossMetrics", "evaluate", "evaluate_batches", "token_byte_counts",
           "evaluate_model", "evaluate_documents", "evaluate_soup", "CheckpointMember", "EnsembleContract",
           "TokenLogProbs", "FitSpec", "EnsembleSelection", "cache_checkpoint", "fit_ensemble",
           "evaluate_ensemble", "ensemble_metrics"]
