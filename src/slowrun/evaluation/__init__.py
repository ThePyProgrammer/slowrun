"""Score token losses and evaluate models without changing their training mode.

metrics contains model-independent loss accounting; evaluator drives finite
batches through a supplied model. Tokenizer byte tables live in slowrun.data
and are also available here for compatibility with the original helper API.
"""

from slowrun.data.tokenizer import token_byte_counts

from .evaluator import evaluate, evaluate_batches
from .metrics import LossMetrics

__all__ = ["LossMetrics", "evaluate", "evaluate_batches", "token_byte_counts"]
