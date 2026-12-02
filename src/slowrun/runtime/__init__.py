"""Execution environment helpers with no model or training-recipe dependencies.

device selects precision and synchronization; distributed reads rank metadata
and computes accumulation; randomize seeds RNGs; logging manages output and run
names. Importing this package does not select a GPU or initialize a process group.
"""

from .device import amp_context, resolve_device, synchronize
from .distributed import get_dist_info, gradient_accumulation_steps, print0
from .randomize import seed_everything

__all__ = [
    "amp_context",
    "get_dist_info",
    "gradient_accumulation_steps",
    "print0",
    "resolve_device",
    "seed_everything",
    "synchronize",
]
