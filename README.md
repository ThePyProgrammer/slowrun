# slowrun
Attempt at NanoGPT Slowrun (Data Science @ GT Project)

The [Tiny Track source collection](scripts/README.md) contains all 15 upstream
leaderboard model/training scripts, matching CUDA helpers, and a pinned current
snapshot, plus scripts and supporting configurations from PRs #105, #102, and #67,
with source commits and a technique index.

The library is grouped by responsibility. Each package has a documented public
API in its `__init__.py`; use a package import for its common helpers and a leaf
module import when selecting a specific implementation.

```text
src/slowrun/
|-- data/                  # Token caches, batches, and tokenizer metadata
|   |-- constants.py       # GPT-2 IDs and canonical FineWeb budgets
|   |-- fineweb.py         # Dataset preparation and cache verification
|   |-- io.py              # Tensor loading and file hashing
|   |-- loaders.py         # PackedData and ChunkedDataLoader
|   `-- tokenizer.py       # Token-to-byte lookup tables
|-- nn/                    # Model-independent tensor operations
|   |-- attention.py       # SDPA attention, local windows, and GQA
|   |-- norm.py            # RMS normalization
|   `-- rotary.py          # Rotary embeddings
|-- training/              # Algorithms used during parameter updates
|   |-- optim.py           # Portable Muon/AdamW updates
|   |-- schedules.py       # LR, WD, SWA, recurrence, MTP, and momentum schedules
|   |-- averaging.py       # Snapshots, EMA, and checkpoint averaging
|   |-- losses.py          # Shared-head multi-token prediction objective
|   `-- meta.py            # Support/query splitting and temporary adaptation
|-- evaluation/            # Scoring and evaluation execution
|   |-- metrics.py         # Cross-entropy and bits-per-byte totals
|   `-- evaluator.py       # Finite-batch evaluation and mode restoration
|-- runtime/               # Execution environment and output
|   |-- device.py          # Device, precision, AMP, and synchronization
|   |-- distributed.py     # Rank metadata and accumulation arithmetic
|   |-- randomize.py       # RNG seeding
|   `-- logging.py         # Tee streams, run paths, and parameter summaries
|-- qlabs/                 # The portable Tiny Track recipe
|   |-- config.py          # TinyConfig validation and presets
|   |-- model.py           # GPT, attention/MLP blocks, and recurrence
|   |-- optim.py           # Model-specific parameter grouping
|   |-- train.py           # Training loop, update step, and fit probe
|   |-- inference.py       # Text generation
|   |-- provenance.py      # Upstream recipe identity and reported record
|   `-- candidate.py       # Compatibility imports for the original entry point
`-- THIRD_PARTY_NOTICES     # Upstream attribution and licenses
```

| Package | Responsibility | Typical imports |
| --- | --- | --- |
| [`slowrun.data`](src/slowrun/data/__init__.py) | Turn dataset files into reproducible token batches; keep data constants independent of model recipes. | `PackedData`, `ChunkedDataLoader`, `prepare_data`, `token_byte_counts` |
| [`slowrun.nn`](src/slowrun/nn/__init__.py) | Supply reusable forward-pass operations, without a complete architecture or training loop. | `rms_norm`, `apply_rotary`, `flash_attn_func` |
| [`slowrun.training`](src/slowrun/training/__init__.py) | Implement optimizer updates, objectives, schedules, parameter averages, and adaptation. | `MuonAdamW`, `ParameterEMA`, `shared_mtp_loss`; schedules from `training.schedules` |
| [`slowrun.evaluation`](src/slowrun/evaluation/__init__.py) | Account for token losses and run repeatable validation on a supplied model. | `LossMetrics`, `evaluate_batches` |
| [`slowrun.runtime`](src/slowrun/runtime/__init__.py) | Handle the execution environment, seeding, rank-aware output, and run artifacts. | `resolve_device`, `amp_context`, `seed_everything`, `gradient_accumulation_steps` |
| [`slowrun.qlabs`](src/slowrun/qlabs/__init__.py) | Assemble shared components into the Tiny Track architecture and experiment recipe. | `TinyConfig`, `preset`; model from `qlabs.model`, loop from `qlabs.train` |

The dependency direction is from recipes to shared components. Shared packages
never import `qlabs`: data preparation, tensor operations, optimizer algorithms,
and metrics can be reused by another recipe. `training.averaging` uses `data.io`
for checkpoint loading; evaluation uses tokenizer metadata from `data` and AMP
from `runtime`. Dataset-specific libraries load when preparing data, and process
groups, compilation, and optional kernels are initialized explicitly by callers.

Place a new attention or normalization operation in `nn`, a training objective or
update algorithm in `training`, a dataset adapter in `data`, and scoring logic in
`evaluation`. Architecture-specific blocks, parameter-group choices, and the
ordering of training steps belong in a recipe such as `qlabs`. Another model
recipe can use a sibling package with its own configuration and model; move a
helper into a shared package when it can work without importing that recipe.

The old `slowrun.qlabs.candidate` entry point remains available: its classes and
functions are imported from these focused modules, so `candidate.GPT`,
`candidate.train`, and `candidate.PackedData` keep working. New code should use
the imports shown below.

For example, this runs one synthetic CPU update without downloading data:

```python
import torch

from slowrun.data import PackedData
from slowrun.qlabs import TinyConfig
from slowrun.qlabs.model import GPT
from slowrun.qlabs.optim import build_optimizer
from slowrun.training.schedules import mtp_schedule

cfg = TinyConfig(n_layer=2, n_embd=32, n_head=4, sequence_len=8,
                 vocab_size=32, device_batch_size=2, effective_tokens=32)
data = {"tokens": torch.arange(72) % 32,
        "doc_starts": torch.tensor([0, 19, 43])}
batches = PackedData(data, cfg, shuffle=True)
model = GPT(cfg)
optimizer = build_optimizer(model, cfg)
x, y = next(batches.batches(epoch=1))
loss = model(x, y, iterations=1, mtp_weights=mtp_schedule(cfg, 0, 100))
loss.backward()
optimizer.step()
```

`PackedData.batches(epoch)` produces finite epochs; consume training epochs in
order. `ChunkedDataLoader(path, B, T)` preserves the older infinite iterator
yielding `(inputs, targets, epoch)`. Both accept explicit `rank` and `world_size`
arguments. `MuonAdamW` accepts groups with `kind="adamw"` or `kind="muon"`;
`build_optimizer` supplies the Tiny Track model's groups. Checkpoint averaging
accepts parameter-only snapshots, as produced by `parameter_snapshot`.

Imports from the earlier flat layout now follow their responsibilities:

| Previous import | Current import |
| --- | --- |
| `slowrun.device`, `slowrun.randomize`, `slowrun.distributed`, `slowrun.logging` | `slowrun.runtime.device`, `.randomize`, `.distributed`, `.logging` |
| `slowrun.io` | `slowrun.data.io` |
| `slowrun.optim`, `slowrun.schedules`, `slowrun.averaging`, `slowrun.meta` | `slowrun.training.optim`, `.schedules`, `.averaging`, `.meta` |
| `slowrun.functions` tensor operations | `slowrun.nn` |
| `slowrun.functions.loss.shared_mtp_loss` | `slowrun.training.losses.shared_mtp_loss` |
| `slowrun.data` and `slowrun.evaluation` helpers | Same public imports; implementations now live in packages |

Modules have no training, argument parsing, process-group initialization, or
kernel downloads at import time. The shared attention helper uses PyTorch SDPA;
the H100 fused CUDA runner, trajectory-soup recipes, and variable-length/TTT
model variants remain in the source collection. Upstream attribution is preserved
in `src/slowrun/THIRD_PARTY_NOTICES`.

Run the CPU checks with `python -m unittest discover -s tests -v`.
