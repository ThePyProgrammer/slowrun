# slowrun

A building-block library for assembling GPT architectures from the techniques in
[Q Labs Slowrun's Tiny Track](https://github.com/qlabs-eng/slowrun).

Choose components with immutable Python specs, change one with
`dataclasses.replace`, and build a normal PyTorch `nn.Module`. Named recipes
capture all 15 collected leaderboard entries, the pinned current version, and
PRs #67, #102, and #105. Training, data, evaluation, and runtime choices are
independent of the model architecture.

## Build and change a GPT

```python
from dataclasses import replace
from slowrun import build_gpt, recipes, specs as S

recipe = recipes.tiny_baseline
spec = recipe.model_spec(
    width=64,
    depth=4,
    heads=4,
    context_length=32,
    vocab_size=128,
)
spec = replace(spec, block=replace(spec.block, mlp=S.SwiGLU()), topology=S.UNet())
model = build_gpt(spec, backend="sdpa")
print(model.describe())
```

Use `S.GPT(...)` to assemble a model directly, or provide a tuple of block specs
for different layers. Supported components include squared-ReLU/SwiGLU MLPs,
RMS/Layer normalization, full/partial RoPE, grouped query attention, value
projections, key shifts, learned XSA, head gates, embedding/residual mixing,
optional lightweight IHA head mixing and stochastic depth, weighted U-Net skips, and shared-weight
recurrence. Custom MLP/norm factories
can return ordinary PyTorch modules.

Measured implementation notes, frozen protocols and diagnostic results are
grouped by topic in the [validation evidence index](docs/validation/README.md).

## Train it

Training policies also include optional
[input corruption](docs/building_gpts.md#optional-training-input-corruption),
with protected tokenizer IDs, unchanged labels and independent random streams.
An opt-in [document-local R2L policy](docs/building_gpts.md#optional-document-local-right-to-left-training)
provides direction-conditioned practice with explicit marker accounting and
unchanged forward evaluation.
Independent [Fill-in-the-Middle training](docs/building_gpts.md#optional-fill-in-the-middle-training)
adds source-traced PSM/SPM transforms with document-local fragments and audited
control-token overhead.
Optional [masked-input regularization](docs/building_gpts.md#optional-masked-input-regularization)
adds a separately accounted masked-context CE branch while retaining clean
forward evaluation.
Optional [attention-window schedules](docs/attention_windows.md) change training
look-back bounds at planned update stages while keeping batch sizes and final
evaluation fixed.
Optional [same-corpus distillation](docs/distillation.md) combines original labels
with a verified frozen teacher's probabilities and records the teacher's costs.
Optional [early perturbed-teacher distillation](docs/perturbed_teacher.md) adds
independent token-space noise with teacher-only, student-only and clean controls.
Optional [cached entropy-guided dropout](docs/entropy_dropout.md) suppresses
selected inputs with a frozen mean embedding and matched random-mask controls.
Optional [Functional-SAM steps](docs/functional_sam.md) use a detached clean-logit
derivative through a perturbed model, with ordinary-SAM and zero-radius controls.

```python
import torch
from slowrun.training import Trainer

x = torch.randint(spec.vocab_size, (2, spec.context_length))
y = torch.randint(spec.vocab_size, x.shape)
training = recipe.training_spec(epochs=1)
trainer = Trainer(model, training)
result = trainer.fit([(x, y)])
print(result.history)
```

The optional single-device Trainer assembles role-based Muon/AdamW grouping,
schedules, CE or shared-head MTP, accumulation, mixed precision, meta-gradient
adaptation, EMA, and late parameter averages. Each component can also be used in
a handwritten loop. Document-aware batching, strided evaluation, temporary LoRA
TTT, and fixed trajectory probability mixtures have separate explicit APIs.
Independent [checkpoint ensembles](docs/checkpoint_ensembles.md) combine compatible
models of different sizes, with weights fitted only on a separate calibration split.
A separate [bounded allocation planner](docs/compute_allocation.md) jointly tunes
learning rate/decay and suggests model/epoch/ensemble choices under an explicit budget.

## Package responsibilities

| Package | Purpose |
| --- | --- |
| [`specs`](src/slowrun/specs.py) | Immutable component/graph blueprints, ablations, and built-in JSON round-trips |
| [`models`](src/slowrun/models/) | GPT builder, execution plans, parameter roles, inspection, and checkpoints |
| [`nn`](src/slowrun/nn/) | Reusable tensor operations, MLPs, norms, positional transforms, and attention modifiers |
| [`training`](src/slowrun/training/) | Objectives, optimizers, parameter grouping, schedules, adaptation, averages, and Trainer |
| [`data`](src/slowrun/data/) | Token caches, deterministic batching, document metadata, and tokenizer byte tables |
| [`evaluation`](src/slowrun/evaluation/) | Standard, strided, TTT, and prediction-mixture scoring |
| [`backends`](src/slowrun/backends/) | Portable SDPA and explicitly selected, lazily loaded FA3/FP8 paths |
| [`recipes`](src/slowrun/recipes/) | Source-traced combinations and the two frozen soup configurations |
| [`runtime`](src/slowrun/runtime/) | Devices, AMP, distributed metadata, seeds, and logging |
| [`distributed`](src/slowrun/distributed/) | Opt-in source-traced sharded runner, process lifecycle, frozen plans and rank artifacts |
| [`qlabs`](src/slowrun/qlabs/) | The earlier portable study implementation, retained as an independent reference |

Shared components do not import the `qlabs` recipe. Model specs contain no
optimizer settings, token budgets, run directories, or devices. Recipes assemble
choices through public APIs rather than embedding another model implementation.

Read the **[building guide](docs/building_gpts.md)** for component contracts,
per-layer choices, custom factories, recurrence, objectives, data/evaluation
policies, backends, checkpoints, and extension points.

Before comparing experiments, read the **[Tiny Track testing guide](docs/tiny_track_testing.md)**
for source-fidelity gaps, batch and schedule accounting, evaluation protocols,
GPU validation, and a checklist for recording reproducible runs.

For contributor formatting, function-stage spacing, tensor-shape comments and
behavior-preserving review checks, see the [readability guide](docs/code_readability.md).

## Run examples

For frozen experiment plans and reusable recording, see the
**[reproducible studies guide](docs/reproducible_studies.md)**. The offline CLI
creates a versioned protocol without training; `--run` explicitly starts its
short authored-text CPU diagnostic:

```sh
python -m slowrun.studies --output runs/baseline_plan
python -m slowrun.studies --output runs/baseline_diagnostic --run
```

For fixed projection masks, explicit masked-Muon semantics and dense controls
with matched active capacity, see the [fixed sparsity guide](docs/fixed_sparsity.md).

For source-style reduce-scatter/all-gather training and its CPU/Gloo validation
scope, see the [distributed runner guide](docs/distributed_runner.md). Eight-H100
throughput, FA3/FP8 and compiled execution remain
[hardware validation work in #37](https://github.com/ThePyProgrammer/slowrun/issues/37).

For a Jupyter/Colab workflow that installs and imports the public package, use
the **[composable Tiny Track notebook](notebooks/tiny_track_composable.ipynb)**.
It includes a synthetic smoke run, FineWeb study presets, a memory/time probe,
evaluation of final averaged candidates, and saved experiment records. See the
[notebook notes](notebooks/README.md) for installation and source tracing.

```sh
python examples/build_gpt.py --recipe tiny_current --steps 4
python examples/build_gpt.py --recipe tiny_record_02 --squared-relu --steps 2
python -m unittest discover -s tests -v
```

The example uses synthetic tokens and small CPU shapes, and downloads no data.
`--checkpoint path.pt` saves the built-in architecture and weights. Source-sized
recipes and changed evaluation protocols do not imply a reproduced leaderboard
result. CPU tests cover source-model parity and portable behavior; Hopper FA3
and fused FP8 execution still require hardware validation and optional packages.

## Reference sources

The [Tiny Track source collection](scripts/README.md) preserves all collected
scripts, matching kernels, original licenses, pinned commits, and file hashes.
Attribution for extracted components and the vendored FP8 kernel is recorded in
[THIRD_PARTY_NOTICES](src/slowrun/THIRD_PARTY_NOTICES).

The earlier imports under `slowrun.qlabs.candidate` remain available. New
experiments should use the component builder and recipes above.
