# Build your own GPT

`slowrun` separates a model's components from the experiment used to train it.
The archived files in [`scripts/`](../scripts/README.md) are reference sources;
the builder does not import a training script or depend on `qlabs.candidate`.

Before testing a new implementation, read the
[Tiny Track testing guide](tiny_track_testing.md). It explains what the
composable API preserves, where it differs from the original experiments, and
what to verify before comparing scores or spending the full run budget.

## Start from a recipe

```python
from slowrun import build_gpt, recipes

spec = recipes.tiny_current.model_spec(
    width=64,
    depth=4,
    heads=4,
    context_length=32,
    vocab_size=128,
)
model = build_gpt(spec, backend="sdpa")
print(model.describe())
```

Recipes use the source dimensions by default (usually 16 layers and width 1024).
Use small overrides while exploring. Gate-bearing source recipes require width
at least 32. `vocab_size=128` is for synthetic examples; use the actual tokenizer's
vocabulary when training on text. Changing model size does not reproduce a
reported leaderboard score.

`recipes.list_recipes()` includes `tiny_record_01` through `tiny_record_15`,
`tiny_current`, and `tiny_pr_67`, `tiny_pr_102`, `tiny_pr_105`. Convenience names
include `tiny_baseline`, `tiny_swiglu`, `tiny_unet`, and `tiny_record_15`.
`recipe.source` records its source URL and commit. `recipe.training_spec()`,
`.data_spec()`, `.evaluation_spec()`, and `.runtime_spec()` expose the independent
experiment choices. Portable Torch objectives and SDPA are the default even for
recipes whose submitted runs used fused FP8 kernels.

## Assemble components directly

Blueprints in `slowrun.specs` are frozen dataclasses, not tensor modules. The
builder validates dimensions and allocates independent modules for each layer.

```python
from slowrun import build_gpt, specs as S

spec = S.GPT(
    vocab_size=128,
    width=64,
    depth=4,
    context_length=32,
    block=S.Block(
        norm=S.RMSNorm(affine=False),
        attention=S.Attention(
            heads=4,
            kv_heads=2,
            position=S.RoPE(rotary_fraction=0.5),
            qk_norm=S.RMSNorm(),
            value_residual=S.ValueResidual(layers="alternating"),
            key_shift=S.KeyShift(layers="long"),
            windows=S.WindowPattern("SSSL"),
            post_attention=(S.LearnableXSA(), S.HeadGate(channels=12)),
        ),
        mlp=S.SwiGLU(hidden_ratio=8 / 3, round_to=256),
        residual=S.EmbeddingMix(residual=1.1, anchor=0.1),
    ),
    topology=S.Recurrent(S.UNet(), passes=2, backprop_passes=1),
)
model = build_gpt(spec)
```

The basic `S.GPT()` specification uses squared-ReLU feed-forward modules,
full RoPE, RMS pre-normalization, and a sequential stack. Source-baseline presets
add their value projections, Q/K normalization, residual mixing, window pattern,
and initialization. A source baseline is therefore more than an activation flag.

| Choice | Components and behavior |
| --- | --- |
| Normalization | `RMSNorm(affine=False, eps=None)`, `LayerNorm`, or `None` for identity |
| Feed-forward | `SquaredReLU(hidden_ratio=4)`, `SwiGLU(hidden_ratio=8/3, round_to=256)`, or a custom factory |
| Position | `RoPE(rotary_fraction=1.0)` or partial rotation; `None` disables positional transforms |
| Value injection | `ValueResidual` projects the original normalized embedding into KV space and applies a learned gate |
| Key transform | `KeyShift(start_fraction=0.5)` shifts the last head coordinates by one token, resetting at document boundaries |
| Attention output | An ordered tuple of `LearnableXSA` and `HeadGate` operations |
| Head mixing | Optional `HeadMixing(mix_values=True)` fuses learned Q/K/V head mixing into projection weights |
| Windows | `WindowPattern` repeats S/L choices, with an optional full-context final layer |
| Residual mixing | `EmbeddingMix` learns residual and original-embedding coefficients before each block |
| Topology | `Sequential`, `UNet(pairs=...)`, or `Recurrent(body, passes=..., backprop_passes=...)` |
| Readout | Explicit vocabulary padding, optional tied embeddings, and optional logit softcap |
| Initialization | `Initialization(kind="tiny", zero_outputs=True)` or constructor defaults with `kind="pytorch"` |

Attention runs in this order: Q/K/V projection (with optional head mixing); value injection; positional
transforms; Q/K normalization; key shifting; attention; the configured output
operations; output projection and residual dropout. The output-operation order
is visible in `model.describe()`. Disabling a component omits its parameters.
Zero-initialized head gates have initial sigmoid output 0.5, while zero XSA
coefficients initially leave attention outputs unchanged.

Layer selectors accept `"all"`, `"alternating"`, `"first6"`, `"long"`, or a tuple
of zero-based layer indices. `"long"` follows the declared window pattern.
`KeyShift` preserves the source's explicit coordinate slice; its source comment
about stationary coordinates should not be confused with the actual split-half
RoPE pairing.

### Stochastic depth

```python
spec = replace(spec, block=replace(spec.block, stochastic_depth=S.StochasticDepth(max_rate=0.05)))
```

This optional training regularizer sometimes ignores a block's combined
attention/MLP update. Rates increase linearly from zero at the first block to
`max_rate` at the last (a one-block stack has rate zero). One scalar mask is
shared across the batch and tokens, freshly sampled per block invocation,
including recurrent no-gradient passes. Kept updates are not rescaled. The
identity boundary follows embedding/anchor mixing and incoming U-Net skips,
which remain active when an update is dropped; saved skips use that result.
Evaluation uses every block. `None` (default) and zero rate consume no mask RNG
and add no parameters or checkpoint state. `describe()['layers']` reports each
effective rate and the mask/RNG policy; study protocols record the seed.

This matches the masking policy of the
[pinned Slowrun source](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py),
adapted to this library's embedding-mix module boundary. It computes updates
before masking, so it does not save block computation. It does not recover from
nonfinite updates. Checkpoint loading restores weights and policy, not the RNG
stream or full training session. GPU/compiled behavior and Tiny gains remain
unverified. [Frozen component/diagnostic contract](validation/regularization/stochastic_depth/protocol.md).

```sh
python examples/stochastic_depth_study.py --output runs/depth_dry --max-rate 0.05
python examples/stochastic_depth_study.py --output runs/depth_cpu --max-rate 0.05 --run
```

The first command freezes a protocol only; `--run` launches a bounded CPU
authored-text learning diagnostic. Candidate rates 0.025, 0.05, 0.1 are isolated
options for the later paired Tiny campaign; they are not measured recommendations.

### Lightweight IHA head mixing

Enable the projection-mixing variant with an ordinary spec replacement:

```python
attention = replace(spec.block.attention, head_mixing=S.HeadMixing())
variant = replace(spec, block=replace(spec.block, attention=attention))
```

This ports the small [Slowrun IHA implementation](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py).
It does not implement the paper's full pseudo-head expansion. Query heads use an
`H x H` matrix; key/value heads use `K x K` matrices, where `K` is the KV-head
count. Identity initialization preserves initial predictions. Set
`HeadMixing(mix_values=False)` for Q/K mixing without a value-mixing parameter.
The default `head_mixing=None` adds no parameters or state entries and preserves
the original initialization RNG stream.

Mixing happens before value residuals, RoPE, normalization and key shifts. Its
dedicated `head_mix` role uses AdamW with betas `(0.8, 0.95)`, zero decay and
`OptimizerSpec(head_mix_lr=0.02)`. As in the source, this LR is independent of
`lr_multiplier`; the training LR schedule still applies. Frozen recipes remain
unchanged, and `model.describe()` exposes the explicit choice.

The initial fused path accepts ordinary bias-free linear projections. It rejects
adapters, overridden projection forwards and projection hooks instead of silently
bypassing their computation. MLP/readout adapters are separate choices. Only
portable CPU numerical behavior is validated; GPU/backend timing and a Tiny
Track improvement need their own experiments.

`python examples/iha_study.py --output runs/iha_plan` freezes an isolated
authored-text candidate using the [study workflow](reproducible_studies.md).
Add `--run` to execute its short CPU learning diagnostic. It changes only the
head-mixing spec; it is not a measured FineWeb improvement or the paired Tiny
campaign owned by issue #18.

## Change a single component

```python
from dataclasses import replace

variant = replace(spec, block=replace(spec.block, mlp=S.SquaredReLU()))
other_model = build_gpt(variant)
```

For heterogeneous models, set `block` to a tuple with exactly `depth` block
specifications. For custom MLPs and norms, pass a callable accepting the inferred
width and returning a fresh `nn.Module`:

```python
from torch import nn


def my_mlp(width):
    return nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))


custom = replace(spec, block=replace(spec.block, mlp=my_mlp))
custom_model = build_gpt(custom)
```

Ordinary Linear/Embedding/LayerNorm parameters have fallback semantic roles.
Custom bare parameters must declare their role in a module's `parameter_roles`
mapping. Built-in roles include projection, output_projection, embedding,
readout, norm, bias, head_gate, value_gate, value_projection, xsa,
residual_scale, anchor_scale, skip, and adapter. Initialization and optimizer
grouping use those roles, not names tied to one architecture. Shared embedding
and readout weights are resolved as one `tied_embedding` parameter.

## Separate model execution from the objective

`model(tokens)` returns vocabulary logits. `model.forward_features(tokens)`
returns normalized hidden states, and `model.head(hidden)` computes the readout.
The model does not need targets or optimizer settings.

```python
import torch
from slowrun.training import CrossEntropy, build_optimizer

x = torch.randint(spec.vocab_size, (2, spec.context_length))
y = torch.randint(spec.vocab_size, x.shape)
optimizer = build_optimizer(model)
optimizer.zero_grad(set_to_none=True)
loss = CrossEntropy()(model, x, y)
loss.backward()
optimizer.step()
```

`SharedHeadMTP(weights, alignment="upstream_flat")` scores several shifted
targets using one readout. The source alignment intentionally crosses flattened
row boundaries and includes padded vocabulary entries in its normalizer.
`alignment="document"` stays within each row and, if document IDs are supplied,
within the same document. Missing tail predictions contribute zero. Ignored
targets (`-1`) and explicit `loss_mask` values are excluded from reduction.

Recurrence reuses the same block parameters. Its original embedding anchor is
fixed for the forward call, and skip activations reset for every pass. During
training, leading passes can run without gradients. Override active execution
with `model(tokens, passes=1)` or `forward_features(..., backprop_passes=2)`.
These controls do not clone blocks or change parameter counts.

## Train with independent policies

```python
from slowrun.training import Trainer, TrainingSpec, ObjectiveSpec, MetaGradientSpec

training = TrainingSpec(
    epochs=2,
    objective=ObjectiveSpec(kind="mtp", alignment="document"),
    meta=MetaGradientSpec(every=1, distance=0.5, scope="mlp"),
    ema_every=1,
)
trainer = Trainer(model, training)
result = trainer.fit([(x, y), (x, y)])
averages = trainer.parameter_averages()
```

The optional Trainer is single-device orchestration; the components can be used
in your own distributed loop. It handles accumulation, objective annealing,
recurrence scheduling, mixed precision/scaling, Muon momentum, LR/WD schedules,
EMA, recency-weighted late checkpoints, and support/query meta-gradient updates.
The distributed H100 runner's performance and complete training behavior are
not reproduced by this loop. See the testing guide for differences in
accumulation, meta-gradient policies, numerical precision, and schedule horizons.

Supply a list/reusable iterable, a callable `epoch -> batches`, an existing
finite loader, or the legacy chunked loader. Unsized sources need an explicit
`steps_per_epoch`. Batch dictionaries may contain `tokens`, `targets`,
`document_ids`, `positions`, and `loss_mask`. Tuple batches use their first two
items as inputs and targets. Use `Trainer.step([...])` for an individual
accumulated update. `validation=` accepts a reusable batch source and requires
the tokenizer's `byte_counts` lookup table.

`RuntimeSpec` chooses device/precision and optional compilation. Pass its
`attention_backend` to `build_gpt` when constructing the model; the Trainer
does not silently replace an existing attention implementation.

### Optional training-input corruption

```python
from dataclasses import replace
from slowrun.training import CorruptionSpec

# GPT-2 example: declare the actual tokenizer vocabulary and every special ID.
training = replace(
    training,
    corruption=CorruptionSpec(
        vocab_size=50257, protected_ids=(50256, ), rate=0.05, kind="replace", seed=42
    )
)
```

The declared contiguous tokenizer vocabulary must equal `model.spec.vocab_size`,
which excludes padded readout entries. Supply all special, delimiter and padding
IDs in `protected_ids`; this library cannot infer their meaning. Replacement
samples only non-protected IDs. An alternative `kind="mask"` requires an existing
`mask_token_id` also declared in `protected_ids`; it never invents a special token
or assigns a padded vocabulary slot. Tokenizers with holes are not supported by
this policy. The example declarations must be adjusted for other tokenizers.

Only cloned **inputs** change. Targets, positions, document IDs and loss masks
retain their original values. Protected IDs, ignored-target positions, false
loss-mask positions and negative document-ID positions are excluded. Selected
replacements can equal the original token, so logs distinguish eligible,
selected and actually changed counts. The policy is default off; rate zero
preserves baseline training and consumes no corruption RNG.

`InputCorruption.apply(batch, rank=0, epoch=1, step=0, stream=0)` is also usable in
a handwritten loop and returns a `CorruptionResult` containing the transformed
batch, selected mask and counts. It uses isolated CPU generators seeded from
the configured seed and those four counters, then transfers noise to the input
device. Global model RNG and validation do not affect its masks. This costs CPU
work/transfers; no throughput claim is made. Trainer prepares each original
microbatch once before meta support/query splitting. A recurrent call reuses
that corrupted input. `Trainer(corruption_rank=...)` supplies an explicit rank
identity, not a distributed training implementation. `step(epoch=...)` can
override its default `step // steps_per_epoch + 1` epoch identity.

Evaluation remains clean; existing MTP weights, annealing and alignment remain
unchanged. Corruption with a non-Torch objective backend fails explicitly before
training. Model checkpoints alone do not restore training counters/loader state.
See the [frozen contract](validation/data/input_corruption/protocol.md).

```sh
python examples/corruption_study.py --output runs/corruption_plan
python examples/corruption_study.py --output runs/corruption_cpu --run ce_r05
```

The first command freezes all six rates 0/0.05/0.15 crossed with CE/MTP and a
hash-bound manifest without training. The second freezes the entire matrix
before running only CE/0.05 as a bounded authored-text CPU diagnostic. Use a
fresh output path for each invocation. This is implementation readiness, not
the paired Tiny campaign under issue #18 or a reproduction of the paper's
offset-conditioned objective.

### Optional document-local right-to-left training

```python
from slowrun.experiment import DataSpec, R2LSpec

# Register these IDs in your actual tokenizer/model vocabulary first.
data = DataSpec(
    document_attention=True,
    r2l=R2LSpec(
        forward_id=256,
        reverse_id=257,
        padding_id=258,
        probability=0.5,
        protected_ids=(10, ),
        seed=42
    )
)
```

This example uses ASCII tokens plus three declared special IDs in a 259-token
logical vocabulary; it is not a GPT-2 ID mapping. The two direction IDs must be
absent from natural cache tokens, distinct from each other and the padding ID,
and inside `model.spec.vocab_size`, not padded head slots. Register the tokenizer
mapping explicitly; the library never resizes a trained model/checkpoint for you.
Zero byte counts identify the added IDs in recorded studies. Natural source
token counts exclude all inserted direction markers.

`build_batches(..., training=True)` chooses each document's direction once per
epoch using an isolated CPU stream keyed by seed, epoch and original doc ID,
shared across ranks. Selected documents reverse each maximal non-protected
content span; protected delimiters stay in place. With delimiters only at the
edges this reverses the complete content. No content crosses document boundaries.

Enabled training prefixes every transformed document and every packed row with
its current direction. Repeated row prefixes keep long-document continuations
conditioned; a prefix can be redundant at a document-aligned row start. Rows
reserve one header slot, use ordinary row positions, ignore direction/padding
targets and document-crossing edges, pad a final partial row, and discard an
incomplete global batch of rows. Packing therefore differs from the unmarked
baseline. `R2LBatches.accounting()` records planned source/tail layout separately
from yielded-batch natural/control/padding presentations and valid targets.
It does not certify successful optimizer execution or exact training resume.

`r2l=None` and probability zero use the original loaders exactly. Evaluation
always uses the original **unmarked forward** path, including when training
R2L is enabled. Recorded R2L runs require Torch objectives; MTP must use explicit
`ObjectiveSpec(kind="mtp", alignment="document")`. Existing upstream-flat MTP
elsewhere is unchanged. Combined input corruption must protect all direction,
padding and declared natural protected IDs. GPU/FP8/compiled paths remain
unvalidated. Saved study checkpoints include the data/mapping metadata; for a
handwritten loop pass `metadata={"data": asdict(data)}` to `save_model` yourself.

```sh
python examples/r2l_study.py --output runs/r2l_plan
python examples/r2l_study.py --output runs/r2l_cpu --run ce_r2l50
```

The first command freezes four unmarked/50%-reverse CE/document-MTP protocols
with a common extended vocabulary and a hash-bound manifest, without training.
The second freezes all four before running one bounded CPU readiness diagnostic.
Use fresh paths. A benchmark claim needs matched packing/marker controls and
paired-seed timing under #18; reverse-task loss is not forward evaluation.
See the [frozen contract](validation/data/r2l/protocol.md).

### Optional Fill-in-the-Middle training

```python
from slowrun.experiment import DataSpec, FIMSpec

# Example: byte vocabulary 0..255 plus five registered special IDs, vocab_size=261.
data = DataSpec(
    document_attention=True,
    fim=FIMSpec(
        prefix_id=256,
        suffix_id=257,
        middle_id=258,
        forward_id=259,
        padding_id=260,
        psm_rate=0.25,
        spm_rate=0.25,
        protected_ids=(10, ),
        seed=42
    )
)
```

FIM splits content into prefix P, middle M and suffix S. This source-traced
convention uses PSM `[fp,P,fs,S,fm,M]` or SPM `[fp,S,fs,P,fm,M]`; SPM still starts
with fp. Two distinct uniform body indices in `[0,n)` choose the pivots, so
automatic sampling allows empty P but keeps M/S nonempty. The manual
`fim_permutation(tokens, spec, a=..., b=..., mode=...)` helper also defines equal
and endpoint cuts for empty-segment tests; it returns tokens plus natural/control
roles. `fim_choice` exposes deterministic route/pivot choices.

Each enabled source document is first divided into fragments of at most
`context_length-3` natural tokens, requiring context >=5. A complete transformed
fragment stays in one row, so its middle can see both prefix and suffix.
Protected boundary delimiters stay around the reordered body. Internal protected
tokens or fewer than two body tokens trigger a forward fallback. Unselected and
fallback rows use the separate forward marker. This is an explicit library
adaptation to preserve source content and score even singleton fragments.

Markers must be distinct real tokenizer/model IDs, absent from the natural cache;
the library never registers tokens or resizes a trained checkpoint automatically.
Padding is separate and controls have zero byte counts in recorded protocols.
Rows are padded to context+1 before shifting; control/padding targets are ignored,
original delimiters stay natural, and incomplete global row batches are dropped
with audited content/control counts. Natural tokens are preserved once each
before that declared tail drop. The ledger distinguishes raw source preservation,
input presentations and causally valid targets (an initial natural delimiter can
be input-only).

`FIMSpec` is independent of R2L. Both rates zero and `None` use the original
loader exactly; evaluation always stays unmarked and forward. Enabling FIM and
R2L together fails explicitly. FIM reuses the document-policy/loader-accounting
interfaces, not reversal's packing rules. The common training contract requires
Torch and document-aligned MTP when used; corruption must protect every control
and natural protected ID. Combined-method effectiveness is not established.
Checkpoint data metadata retains the marker mapping; full loader/RNG resume is
not implemented.

```sh
python examples/fim_study.py --output runs/fim_plan
python examples/fim_study.py --output runs/fim_cpu --run fim50
```

Both commands freeze four standalone CE protocols (off, pure PSM, pure SPM,
mixed FIM50) before any optional training. The second runs only FIM50 as a bounded
CPU authored-text readiness diagnostic. Use fresh paths. Positive FIM changes
packing, marker overhead and update counts; #18 needs matched controls before
claiming a FineWeb/Tiny improvement. See the [frozen contract](validation/data/fim/protocol.md).

### Optional masked-input regularization

```python
from dataclasses import replace
from slowrun.training import MIRSpec, ObjectiveSpec

# Byte tokenizer example with an explicitly registered special mask ID256.
# The model's logical vocabulary is257 and the mask has zero byte count.
training = replace(
    training,
    objective=ObjectiveSpec(
        mir=MIRSpec(
            vocab_size=257,
            mask_token_id=256,
            protected_ids=(256, ),
            weight=0.4,
            min_rate=0.0,
            max_rate=0.5,
            seed=42
        )
    )
)
```

Masked-input regularization (MIR) optimizes the **unnormalized sum**
`clean_CE + weight * masked_CE`. Both causal forwards predict the original clean
targets with identical positions, document masks and valid-target normalization;
there is one optimizer update. This is distinct from single-pass input corruption
and from multi-token prediction. `objective.mir=None` is the default. Weight zero
delegates directly to ordinary CE with one forward and no rate/mask RNG.

One CPU FP32 rate is sampled per input row from the configured uniform interval.
Independent Bernoulli masks use the existing corruption policy, with its protected
IDs, ignored-target, loss-mask and negative-document exclusions. Inputs clone;
labels and metadata stay unchanged. Separate stateless rate/mask streams use
seed/rank/epoch/step/microbatch identities, independent of model RNG and validation.
Fixed bounds skip rate sampling. Two sequential forwards use normal independent
dropout/stochastic-depth draws; no shared-dropout or RNG-reset policy is implied.

`MaskedInputRegularization.mask_batch` exposes the prepared batch/rates for a
handwritten loop; the objective accepts an explicit identity. Trainer supplies
that identity and notifies its observer for each actual branch. Logs include
raw branch CE, the weighted contribution/total, rates/seeds, realized masking,
forward-call/target counts and branch forward+loss timing. Both forward graphs
remain until backward, so memory and compute costs can increase. Whole-step
timing also includes backward/update; branch timers do not.

This first contract requires Torch CE, FP32 parameters/precision, an existing
protected logical-vocabulary mask token, and no meta-gradient, separate one-pass
corruption, FIM or R2L policy. MTP/FP8/autocast combinations fail explicitly.
CUDA/compiled FP32 behavior is unverified. The library never silently registers
tokens or resizes a trained checkpoint. Checkpoint metadata preserves the training
config; weights alone do not resume epoch/step/RNG state. `InputCorruption.apply`
also accepts a validated per-row rate tensor override used by MIR.

```sh
python examples/mir_study.py --output runs/mir_plan
python examples/mir_study.py --output runs/mir_cpu --run mir
```

The example freezes CE, lambda-zero MIR, positive MIR and a double-epoch CE
control before any selected run. Clean train/calibration curves are sampled
initially and each epoch; final reporting data remains separate and selection
is fixed live. The double-epoch control matches forward-call count, not elapsed
time or identical optimizer work. A frozen equal-wall-time campaign design
requires #3/#18 pilot timing before longer comparisons. The small CPU diagnostic
does not establish a gain per minute. [Frozen contract](validation/objectives/mir/protocol.md).

## Document-aware data and evaluation

`build_batches(data, model_spec, DataSpec(...))` adapts tensor caches to the
shared loaders. Set `document_attention=True` to preserve document IDs through
packing, mask cross-document attention, reset key shifts, and ignore targets
crossing a document boundary. This changes the data/evaluation protocol and
must be recorded in experiment metadata.

For FineWeb preparation, `prepare_data(recipe.data_spec(train_tokens=...,
val_tokens=...), root=...)` accepts the data spec's token budgets. The cache
reserves the canonical full validation prefix before collecting training tokens,
even when retaining only a small validation prefix for a study run.

Use `evaluate_model` for standard validation and `evaluate_documents` for
strided or test-time-adapted document evaluation. TTT temporarily injects LoRA
into projections and the readout, trains only on the known prefix before scoring
the next chunk, and resets adapters for each document. It uses the normal model
forward path. Model modules, base weights, and gradient flags are restored on
exit, including errors. Report `evaluation_mode` alongside metrics; these
policies are not interchangeable leaderboard evaluations.

## Trajectory mixtures

`recipes.tiny_pr_102.soup_spec()` and `tiny_pr_105.soup_spec()` expose the exact
bundled six-member and nineteen-member configurations. `TrajectorySoup(spec,
model)` accumulates their block sketches after optimizer updates.
`evaluate_soup` combines member probabilities in log space and restores the
live parameters afterward. It does not average predictions by merging weights.
The fixed profiles require their complete 2850-step horizon. A scaled-down run
needs a separately defined profile, not a truncated copy of these resources.
The tracker also supports explicit initialized distributed shards.

## Backends and persistence

SDPA supports CPU/CUDA, local windows, GQA, and document masks. Select
`backend="fa3"` explicitly for the optional Hopper implementation; the `kernels`
package loads on first use. Unsupported device/dtype combinations raise instead
of silently changing semantics. A custom attention backend may be a callable
with `(q, k, v, *, window_size, document_ids) -> output`, using B,T,H,D tensors.

`ObjectiveSpec(kind="mtp", backend="fp8")` explicitly enables the pinned source
CUDA/Triton objective. It requires Hopper, optional Triton/CUDA tooling, a
50304-entry padded softcapped readout, upstream-flat target alignment, and uniform
loss reduction. The source implementation uses approximate FP8 arithmetic.
Compilation is lazy and cached per device. GPU paths require hardware validation;
CPU tests verify portable behavior and explicit unsupported-device errors.

```python
from slowrun.models.checkpoint import save_model, load_model

save_model("my_gpt.pt", model, optimizer=trainer.optimizer, metadata={"experiment": "example"})
restored = load_model("my_gpt.pt", backend="sdpa")
```

Built-in specifications round-trip via `spec.to_dict()` / `S.from_dict()`;
checkpoints store the architecture, parameters, and optional optimizer state.
Loading uses `weights_only=True`. Custom Python factories are deliberately not
pickled: instantiate that custom architecture in Python and use ordinary
`state_dict` loading. Temporary LoRA contexts cannot be saved as built-in specs.

## Validation and extension points

The tests compare eleven archived architectures with assembled models using the
same weights and FP32 dtype, including output and gradient comparisons. Other
checks cover ablations, layer independence, recurrent sharing, metadata and
document isolation, role coverage, adapters, mixtures, and checkpoint round-trips.
Archived scripts are never executed at module scope by those comparisons.

New component implementations belong in `nn`, assembly/execution in `models`,
objectives/update policies in `training`, data adapters in `data`, evaluation
protocols in `evaluation`, and named source-traced combinations in `recipes`.
Add a source comparison or an independent mathematical test with each technique.
