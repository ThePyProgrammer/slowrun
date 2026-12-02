# Before testing a Tiny Track implementation

The composable API lets you combine techniques from the archived Tiny Track
scripts. A recipe is a starting point for an experiment: building its model does
not recreate the complete submitted run. Architecture, training, data,
evaluation, and execution all contribute to the result.

This guide explains what to check, why it matters, and how to progress from a
small local test to a meaningful Tiny Track comparison. Read the
[building guide](building_gpts.md) for API usage and the
[source collection](../scripts/README.md) for pinned originals and hashes.

Implementation notes below describe this repository as reviewed on 2026-11-29.
The distributed-runner capability notes were updated on 2026-12-02.
They distinguish implemented components, known behavioral differences, and
hardware paths that still need validation.

## Decide what your test should establish

| Test | What it can establish | What you still need |
| --- | --- | --- |
| Small CPU smoke test | Shapes work, losses are finite, gradients flow, components compose | Evidence of learning, source fidelity, GPU performance |
| Controlled ablation | The effect of one change under a specified local protocol | Evidence that it helps under the Tiny Track budget |
| Source reproduction | A pinned script's experiment has been matched closely enough to compare its result | Explicit accounting for remaining differences and run variability |
| Proposed Tiny Track result | An implementation improves the benchmark under its accepted protocol and budget | Reproducible artifacts and the maintainers' review |

As checked on 2026-11-29, the upstream project specifies 100M FineWeb training
tokens and caps the Tiny Track at one 8xH100 node for 15 minutes. Consult the
[upstream README](https://github.com/qlabs-eng/slowrun#tiny-track-15-minutes)
before a submission. The rest of this guide contains implementation advice;
it does not define additional track rules or settle which costs may be excluded
from the official timer.

For a controlled ablation, keep the baseline and changed run comparable: same
data, initialization policy, optimizer, update budget, and evaluator. For a
fixed-time benchmark, a faster implementation may legitimately perform more
updates. Record both updates and time so you can distinguish better learning
per update from better throughput.

## What the composable framework preserves and changes

The builder contains the architecture techniques represented by the collected
recipes, including activation choices, attention modifiers, U-Net skips, and
shared recurrence. The original files in `scripts/` remain the source of truth
for each submitted experiment. Adjacent snapshots contain cumulative changes;
their leaderboard score difference is not automatically an isolated ablation.

| Area | Current library behavior | Consequence before comparing results |
| --- | --- | --- |
| Architecture | Source-traced recipes and replaceable components; small FP32 parity checks cover eleven archived architectures | Check the complete spec, initialization, parameter layout, and training behavior for your chosen source |
| Distributed execution | The generic `Trainer` runs on one device; the opt-in [source-traced distributed runner](distributed_runner.md) implements optimizer-owned gradient synchronization and sharded state | CPU/Gloo references cover a bounded subset; eight-H100/NCCL/FA3/FP8/compile performance and source-score reproduction remain unvalidated |
| Optimizer and precision | Portable Muon/AdamW uses FP32 states and per-parameter updates; source kernels use different batching and precision policies | Equal optimizer names and learning rates do not guarantee equal updates |
| Attention and objectives | SDPA/Torch are portable defaults; optional Hopper FA3 and fused FP8 MTP are implemented but hardware validation remains outstanding | Test the actual selected GPU path before trusting its numerics, speed, or memory use |
| Batches and schedules | Accumulation defaults to one; the Trainer derives update counts from its batch source | A recipe does not automatically preserve the source global batch or schedule horizon |
| Meta-gradient | Support/query adaptation is available, including with accumulation | Source gating, plastic parameter selection, and adaptation policies need separate matching |
| Document evaluation and TTT | Explicit document masks, strided scoring, and prefix-only LoRA adaptation are available | These can change the evaluation protocol; our TTT loop is not a literal port of PR #67's evaluator |
| Averages and mixtures | EMA, recency-weighted parameter averages, and frozen probability-mixture profiles are available | Candidate selection, evaluation cadence, and original timing orchestration are not reproduced automatically |
| Checkpoints and run tooling | Built-in architecture/weights and optional optimizer state can be saved | Original checkpoints need conversion; complete deterministic training resume and original run automation are not provided |

The difference between **implemented** and **hardware-validated** matters. The
separate distributed runner now implements the source-style collective/update
path; its exact limits are in the linked guide. Optional GPU backends exist, but
successful CPU tests do not validate their execution or throughput on H100s.

## Check that the model means what you think it means

Start with `recipe.model_spec()`, `recipe.source`, and `model.describe()`.
Keep the full spec rather than recording only a label such as "SwiGLU + XSA."
In particular, inspect:

- Width, depth, head dimensions, vocabulary padding, hidden-dimension rounding,
  tied weights, and readout softcapping. Small synthetic examples with a
  128-token vocabulary are not text-training configurations.
- RoPE fraction and coordinate convention; Q/K normalization, epsilon and affine
  parameters; and the order of key shifts, XSA, and head gates. Equal output
  shapes do not make these operations interchangeable.
- Initialization and learned residual/input mixing. A zero-initialized sigmoid
  gate initially scales its input by 0.5; a zero XSA coefficient initially leaves
  its input unchanged.
- Recurrence's shared parameters, number of passes, backpropagated passes, and
  transition schedule. Reusing a block increases compute without increasing its
  parameter count. Check evaluation pass counts too.
- Optimizer roles. Each trainable parameter should appear exactly once in the
  intended group, with the intended LR and weight decay. Custom components and
  tied embedding/readout weights deserve particular attention.

The parity tests compare mapped source weights at small FP32 shapes, including
outputs and selected gradients. They do not establish identical initialization,
optimizer trajectories, training-mode dropout, mixed-precision behavior, or
source-sized GPU performance. For a new component, compare its outputs,
gradients, and an optimizer update against an independent reference before a
long run. Avoid importing the archived programs directly: they execute training
setup at module scope.

## Match the data and count optimizer updates

"100M tokens" identifies a budget, not a dataset fingerprint. Record the
dataset revision, tokenizer, token-cache hashes, train/validation split,
document boundaries, and shuffle policy. Matching token counts with different
documents is a different experiment.

The library's FineWeb preparation reserves the canonical full 10M-token
validation prefix before collecting training data, even if you retain only a
smaller validation prefix for a study run. Preserve that split policy when
scaling up. Pin the dataset revision or record enough cache provenance to
identify exactly what was used. Check for training/validation overlap after
custom preprocessing.

For full rectangular microbatches, nominal tokens per optimizer update are:

```text
tokens_per_update = per_device_batch * sequence_length * world_size * accumulation_steps

32 sequences * 2048 tokens * 8 GPUs * 1 accumulation step = 524288 tokens
16 sequences * 2048 tokens * 8 GPUs * 2 accumulation steps = 524288 tokens
32 sequences * 2048 tokens * 1 GPU  * 8 accumulation steps = 524288 tokens
```

The pinned current script targets 524288 tokens per update. The composable
training spec defaults to `accumulation_steps=1`, and the generic Trainer does
not synchronize gradients across devices. The third example matches a nominal
batch count on one GPU; it does not recreate the distributed algorithm or its
runtime. Accumulation can also change which meta-gradient path runs.

Distinguish unique training tokens from repeated token presentations. Multiple
epochs reuse the fixed training corpus. Log microbatches, optimizer updates,
processed input tokens, and valid loss targets separately. Padding, ignored
document transitions, and a partial final accumulation group can make the
actual count differ from the rectangular calculation. Recurrence adds passes,
and MTP adds prediction offsets; neither creates more unique training data.

`Trainer.fit` normally uses
`ceil(number_of_microbatches / accumulation_steps)` updates per epoch. Its
planned schedule horizon is that count times the configured epochs. An explicit
`steps_per_epoch` means optimizer updates, not microbatches. `max_steps` stops
early without redefining the planned horizon: a short smoke run need not reach
the end of LR warmdown, MTP annealing, or the recurrence transition.

When reproducing a source, match tail handling, document order, global batch,
total updates, warmdown, weight-decay phases, and recurrence transitions. An
"epoch" can change meaning when the loader changes. Verify EMA update indexing
and snapshot cadence as well as their nominal intervals.

## Match the training rule, including numerical details

Separate three questions: are the equations equivalent, is the numerical
implementation close enough, and does it have comparable throughput?

The portable optimizer and original fused/distributed optimizer can differ in
state dtype, rounding, matrix update batching, and reductions. Original GPU
scripts also use parameter dtype policies that differ from the builder's FP32
default. Autocast does not make FP32 parameters and BF16-stored parameters
identical. Normalization with a dtype-dependent epsilon can further change
behavior. Record parameter, activation, optimizer-state, and loss precision.

For meta-gradient training, check support/query partitioning, the plastic
parameter subset, temporary-step normalization, adaptation distance, and gradient
weighting. The pinned current source enables its meta-gradient branch only when
gradient accumulation is one; the generic Trainer can apply it across accumulated
batches. The source also exposes LR-scaled adaptation and parameter-selection
choices that the generic policy does not fully reproduce. **Both implementations
restore temporarily adapted parameters before the outer optimizer update.** The
existence of a support/query step alone does not establish equivalent updates.

For MTP, match prediction offsets, weights, annealing, vocabulary normalization,
and target alignment. `upstream_flat` follows flattened source alignment;
document alignment restricts offsets to rows and, when supplied, document IDs.
Switching alignment is a methodological change. The training objective includes
auxiliary predictions; evaluate next-token CE separately rather than comparing
the MTP training loss to leaderboard validation loss.

The optional fused FP8 objective has explicit restrictions, including Hopper,
the padded 50304-entry softcapped readout, upstream-flat alignment, and uniform
loss reduction without ignored targets or a loss mask. It uses approximate
arithmetic. Test a supported configuration deliberately; a successful portable
Torch run does not establish fused-path parity.

## Keep evaluation protocols separate

Always record the evaluator, context length, stride, scored targets, document
policy, and checkpoint being evaluated. Changing any of these can improve a
number without improving the trained model.

| Evaluation choice | What changes |
| --- | --- |
| Fixed chunks | Context is cut at the chosen chunk boundaries |
| Document-aware masks | Cross-document attention and boundary targets can be removed; key shifts reset at boundaries |
| Strided documents | Overlapping context changes the available history and scoring windows |
| TTT | Adapter parameters learn from already observed validation prefixes before later predictions |
| Probability mixture | Several trajectory members contribute to each predicted distribution |

Use the same protocol for baseline and candidate. Preserve input/target shifting
and count each intended target once; overlapping context should not silently
duplicate scored targets. Compare aggregated losses, token counts, and byte
counts, rather than just the final rounded score. Small validation subsets are
useful for debugging but should be identified as subsets.

`LossMetrics` computes token CE as the sum of losses over non-ignored targets
divided by their count. BPB uses the loss sum for targets with positive tokenizer
byte counts, divided by `ln(2)` times their total bytes. Zero-byte special tokens
therefore affect CE but do not contribute to BPB's numerator or denominator;
targets marked `-1` contribute to neither metric. Match the byte lookup table
and masking when comparing BPB. A CE value and a BPB value are different units.

### Understand what our TTT implements

Our document evaluator freezes the base model, inserts LoRA adapters, and starts
fresh adapters and optimizer state for each document. Before scoring the next
chunk, it can take gradient steps on next-token pairs wholly inside the known
prefix. Dropout stays in evaluation mode while adapter gradients are enabled.
Base modules and gradient flags are restored when evaluation exits.

There are two independent safeguards: a causal attention mask prevents looking
ahead within a forward pass, and the adaptation loop must never use an unscored
future target to update adapters. Causality of attention alone cannot prevent
leakage through an optimizer update. Resetting state between independent
documents is another part of the protocol.

Our loop can repeatedly adapt on a recent prefix. The archived PR #67 evaluator
instead scores a chunk and then adapts on that chunk. Adapter targets,
hyperparameters, and batching also differ. Treat our implementation as an
explicit prefix-only TTT policy, not a reproduction of that reported score.
Compare frozen strided evaluation with TTT under the same scoring windows to
isolate adaptation, and report its additional compute.

The [PR #67 discussion](https://github.com/qlabs-eng/slowrun/pull/67) explicitly
distinguishes changes to evaluation from improvements counted as records.
That discussion is useful context, not a blanket authorization to submit
changed evaluators as standard Tiny Track results.

### Know which weights or predictions you are evaluating

The Trainer's built-in validation evaluates the live model. Calling
`parameter_averages()` returns EMA and any late recency-weighted parameter
average; it does not automatically select, install, or score the best candidate.
The late average weights snapshots by recency, so do not describe it as a uniform
parameter average. Evaluate named candidates explicitly and restore live weights
before further training.

A parameter average and a probability mixture are different operations:

```text
parameter average: build one model using averaged weights, then predict
probability mixture: predict with each member, then combine their probabilities
```

The bundled [PR #102](../src/slowrun/recipes/soup_102.json) and
[PR #105](../src/slowrun/recipes/soup_105.json) profiles preserve their fixed
mixture configurations and require the complete 2850-update horizon. Matching
that horizon is necessary, but the same coefficients on a different training
trajectory do not reproduce the source result. The generic Trainer also does
not automatically recreate all source choices about disabling intermediate
validation or collecting other averages during soup runs.

Separate selection data from final reporting data. Repeatedly choosing mixture
members, weights, checkpoints, or hyperparameters on the reported validation set
can make improvements reflect selection on that set. Record how candidates were
chosen, any training holdout, and the search cost. Inspect the different selection
histories in [upstream PR #102](https://github.com/qlabs-eng/slowrun/pull/102) and
[PR #105](https://github.com/qlabs-eng/slowrun/pull/105) before interpreting their
results. A training holdout also changes the data available for optimization.

## Progress from a local test to a benchmark

1. **Check the plumbing on CPU.** Run the offline example and relevant tests.
   Inspect shapes, parameter roles, finite losses/gradients, and serialization.
   Synthetic independent random inputs/targets test execution; they do not test
   language learning.
2. **Check learning on a small fixed text batch.** Use correctly shifted targets,
   simplify regularization where needed, and verify that the model can reduce
   the loss. Keep this diagnostic configuration separate from the benchmark.
3. **Check the change against a reference.** Use matched weights and inputs for
   outputs, gradients, and updates. Include document boundaries, masks, or
   recurrent passes if your change touches them.
4. **Check the target GPU path.** Test source-sized shapes, chosen precision,
   attention backend, objective, memory use, and compilation. Validate each
   optional backend before combining them. Check distributed synchronization
   if using your own distributed runner.
5. **Establish a measured baseline.** Run the chosen source or a documented
   matched baseline on the intended hardware and data. Then change one thing.
   Keep seeds paired where practical; repeat promising experiments to estimate
   variability. One small gain from one seed is weak evidence.
6. **Run the budgeted comparison.** Use the accepted evaluator and timing
   convention, preserve the complete experiment record, and report both the
   score and compute costs. Label deliberate departures as new methods.

Existing offline entry points, from the repository root:

```sh
python examples/build_gpt.py --recipe tiny_current --steps 4
python -m unittest discover -s tests -v
```

Measure training, compilation/warmup, validation, averaging, mixtures, and TTT
separately, alongside total wall time. GPU work is asynchronous: use appropriate
synchronization or CUDA events around measured regions. Record cold compilation
and optional backend downloads as well as steady-state execution. Document the
exact boundaries of the claimed benchmark timer and check them against current
upstream expectations. Additional evaluation and selection are real work even
when listed separately from training time.

## Keep an experiment record

Save the resolved model spec (`model.spec.to_dict()`), all training/data/runtime/
evaluation settings, and intentional deviations from the source. A compact
record can follow this outline; it is a documentation template, not a runner
configuration format:

```yaml
purpose: smoke-test | controlled-ablation | reproduction | proposed-result
code: {commit: ..., dirty_patch: ..., source_recipe: ..., source_commit: ...}
change: ...
known_source_differences: [...]
seeds: {initialization: ..., data: ..., adapters: ...}
data: {revision: ..., tokenizer: ..., cache_hashes: ..., split_policy: ...}
budget: {unique_train_tokens: ..., processed_input_tokens: ..., valid_targets: ...}
batch: {per_device: ..., context: ..., world_size: ..., accumulation: ...}
updates: {planned: ..., completed: ..., skipped: ..., epochs: ...}
hardware: {gpu: ..., count: ..., software_versions: ...}
numerics: {parameter_dtype: ..., amp: ..., optimizer_states: ..., backends: ...}
configuration_files: {model: ..., training: ..., data: ..., runtime: ..., evaluation: ...}
evaluation: {mode: ..., stride: ..., checkpoint_kind: ..., tokens: ..., bytes: ...}
selection: {candidate_policy: ..., selection_split: ..., search_cost: ...}
metrics: {next_token_ce: ..., bpb: ...}
seconds: {compile_warmup: ..., training: ..., evaluation: ..., adaptation: ..., wall: ...}
artifacts: {logs: ..., checkpoints: ..., environment: ...}
```

`save_model` stores built-in architecture, weights, dtype, supplied metadata, and
optionally optimizer state. `load_model` restores the model, not the entire
training session. Exact resume additionally needs loader position/order, RNG
states, scheduler/update position, scaler state, EMA/average accumulators, and
any soup trajectory state. Treat a fresh process loaded with weights as a new
continuation unless you have explicitly restored those pieces. Source `.pt`
files also require parameter-name/layout conversion; there is no general
original-checkpoint importer.

## Before spending the full run budget

- [ ] I have a pinned source and can name my intended change and remaining differences.
- [ ] My tokenizer, train/validation split, cache hashes, and scored targets match my claim.
- [ ] My global batch, actual update counts, schedule horizon, and recurrence policy are explicit.
- [ ] Optimizer roles, initialization, numerics, and any meta-gradient policy have been checked.
- [ ] My chosen GPU backend and any distributed runner have been exercised on the target hardware.
- [ ] Baseline and candidate use the same evaluator; TTT, mixtures, and selection are identified.
- [ ] Compilation, training, evaluation, adaptation, and total wall time can be accounted for.
- [ ] I can recover the resolved configuration, logs, model artifacts, and limitations from the run record.

For code-level follow-up, the main implementation entry points are
[the Trainer](../src/slowrun/training/trainer.py),
[data assembly](../src/slowrun/experiment.py),
[standard evaluation](../src/slowrun/evaluation/composable.py),
[document/TTT evaluation](../src/slowrun/evaluation/documents.py), and
[metric accumulation](../src/slowrun/evaluation/metrics.py).
