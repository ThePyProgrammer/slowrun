# NanoGPT Slowrun implementation execution plan

Prepared on 29 November 2026. Baseline implementation:
`93174577c98a1ca66611522c5e7334b8a2082400`.

Implement the missing techniques identified in the
[literature review](nanogpt_literature_review.md), then measure the first Tiny
Track candidates with a fixed protocol. Keep implementation correctness,
completed measurement, and demonstrated improvement as separate states. This
plan does not start training or establish a new validation-loss result.

Completed component checks and frozen diagnostic artifacts are organized in
the [validation evidence index](validation/README.md); linked issues remain the
source for current review/merge and campaign status.

## Deliverables and execution order

Each child contains its own beginner explanation,
current code flow, ordered changes, dependencies, tests, acceptance criteria,
and exclusions. Dependencies gate acceptance and live validation; independent
design and offline implementation can start earlier.

<!-- issue-index-start -->
Parent roadmap: [#1](https://github.com/ThePyProgrammer/slowrun/issues/1). Use the linked GitHub records for current completion and merge status.

| Issue | Stage | Acceptance dependencies |
| --- | --- | --- |
| [#2: Freeze reproducible Slowrun study protocols and experiment records](https://github.com/ThePyProgrammer/slowrun/issues/2) | 0 - foundation | None |
| [#3: Implement a source-traced distributed runner with portable reference validation](https://github.com/ThePyProgrammer/slowrun/issues/3) | 0 - runner implementation | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#37: Validate the distributed Slowrun baseline on eight H100 GPUs](https://github.com/ThePyProgrammer/slowrun/issues/37) | 0 - hardware benchmark prerequisite | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2), [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) |
| [#4: Add opt-in lightweight IHA head mixing with source-traced initialization and optimizer roles](https://github.com/ThePyProgrammer/slowrun/issues/4) | 1 - first Tiny candidates | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#5: Add source-compatible stochastic depth with explicit recurrence and U-Net semantics](https://github.com/ThePyProgrammer/slowrun/issues/5) | 1 - first Tiny candidates | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#6: Add deterministic training-input corruption and a corruption by MTP ablation](https://github.com/ThePyProgrammer/slowrun/issues/6) | 1 - first Tiny candidates | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#7: Add document-local right-to-left training augmentation with explicit direction conditioning](https://github.com/ThePyProgrammer/slowrun/issues/7) | 2 - sequence augmentation | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#8: Add document-local Fill-in-the-Middle training transforms with audited control-token accounting](https://github.com/ThePyProgrammer/slowrun/issues/8) | 2 - sequence augmentation | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#9: Implement two-pass masked-input regularization as an explicit objective composition](https://github.com/ThePyProgrammer/slowrun/issues/9) | 2 - longer-budget objectives | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2), [#6](https://github.com/ThePyProgrammer/slowrun/issues/6) |
| [#10: Add calibrated probability ensembles across independent checkpoints and trajectories](https://github.com/ThePyProgrammer/slowrun/issues/10) | 2 - ensemble infrastructure | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#11: Implement bounded hyperparameter transfer and model epoch ensemble budget allocation studies](https://github.com/ThePyProgrammer/slowrun/issues/11) | 3 - compute allocation | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2), [#10](https://github.com/ThePyProgrammer/slowrun/issues/10) |
| [#12: Add training-time attention-window schedules while preserving batch and evaluation contracts](https://github.com/ThePyProgrammer/slowrun/issues/12) | 2 - runtime and context | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#13: Implement same-corpus teacher student distillation with provenance and cost accounting](https://github.com/ThePyProgrammer/slowrun/issues/13) | 2 - teacher baseline | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#14: Add early perturbed-teacher distillation with matched clean-distillation controls](https://github.com/ThePyProgrammer/slowrun/issues/14) | 3 - November research extension | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2), [#13](https://github.com/ThePyProgrammer/slowrun/issues/13) |
| [#15: Implement cached entropy-guided input dropout with matched random-mask controls](https://github.com/ThePyProgrammer/slowrun/issues/15) | 3 - targeted regularization | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2), [#6](https://github.com/ThePyProgrammer/slowrun/issues/6) |
| [#16: Implement a reference-checked Functional-SAM training strategy distinct from meta-gradients](https://github.com/ThePyProgrammer/slowrun/issues/16) | 3 - optimization research | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#17: Add experimental fixed parameter sparsity with explicit Muon and weight-decay semantics](https://github.com/ThePyProgrammer/slowrun/issues/17) | 3 - separate architecture study | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) |
| [#18: Run and publish the preregistered Tiny candidate ablations with full completion evidence](https://github.com/ThePyProgrammer/slowrun/issues/18) | 4 - live evidence | [#2](https://github.com/ThePyProgrammer/slowrun/issues/2), [#3](https://github.com/ThePyProgrammer/slowrun/issues/3), [#37](https://github.com/ThePyProgrammer/slowrun/issues/37), [#4](https://github.com/ThePyProgrammer/slowrun/issues/4), [#5](https://github.com/ThePyProgrammer/slowrun/issues/5), [#6](https://github.com/ThePyProgrammer/slowrun/issues/6) |
<!-- issue-index-end -->

On 2026-12-02 the user explicitly requested separating unavailable H100 testing
from implementation. #3 owns the portable runner; #37 owns the unchanged hardware
protocol/full-baseline evidence and natively blocks #18. The
[original #3 record](https://github.com/ThePyProgrammer/slowrun/issues/3#issuecomment-7356020010)
preserves its pre-split acceptance criteria. No GPU validation is claimed, and the
parent's hardware/live gates remain open.

### Stage 0 Establish a reproducible baseline

Extract the composable notebook's study recording into reusable protocol and
artifact tooling. Keep all current source-fidelity differences visible, including
global batch, optimizer precision, schedule horizons, target alignment, and
candidate selection. The protocol issue owns accounting; it does not imply that
the generic Trainer is distributed.

Add an opt-in distributed runner as a distinct implementation. Begin with a
correct synchronized update, validate it against a single-process global-batch
reference, then measure actual H100 execution. Explicitly handle MTP's use of
`forward_features` and `head`, which differs from ordinary model `forward`
dispatch. A wrapper that exposes eight ranks without synchronizing the intended
gradients does not satisfy this requirement.

Gate: protocol/schema regression tests pass, a fixed-text diagnostic learns, and
the distributed baseline has the hardware evidence required by #37. The portable
implementation in #3 can complete independently of that deferred hardware work.
CPU/Gloo tests establish a narrower correctness claim; GPU evidence remains open
until measured. Source-record reproduction is a separate claim from runner
correctness and must state remaining differences.

### Stage 1 Implement the first Tiny candidates independently

Start with lightweight IHA projection mixing, stochastic depth, and input
corruption. Default each feature off and preserve frozen recipes. Review and
merge each independently after its own reference/invariant tests and fixed-text
learning diagnostic pass.

For IHA, implement the accepted Slowrun projection-mixing parameterization and
trace its initialization and parameter roles. Do not describe it as the full
pseudo-head expansion from the paper. For stochastic depth, freeze exactly which
residual update is suppressed and how masks behave under recurrence and U-Net
skips. Computing a block before masking its output does not save its computation.

For corruption, change input copies while preserving original targets and batch
metadata. Protect special tokens and use tokenizer vocabulary IDs rather than
padded readout entries. Separate a single corrupted pass from MIR's two-pass
objective. Register the replacement-by-MTP factorial before comparing results.

Gate: each feature has an independently checked numerical reference or exact
invariants, a disabled baseline comparison, serialization coverage, and a
recorded learning diagnostic. This gate establishes functional capability; it
does not establish GPU throughput or a FineWeb improvement.

### Stage 2 Build the remaining composable methods

Keep right-to-left and Fill-in-the-Middle transforms separate, with document-local
reordering, regenerated labels, and explicit control-token accounting. A shared
transform interface is useful; neither feature should silently enable the other.

Build MIR on input corruption with an explicit clean-plus-corrupt CE sum. Add
window schedules independently of sequence length, batch size, recurrence
count, or the final evaluator. Use a separate independent-checkpoint ensemble
API rather than changing frozen trajectory-soup profiles.

Implement a clean same-corpus teacher/student baseline before adding perturbed
teachers. Record teacher training and inference costs, vocabulary equivalence,
and cache/checkpoint provenance. An externally pretrained teacher cannot
establish a result learned exclusively from the permitted 100M tokens.

Gate: each child meets its stated portable implementation and diagnostic
criteria. Unsupported combinations must fail clearly. Do not infer that every
new method composes with FP8, AMP, meta-gradients, recurrence, or document masks
without tests of the relevant contracts.

### Stage 3 Develop the larger research extensions

Use independent ensemble scoring for bounded size/epoch/LR/decay/ensemble
allocation studies. Fit local transfer trends and distinguish suggested
allocations from executed results. Published coefficients do not replace checks
of optimizer units, batch accounting, and measured runtime.

Add teacher perturbations after clean distillation; add targeted entropy dropout
with a versioned scorer/cache and matched random-mask control. An embedding-input
path may be shared, while the teacher and entropy methods remain independently
reviewable. Preserve causality and guard against input blending that reveals the
token being predicted.

Keep Functional-SAM and fixed sparsity in isolated changes. The existing
support/query descent adaptation is a different algorithm from Functional-SAM.
Sparse masks require explicit decisions about Muon momentum, orthogonalization,
variance, cautious decay, shared parameters, and checkpoint restoration.

Gate: source/reference derivations, numerical/invariant tests and fixed-text
diagnostics meet the individual issue criteria. Longer-budget live gains remain
unmeasured unless a separate bounded study has actually run. Sparse dense-matmul
execution does not earn sparse-kernel speed claims.

### Stage 4 Run the first Tiny campaign

After the runner and first candidates meet their prerequisites, freeze and execute
the campaign issue's two stages. Screening uses calibration data and one paired
seed to select at most one candidate per first-wave family. Confirmation uses at
least three fixed paired seeds and untouched report data. Keep screening cost,
all failed runs, and reused baselines in the ledger.

The initial screen covers IHA, stochastic-depth maxima 0.025/0.05/0.1, and
replacement rates 0/0.05/0.15 crossed with CE/current MTP. Baselines are matched to
the relevant objective; do not attribute the effect of turning MTP off to input
replacement. Keep feature combinations out of the initial isolated comparisons.

Report equal-update and fixed-time comparisons separately. Tiny timing uses one
8xH100 node with a 900-second training limit and explicit timer boundaries;
separately report compilation, evaluation/selection, and total wall time. Record
the actual conventions accepted upstream before a submission.

Promotion requires negative mean paired next-token CE delta and an upper endpoint
below zero for the preregistered 95% seed-level paired confidence interval, with
every fixed-time run within the cap. The interval is empirical uncertainty, not a
certified generalization bound. An inconclusive result cannot be promoted by
changing the rule after observing it. A properly executed negative study can
complete; missing required runs keep the campaign open.

## Protocol to freeze before live validation

Record these in a versioned, hashed manifest before each stage:

- Baseline/candidate code commits and dirty diff hash; complete resolved specs.
- Dataset/tokenizer revisions, cache hashes, document boundaries, train,
  calibration and report identities, and any held-out training data.
- Fixed seed lists and RNG policy for ranks, packing, corruption and repeated
  passes; complete schedule and optimizer horizon, including warmdown.
- Hardware, world size, precision, parameter/state dtypes, attention/objective
  backend, global tokens/update and accumulation policy.
- Authorized resource ceiling, timer boundaries, warmup/compilation policy,
  candidate selection, validation cadence and explicit abort rules.
- Primary metric of next-token CE in nats/token, separate BPB definition,
  valid-target counts, tolerances, confidence-interval computation and promotion
  rules. Never compare auxiliary MTP training loss with next-token CE.

The planning work does not choose an unknown GPU allocation or authorize a live
campaign. Before execution, record the actual available budget. Stop on budget
exhaustion, OOM, nonfinite loss or invalid protocol and retain the failure record;
a conservative stop is not useful learning evidence by itself.

CPU FP32 reference comparisons initially use `rtol=1e-5, atol=1e-6`; exact mask,
target-count and restoration invariants require exact agreement. Freeze
GPU/backend tolerances before their comparisons. If tolerances or study choices
must change, retain the old protocol and create a new version before new data
collection. Do not silently change issue acceptance criteria.

## Completion evidence and issue lifecycle

Every child closes only after its own scope has evidence. Record code commits,
commands, numerical checks, diagnostic histories, artifact hashes and actual
durations in the GitHub record, with all four resolution sections required by
[AGENTS.md](../AGENTS.md). Preserve original criteria and explain changed behavior
with a before/after event table. Clearly identify local-only artifacts.

The parent remains open until all blocking implementation criteria, distributed
baseline evidence and the first Tiny campaign are complete. Its final matrix must
separately identify implementation, portable tests, GPU tests, live comparisons,
and any demonstrated gains for each family. Later regressions must be described
against the validated revision rather than retroactively rewriting history.

Longer-budget full effectiveness campaigns and deferred architectures are not
implicitly complete when their portable features work. Link any later study
issues after checking for duplicates. There is no requirement to achieve a new
record to report an honest negative finding.
