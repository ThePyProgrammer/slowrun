# Masked-input regularization contract (version 1)

Recorded before implementation and saved diagnostics for issue #9. Baseline main:
`9e7dedda9009856d05d98781d1093fda8f00f867`. Freeze clean implementation revision,
resolved configs, data identities, schedule, environment and budgets before runs.

## Source and explicit choices

[Xu et al., arXiv:2606.06888v2, section 3.2](https://arxiv.org/html/2606.06888v2)
defines a clean next-token loss plus lambda times next-token loss on masked
inputs, with one uniform mask ratio sampled per sequence. Follow that loss sum,
not a convex average or diffusion objective. Source starting points lambda0.4
and rates0..0.5 are diagnostic settings, not locally tuned recommendations.
This is original code using the existing #6 corruption primitive, not a source
training-run reproduction or a claim about the paper's empirical gains.

Add immutable `MIRSpec` to `ObjectiveSpec.mir`, default None: real vocabulary,
existing mask token, declared protected IDs, nonnegative lambda weight, finite
0<=min_rate<=max_rate<=1 and explicit seed. Reuse CorruptionSpec validation and
InputCorruption with a validated per-row rate override. The mask token must be
an existing protected logical-vocabulary ID, never a padded head slot. The caller
registers vocabulary; no automatic trained-checkpoint resize. Recorded studies
require zero byte count for the mask token; preserve config in checkpoint metadata.

Rate sampling uses isolated CPU FP32 generators with a versioned SHA-256 domain
derived from (seed, rank, epoch, optimizer-attempt step, microbatch stream).
Selection uses the existing corruption seed in a separate stream. Rates and
masks therefore do not consume model RNG or depend on validation calls. Sample
one rate per packed input row, then independent Bernoulli decisions per eligible
position. Keep #6's conservative exclusions: protected input IDs, ignored-target
positions, false loss masks and negative document IDs. Clone only masked inputs;
both branches retain identical original targets, positions and causal/doc masks.

For positive lambda, prepare noise then execute clean CE followed by masked CE;
both branch graphs contribute to one total backward/optimizer update. Each branch
uses the same valid-target mean and accumulation fraction. No inverse mask-rate
scaling, no division by 1+lambda, and no change to the clean evaluator. Models
with dropout/stochastic depth draw their ordinary randomness independently on
the two sequential forwards; no RNG reset or shared-dropout promise.

Lambda zero delegates directly to ordinary CE: one forward, no rate/mask RNG,
no second model call and exact output/gradient/update/global-RNG behavior. Validate
declared configs even when lambda is zero. First scope is Torch CE with FP32
parameters/precision; reject MTP/FP8/autocast, meta-gradient training and separate
single-pass corruption with configured MIR. No implicit FIM/R2L composition;
recorded protocols and Trainer.fit reject those combinations. Recurrent models
can use the same active passes on both branches; their work is counted twice.
CUDA/compiled FP32 paths are unverified, not benchmark evidence.

Notify the observer for each actual branch invocation, so forward/backprop token
visits include auxiliary work while original microbatch presentations/targets
are counted once. Record raw clean/masked CE, weighted contribution/total,
per-row sampled rates, rate/mask seeds, eligibility/realized masks and per-branch
forward+loss durations. Whole-step timing includes backward/update; branch timing
does not. Synchronize CUDA timing if used; CPU is the only diagnostic backend.

Add opt-in frozen clean learning curves: initial and per-epoch live-weight clean
training CE plus independent calibration CE, never final-report data. The callback
must not mutate model/loader state. Record evaluation time inside fit/wall budgets
and separate curves artifact; selection remains fixed live. Curves can show
learning or overfitting, but overfitting/improvement is not required to occur.

## Frozen acceptance rules

- Manual two-forward FP32 reference: same weights, inputs/masks, document IDs,
  ignored targets and loss masks; total loss and parameter/input gradients at
  rtol=1e-5, atol=1e-6. Verify the unnormalized sum, including zero mask rate.
- Lambda0 matches CE exactly with one forward and no rate/mask generator calls,
  matching gradients, optimizer updates and global RNG with dropout enabled.
- Input/target aliases and metadata remain untouched. Per-row rates obey bounds;
  identities repeat independently of validation/global RNG, with distinct rank/
  epoch/step/stream identities. Rate override validates shape/range and fixed
  zero-rate overrides create no mask RNG.
- Accumulation/partial groups normalize both branches by actual valid targets;
  manual whole-step reference matches updates/gradients. Observer counts and
  recurrent forward/backprop visits match actual branch calls. Unsupported
  objective/precision/meta/corruption/data combinations fail explicitly.
- Config/legacy codec and checkpoint provenance round trips; all previous default
  recipes/behavior retained. Run full offline suite plus meaningful invariants.
- Freeze four CPU authored-text cells: CE, MIRlambda0, MIRlambda0.4/rates0..0.5,
  and a CE double-epoch control with matched forward-call count. Extend the common
  byte vocabulary to257 with protected mask256/zero bytes. Shared width32/depth2/
  context16, batch2/accumulation2, seed42, common optimizer/schedule/data/evaluator,
  fixed live selection. Standard cells use six epochs; equal-pass CE uses twelve.
- Before saved runs, freeze a hash-bound manifest with equal-update/equal-pass
  groups and an equal-wall-time campaign design. Actual longer-budget equal-wall
  comparison requires #3/#18 pilot timing and frozen feasible horizons; budget
  interruption is never relabeled completed or silently retuned.
- Execute only CE and positive MIR as two readiness diagnostics, each completing
  its finite schedule within a 60-second boundary-checked wall budget. Both must
  have final clean forward training CE below initial; no held-out advantage or
  gain per minute is required/claimed. Lambda0/equal-pass cells stay unexecuted.
- Freeze curve interval=1 epoch, score train+calibration initially/per epoch,
  keep final report separate, save seven curve points per six-epoch run and plot
  the measured curves. Record sampled rates, branch losses/costs, actual forward
  calls and tokens; recompute every protocol/checkpoint/artifact hash.

Any changed tolerance or replacement diagnostic needs a new version before
execution. GPU/FP8/MTP/meta/combined-method effectiveness, exact training resume
and a Tiny gain are excluded. #18 owns actual paired target-hardware comparisons.
