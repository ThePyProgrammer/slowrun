# Bounded allocation and transfer contract (version 1.1)

Version1 was preregistered for issue #11 before implementation. Version1.1
clarifies numerical boundary repair and existing per-cell report behavior before
any saved training diagnostics; it changes no grid, budget or promotion threshold.
Baseline: merged main `1a8d48e1cfbdc471f65b804b578b86651bd9093c`.
Freeze the clean implementation revision and all resolved training protocols
before executing any new cell. Frozen training cells keep their own #2 contracts.

## Source and chosen scope

[Baron et al., sections 4–6 and appendix B.3](https://arxiv.org/html/2610.37842v1)
jointly tune learning rate and decay, transfer hyperparameters across scales,
and allocate compute across size, repetitions and ensemble members.
[Author code](https://github.com/qlabs-eng/data-constrained-scaling) provides
training, scoring and scaling-law fitting. Its effective-LR parameterization,
parameter exclusions and optimizer/schedule differ from this portable library.
Do not copy coefficients or reported gains. This implementation uses local,
bounded fits and exact enumeration of an explicitly finite candidate set; it
does not reproduce the paper's large nonlinear scaling law or GPU experiments.

Tune the library's positive OptimizerSpec.lr_multiplier and nonnegative
weight_decay jointly on a Cartesian grid at each fitting rung (a model/epoch
pair). Select the minimum calibration CE, tie-breaking by candidate ID. Fit
log(lr_multiplier) and log1p(weight_decay / 0.1) with affine least squares in
log(total_parameters / reference_parameters), log(epochs / reference_epochs).
Require four distinct fitting rungs, rank3 and finite coefficients. Signed log
slopes are legitimate; physical LR must be positive and decay nonnegative.
Snap prescriptions to the declared joint grid using squared distance in these
two coordinates, with deterministic ties. Reject out-of-range size/epochs or
hyperparameter predictions; never extrapolate. Repair at most1e-12 absolute
regression roundoff at a declared LR/decay boundary, recording continuous values.

Count unique parameters exactly with metadata-only models, including embeddings,
padding and tied aliases once; preserve caller RNG. This is total parameter count,
not the paper's non-embedding count. Reject count/unit declarations that differ
from resolved built-in model specs. Approximate dense training FLOPs are
6 * total_parameters * input_presentations * recurrent_passes * objective_forwards;
explicit teacher/auxiliary FLOPs are additional. This is a cost proxy, not an exact
kernel-operation count. Counts distinguish source tokens, repeated input visits,
valid targets and optimizer updates. First saved diagnostic is plain CE,
single-pass CPU FP32 SDPA; unsupported features must not silently earn free work.

Fit measured per-member complete wall seconds (including study preflight,
training, scoring/checkpoints and final artifact serialization) with nonnegative
least squares on [1, approximate_dense_FLOPs / reference_FLOPs]. Enumerate active
sets exactly for these two coefficients; reject negative physical cost
coefficients, insufficient data/rank, incompatible units/hardware/recipe
contracts and out-of-range work. Record residual MAE and maximum absolute
residual. Prediction plus the latter is an empirical reserve, not a certified
upper bound. Explicit inference/selection/serialization/communication/teacher
seconds are added where present; no unsupported contribution is assumed free.

Fit a separate local affine loss surrogate on [1, log(N/N0), log(R/R0), 1-1/M]
using calibration scores for jointly tuned rungs and M=1/2. Require full rank,
finite nonnegative predicted CE and in-range N/R/M. Loss slopes may be signed;
never require a benefit from epochs or ensembles. Retain residual uncertainty
as empirical errors, not confidence intervals or generalization guarantees.
Calibration-only typed observations/fitting APIs reject report roles before
accessing values; held-out rung observations cannot enter fitted models or the
extra-cost estimates. The existing #2 runner reports each predeclared live
checkpoint individually during training; those per-cell report scores never
enter any observation, fit or selection. Final ensemble report caches are
generated only after the final choice and weights are frozen.

Enumerate every declared allocation, preserving rejected/pruned/failed entries.
Keep predicted versus measured fields separate. Select only the transferred
joint LR/decay pair at each size/epoch rung, reject costs above the same declared
production ceiling, minimize predicted CE with deterministic ties. Emit a
versioned, hash-checked *suggested* allocation with candidate/fit IDs, units,
cost components and empirical uncertainty. Never label a prediction executed.
Preserve an execution ledger, failed attempts and charged original costs when
reusing checkpoint/cache artifacts. Freeze/save selection before report caches.

## Frozen acceptance and bounded diagnostic

- Compare allocation choice/feasibility against independent exhaustive toy
  enumeration, including exact-budget ties, insufficient budgets and missing
  contributions. Reference tolerances FP64 rtol1e-9/atol1e-10; budget comparison
  has no tolerance that admits over-budget candidates.
- Test units (parameters versus millions, seconds versus milliseconds, FLOPs),
  wrong actual parameter counts, negative/nonfinite physical values, rank and
  coverage failures, out-of-range predictions, report/held-out fit leakage,
  integrity/persistence and default behavior. Test signed slopes separately from
  forbidden negative cost coefficients. Existing ensemble/soup tests must pass.
- Freeze all40 training protocols: fitting width16/32, depth2, epochs2/4,
  lr_multiplier0.5/1.0 crossed with decay0/0.1, seeds42/43; held-out width24,
  depth2, epochs3 with the same grid/seeds. Common heads4/context16/vocab256,
  authored ASCII data, existing role base LRs/accumulation2/schedule, CPU FP32
  SDPA, one thread. Ten-second boundary-checked budget per training cell.
- Dry run freezes all protocols/manifests and allocates only metadata tensors
  for counts; training requires --run. Initial costs are explicitly proposals,
  not measured. Freeze separate total execution budget180 seconds and production
  ceiling30 seconds. Timer starts before first frozen-cell validation; includes
  training, private cache generation, calibration, transfer fitting/held-out
  checks, allocation search, reporting and persistence. Preparation/final manifest
  serialization are timed separately. Checks at work boundaries cannot preempt
  individual operations. Reserve a cell's full10-second cap before starting it;
  interruptions/overruns remain incomplete and retain charged time/failure notes.
- Execute the16 fitting seed42 grid cells, then seed43 only for each of four
  calibration-selected pairs. Keep the remaining seed43 cells explicitly pruned,
  unless needed later to materialize the frozen final choice. Evaluate M1/M2
  using #10 caches/EM with its defaults; keep nonconvergence explicit.
- Fit transfer/runtime/loss models only on these fitting rungs, save them and
  the predicted held-out LR/decay/M1/M2 losses before held-out execution. Execute
  all four held-out seed42 grid cells and seed43 only at the *prescribed* pair.
  Never refit using held-out observations or choose an allocation on report CE.
- Held-out metrics: prescribed-minus-grid-best calibration CE, loss-surrogate
  MAE across M1/M2, runtime mean absolute relative error. Promotion requires
  excess CE<=0.05 nats/token, loss MAE<=0.10 nats/token and runtime MARE<=0.50,
  with all planned required cells complete and no budget failure. Also record
  transformed LR/decay errors and empirical runtime-reserve coverage. These
  thresholds assess readiness locally, not benchmark transfer validity.
- If promotion fails or a required fit cannot be identified, retain the failure
  and leave empirical scaling conclusions pending. A predetermined fallback
  width16/depth2/epochs2/lr_multiplier1/decay0/seed42/M1 can still demonstrate
  end-to-end selection persistence and report scoring. It is not a promoted fit.
- Freeze suggestion/fallback and ensemble weights before generating final report
  caches. Materialize any missing chosen members from the already frozen grid.
  Charge original member training and cached inference/fitting costs even when
  artifacts are reused; reject a claimed completed production allocation if its
  measured charged total exceeds30 seconds. Report is separate from all fits.
- Publish actual fitting/held-out cells, failures/pruning, suggested versus actual
  costs/CE, selected IDs/weights, complete protocols and verified hashes. A tiny
  completed example is sufficient for portable orchestration; larger-scale/GPU
  transfer and equal-budget benchmark conclusions remain pending #3/#18.

Budget/threshold/grid changes require a new version before collecting new results.
No GPU campaign, global nonlinear law, snapshot-selection sweep, distributed
runtime model, semantic duplicate certification or optimal generalization claim.
