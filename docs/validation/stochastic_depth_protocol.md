# Stochastic-depth implementation contract (version 1)

Recorded before implementation or diagnostic execution for issue #5. This is a
portable component check, not a Tiny-track performance protocol. The baseline is
main at `e2d64d8db522482dc3c820245ab9bc22275e55a2`. The implementation revision,
resolved settings, data hashes, and hardware identity will be frozen by the study
runner before each diagnostic starts.

## Source and chosen semantics

Reference: Q Labs' MIT-licensed
[Block in train.py at bd719090](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py).
Use a default-off `Block.stochastic_depth` spec with `max_rate` in [0, 1).
For block index i in a depth-D stack, p(i) = max_rate * i / max(D-1, 1).
Thus a one-block stack never drops an update. Explicit heterogeneous block specs
use each block's configured maximum with the same global stack index.

In training, a block with p > 0 draws one scalar from the device's PyTorch RNG
before attention/MLP execution. Keep the update if the draw is >= p. Share that
decision across every token and example in that call. Compute both residual
updates, then blend `identity + keep * (updated - identity)`, without dividing by
survival probability. Disabled, zero-rate, and evaluation paths draw no mask.
No random tensor or trainable state is added at construction.

The identity is taken **after** optional embedding/anchor mixing. Incoming U-Net
skip additions happen before the block and remain intact. This adapts module
boundaries to the source: upstream does its embedding mixing outside Block.
Save the resulting activation for later skips, including when its update was
dropped. Draw a fresh mask on each invocation during recurrence, including
no-gradient passes; preserve the existing pass detachment and anchor semantics.
No RNG checkpoint/resume facility is added. Replaying a saved model alone does
not resume the random stream.

Use compute-then-mask with no tensor-dependent Python branch. This is compatible
in form with compilation, but no compiled/GPU validation is claimed. Nonfinite
updates can still propagate through zero multiplication; this is not a numerical
failure recovery mechanism or a compute-saving method.

## Frozen validation rules

- Baseline/off/zero: exact initial parameter values, state keys, forward outputs,
  gradients and post-forward RNG state; nonzero output projections are required.
- Evaluation: all updates active, repeated outputs equal, no mask RNG consumed.
- Independent source-formula comparison: FP64 rtol=1e-10, atol=1e-12 for outputs,
  input/anchor and parameter gradients with deterministic scalar keep/drop draws.
  Assert dropped attention/MLP gradients are zero while embedding-mix gradients
  remain; retained updates are not inverse-survival scaled.
- U-Net/recurrent oracle: controlled affine attention/MLP updates and explicit
  arithmetic for every pass, including saved skips, original anchor, mask order,
  no-grad passes, detached input, and final-pass parameter gradients.
- Mask statistics: seed 20261129, 10,000 independent calls for each maximum
  0.025, 0.05, 0.1 at indices 0, 1, 2 of a three-block stack; absolute observed
  drop-frequency error <= 0.015 for each nonzero rate; index zero never drops.
  Use identity norms and constant finite updates to observe decisions cheaply.
- Persistence: JSON/spec and checkpoint round trips; legacy specs missing the
  new field still load; invalid types, booleans, NaN/infinity, and rates outside
  [0, 1) fail before allocation. Existing recipe specs remain disabled.
- Run the complete existing offline unittest suite plus the new invariant tests.
- Authored-text diagnostic: compare disabled with max_rate=0.05, seed 42, CPU
  float32 Torch backend, one thread; the existing 36-update study protocol fixes
  data/splits, schedule, initialization, evaluator and live checkpoint selection.
  Require completed runs and lower final than initial training CE (nats/token)
  for the enabled candidate; record next-token held-out CE/BPB separately. This
  does not require or establish an advantage over the disabled run. No selection
  on held-out reporting data. Freeze each run's full protocol before allocation.
  Maximum wall budget is 60 seconds per run, checked at runner boundaries rather
  than a certified hard deadline. Verify all saved artifact-manifest hashes.

Register isolated campaign candidates 0.025, 0.05, 0.1 under #18, keeping all
other regularization fixed. Actual paired-seed H100 timing/CE comparisons depend
on #3 and #18 and are excluded here. No expensive training is authorized by this
contract. Any changed tolerance or diagnostic design needs a new protocol version
before collecting replacement evidence.
