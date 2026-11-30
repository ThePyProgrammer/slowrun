# Masked-input regularization validation

Validated implementation: `b662f25f787faab83aa6881ff410c2e46b1d6ea5`.
Saved diagnostics used a clean checkout at that revision. The subsequent evidence
commit changes documentation only. Issue #9 tracks review/merge; parent #1 remains
open for the remaining implementation and comparative campaign.

## Explain it to me like I'm 10: before and after

The model now has an optional extra practice exercise: read a passage normally,
then read the same passage with some input pieces hidden. Both attempts predict
the original next piece. The two losses are added with an explicit weight, then
the model receives one optimizer update. CPU tests verify the calculation; the
small measured example learned but did not beat its ordinary-CE baseline.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure | CE or shared-head MTP, optional single-pass noise | Independent **MIRSpec on Torch CE**, default off |
| 2. Prepare | One input batch | **One sampled rate per row and a cloned masked batch**, original labels/metadata retained |
| 3. Predict | One model/objective call | **Clean CE then masked CE**, with the same causal/document/valid-target rules |
| 4. Update | Valid-token-weighted accumulation | **clean_CE + weight * masked_CE**, same accumulation weights and one optimizer update |
| 5. Account | Original microbatches and model visits | **Count both real branch calls/visits**, original loader presentations once; log rates/losses/costs |
| 6. Evaluate/restore | Clean standard evaluator and checkpoints | Same evaluator; **opt-in live train/calibration curves and saved MIR config metadata** |

At weight zero the implementation delegates to ordinary CE: no second forward
or noise RNG. Better validation loss per minute is not established here.

## Code changes (TL;DR)

- [`MIRSpec`, `ObjectiveSpec.mir`, training validation](../../../../src/slowrun/training/config.py):
  immutable mask/vocabulary/protected-ID mapping, weight/rate bounds and seed;
  default None, legacy-compatible JSON decoding. Explicitly reject unsupported
  objective/meta/single-pass-corruption combinations.
- [`MaskedInputRegularization`](../../../../src/slowrun/training/mir.py): reusable
  two-forward composition, isolated per-row rate stream, existing #6 masking
  policy, detached branch observations and synchronized forward+loss timers.
  Both graphs remain until backward. No division by 1+weight or mask probability.
- [`InputCorruption.apply`](../../../../src/slowrun/training/corruption.py) accepts a
  validated per-row override; ordinary fixed-rate behavior remains covered by
  previous tests. Only masked inputs clone; labels/metadata retain original values.
- [`build_objective`](../../../../src/slowrun/training/objectives.py) returns plain CE
  for weight0; [`Trainer`](../../../../src/slowrun/training/trainer.py) supplies stream
  identity, observes each branch, normalizes partial accumulation by actual valid
  targets, records branch counts and exposes optional epoch observation.
- [Protocol](../../../../src/slowrun/studies/protocol.py)/[runner](../../../../src/slowrun/studies/runner.py):
  freeze curve interval, require independent calibration, keep report data out
  of curves, record both branches' costs/predictions and save training config in
  candidate checkpoint metadata. Evaluation/model checkpoint format unchanged.
- [Standalone example](../../../../examples/mir_study.py),
  [independent references](../../../../tests/test_mir.py) and [usage](../../../building_gpts.md).

Representative actual-code excerpt, abridged with context omitted:

```python
clean_loss = self.clean(model, tokens, targets, loss_mask=loss_mask, **kwargs)
masked_loss = self.masked(model, masked.batch["tokens"], targets, loss_mask=loss_mask, **kwargs)
loss = clean_loss+self.spec.weight*masked_loss
```

Reference: [Xu et al., arXiv:2606.06888v2, section 3.2](https://arxiv.org/html/2606.06888v2).
This original implementation follows the loss sum/per-sequence rate idea, using
packed rows as sequences. Protected/ignored/loss-masked/negative-document input
positions are conservatively excluded by the existing corruption primitive.
The diagnostic recipe is not the paper's strongly regularized training setup.

## Validation and completion evidence

The [version-1 contract](protocol.md) and source review were saved on issue
#9 before implementation. All **119 offline CPU tests passed in 75.537 seconds**,
including eight new methods. No acceptance tolerances changed.

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

| Original completion criterion | Evidence |
| --- | --- |
| Source/reference investigation before implementation | Prior design comment/contract freeze the unnormalized sum, per-row rate bounds, mask mapping/RNG, precision/composition restrictions, counters and clean-curve protocol |
| Manual two-forward loss/gradient reference | Explicit independent model forwards and per-valid-target CE at FP32 rtol=1e-5, atol=1e-6; parameter and input-embedding-feature gradients, document/loss masks, rates0/0.25/1; reject convex-average equivalence |
| Lambda0 exactly ordinary CE, no extra call/RNG | Exact loss/gradient/update/global-RNG equality with dropout enabled, one model call, no noise preparation and plain CE objective class |
| Clean labels, ignored/boundary targets and partial accumulation | Aliased input/target storage, metadata identity, protected positions and per-row rate override tests; two unequal valid-target microbatches with a larger configured accumulation limit match a manual weighted SGD update |
| Unsupported combinations, persistence and branch provenance | FP32/autocast/type/vocabulary/MTP/FP8/meta/single-pass-noise/data-transform guards; JSON/legacy/checkpoint mapping round trips; observed clean/masked calls, rates/seeds/targets/losses/timers and recurrent no-grad/gradient pass invariants |
| Fixed-text learning/overfitting curves, clean validation | Two frozen complete 36-update runs with seven clean train/calibration points each, public plot/JSON; final report scored separately once; no auxiliary training loss substituted for forward evaluation |
| Existing regressions, defaults and attribution | Full 119-test suite includes previous source parity/studies/IHA/stochastic depth/corruption/R2L/FIM; all recipe defaults remain off; reference linked and existing notices preserved |
| GitHub completion field notes before resolving | This criterion map, validated revision, measured results/artifacts/exclusions saved on issue #9; review/merge status remains separate |

The initial full-suite launch was not executed because automatic approval review
hit a usage limit. Retrying the same approval path after the user's continuation
succeeded; the full suite above passed. Filesystem tests ran outside the sandbox
because of the known Windows temporary-directory ACL restriction. No unresolved
test failures remain.

## Frozen controls and actual diagnostics

The [public matrix](matrix.json) preserves all four complete protocol
envelopes and the original manifest. Manifest SHA-256:
`b581824135d278874920fbc94e59b9fac0a9b806225c41e7a41ae0b397deb689`.
All four froze before either saved run; their file hashes were unchanged afterward.

| Cell | Training rule | Planned updates | Execution |
| --- | --- | --- | --- |
| `ce` | Ordinary CE, six epochs | 36 | Completed |
| `mir0` | MIR weight0, six epochs | 36 | Frozen, unexecuted |
| `mir` | Weight0.4, per-row rates uniform0..0.5, six epochs | 36 | Completed |
| `ce_equal_passes` | Ordinary CE, twelve epochs | 72 | Frozen, unexecuted |

The manifest freezes an equal-update group, a 144-forward-call control group and
an equal-wall-time campaign design. Equal model-call count is not equal elapsed
time or optimizer work. The longer target-hardware comparison still requires
#3/#18 pilot timings, feasible method-specific horizons and a common frozen wall
budget including curves/checkpoints/selection. An interrupted budget remains
incomplete; no equal-wall-time result is claimed here.

Shared setup: authored ASCII source with 438 raw unique token positions, extended
logical vocabulary257 (protected mask256, zero bytes), width32/depth2/context16,
batch2/accumulation2, seed42, common optimizer/schedule, CPU FP32 Torch/SDPA, one
thread, fixed live checkpoint selection. Both actual runs applied 36/36 updates
with the same data/order/initial weights and exactly equal initial train and
calibration metrics. Only the positive MIR objective differs.

| Measured quantity | CE | MIR |
| --- | --- | --- |
| Original loader input presentations | 2,304 | 2,304 |
| Actual training model/objective calls | 72 | 144 |
| Actual forward input-token visits | 2,304 | 4,608 |
| Clean-context target predictions | 2,210 | 2,210 |
| Extra masked-context target predictions | 0 | 2,210 |
| Initial clean training CE, nats/token | 5.5484073298 | 5.5484073298 |
| Final clean training CE, nats/token | 0.2909052973 | 0.3148441883 |
| Clean final calibration CE, nats/token | 0.3334106042 | 0.3725379308 |
| Clean final report CE, nats/token | 0.5133391124 | 0.5364946040 |
| Clean report BPB, bits/byte | 0.7405917918 | 0.7739981046 |

Both runs satisfy the frozen learning criterion. MIR has **worse clean reporting
CE in this one small run**, with twice the training forwards. There is no claim
of a gain on FineWeb/Tiny, data efficiency or performance per minute. Masking
selected/changed 592 of 2,210 eligible inputs. The 144 sampled row rates ranged
from 0.0139958560 to 0.4971122742, mean0.2697410602. Raw clean/masked losses and
their unnormalized weighted total are stored separately for every update.
`auxiliary_target_predictions` retains its existing MTP-offset meaning (zero
here); MIR target counts are explicit in its own summary.

### Measured clean learning curves

![Clean training and independent calibration CE for the two CPU diagnostics](learning_curves.png)

Points are live-weight clean forward CE at updates0/6/12/18/24/30/36. Calibration
is independent of the final report split, and the candidate was fixed live
before that report was scored. Both curves decrease over the measured window;
no overfitting upturn is observed or required. This short window does not assess
longer-run overfitting. Final reporting covers123 targets/bytes; clean training
evaluation covers369 targets. Full measured curves are in the public summary.

| Empirical timing, seconds | CE | MIR |
| --- | --- | --- |
| Setup | 2.7788694999 | 0.0135932998 |
| Fit, including per-epoch curves | 1.1559867002 | 1.6583023998 |
| Completed updates, including backward/optimizer | 0.8042331985 | 1.3076256015 |
| Curve work (initial calibration plus per-epoch train/calibration) | 0.2826834996 | 0.2806930998 |
| Wall through scoring/checkpoint selection | 4.8133260002 | 2.5487176999 |

The first CE run includes cold setup costs; the smaller MIR wall time is not a
speedup result. MIR noise preparation took0.0560952006 seconds; clean/masked
forward+loss sums were0.2288072975/0.2128878022 seconds, excluding backward.
Timing regions overlap as labeled: per-epoch curves are inside fit, while the
initial clean-training evaluation has its own timer. All work is inside the
runner wall budget except process startup/data preparation/final serialization.
Plot generation took2.9011533000 seconds after both runs and is recorded separately.
Each run stayed within a 60-second boundary-checked budget, not a certified hard
deadline. No expensive target-hardware training was launched.

Reproduce at the validated revision using fresh output directories:

```text
.venv/Scripts/python.exe examples/mir_study.py --output runs/mir_ce_repeat --run ce
.venv/Scripts/python.exe examples/mir_study.py --output runs/mir_repeat --run mir
```

Each command freezes all four cells before the selected run. Public
[measured summary](summary.json) contains actual curves, all stage durations,
branch accounting and protocol/checkpoint/artifact hashes. Every artifact-manifest
entry was recomputed successfully; actual MIR checkpoint training metadata and
vocabulary257 were verified. Full histories/checkpoints are local-only under
`runs/issue_009_b662f25/matrix/`; test logs are local-only under
`runs/issue_planning/mir_tests.log`. No public checkpoint URL is claimed.

## Follow-ups and remaining limits

- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns longer paired-seed
  equal-update/equal-time comparisons. Lambda-zero and equal-pass cells were not
  executed here; unit tests establish exact zero-weight parity.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns H100/distributed
  validation. CUDA/compiled FP32 is unverified; MTP/FP8/autocast/meta and combined
  data methods are outside this initial contract and rejected where configured.
- [#6](https://github.com/ThePyProgrammer/slowrun/issues/6) supplies the corruption
  primitive; [#7](https://github.com/ThePyProgrammer/slowrun/issues/7)/[#8](https://github.com/ThePyProgrammer/slowrun/issues/8)
  remain separate data policies. No combined-method effectiveness is established.
- Callers register the real mask token and protected IDs. No automatic model
  resize or exact epoch/loader/RNG resume is provided. Both graphs remain until
  backward and can increase memory needs. Curves/evaluation add measured work.
- Parent [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) stays open.
  Evidence applies to the validated implementation; later functional changes
  need new checks. Documentation-only publication needs no expensive rerun.
