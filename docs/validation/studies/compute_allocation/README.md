# Bounded allocation and transfer validation

Validated implementation: `d721eb71cd30df79607d9b440deadcd9c964660a`.
Saved diagnostics used a clean checkout. The subsequent evidence commit changes
documentation only. [Issue #11](https://github.com/ThePyProgrammer/slowrun/issues/11)
tracks review/merge; parent #1 remains open.

## Explain it to me like I'm 10: before and after

We can now write down a small list of experiments, measure how much they cost,
and suggest how to split a fixed budget between bigger models, more practice,
and several models working together. The suggestion must pass a check on a
model/epoch combination that was left out of fitting. In this measured example,
the loss prediction missed that check, so the program kept the rejected suggestion
and reported a baseline chosen in advance. Completing the software workflow is
different from demonstrating that its loss predictions transfer successfully.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Plan | Freeze one training protocol or independent pair | **Freeze the complete finite LR/decay/size/epoch/seed grid and total/production budgets** |
| 2. Account | Record individual study/ensemble costs | **Exact total parameter counts, explicit FLOP proxy and predicted-versus-measured ledger** |
| 3. Tune | Caller picks fixed hyperparameters | **Joint calibration LR/decay tuning at each fitting rung** |
| 4. Fit | No allocation/transfer fitting | **Local HP/loss fits and nonnegative runtime model**, with range/rank/unit guards and empirical residuals |
| 5. Validate | No held-out transfer gate | **Save predictions before held-out runs; evaluate frozen error thresholds without refitting** |
| 6. Choose | Caller manually chooses a model | **Enumerate feasible proposals; reject promotion on failed held-out loss accuracy** |
| 7. Report | Independent ensemble scoring available | **Freeze final choice/weights, charge original reused costs, then score the declared report choice** |

An epoch repeats the same training text. A rung is one model-size/epoch pair.
The held-out rung tests transfer within the measured size/epoch range; it is
separate from the final report split. All choices use calibration scores. The
existing study runner also reports predeclared live checkpoints individually;
those scores are never passed into allocation observations, fits or selection.

## Code changes (TL;DR)

- [`studies/allocation.py`](../../../../src/slowrun/studies/allocation.py):
  `parameter_count` uses metadata-only models with caller RNG preserved;
  `AllocationCell.from_protocol` validates counts/contracts and derives actual
  presentations. `CalibrationObservation` rejects report caches. `fit_transfer`
  tunes joint grids and fits transformed local prescriptions; `fit_runtime`
  solves a two-coefficient nonnegative least-squares fit by active-set enumeration;
  `fit_loss` fits a bounded local surrogate. Prediction rejects unsupported ranges.
- `suggest_allocation` enumerates every declared row, requires explicit extra
  costs, and returns a hash-checked `AllocationRecord` with estimates and
  `measured=None`, never an executed-result claim. Signed quality/HP slopes are
  allowed; physical costs and their coefficients must be nonnegative.
- [Standalone example](../../../../examples/allocation_study.py) provides the
  frozen forty-cell conditional execution, incremental ledger, held-out gate,
  predetermined fallback and separately charged final reporting.
- [Ten tests](../../../../tests/test_allocation.py) cover independent analytic
  fits and exhaustive selection, exact ceilings/ties, actual count/unit checks,
  forbidden fit data, persistence and saved failure/pruning records.
- [Usage](../../../compute_allocation.md) states the supported CPU protocol
  adapter, cost proxy, numerical repair, bounded interpolation and limitations.
  Existing Trainer, evaluator, ensemble implementation and recipes are unchanged.

Representative actual-code excerpt, abridged with context omitted:

```python
seconds=members*time['reserved_seconds']+extra_total
row['predicted']=dict(total_seconds=seconds,training=time,extras=asdict(extra),**quality)
if seconds>production_seconds: row['reason']='predicted reserved cost exceeds production ceiling'
else: row.update(status='feasible',reason=None)
```

Research motivation: [Baron et al.](https://arxiv.org/html/2610.37842v1) and the
[author implementation](https://github.com/qlabs-eng/data-constrained-scaling).
This implementation does not copy their coefficients, effective-LR convention,
parameter exclusions, nonlinear scaling law or GPU gain claims.
Implementation commit: [d721eb7](https://github.com/ThePyProgrammer/slowrun/commit/d721eb71cd30df79607d9b440deadcd9c964660a).

## Validation and completion evidence

The [version1.1 contract](protocol.md) preserves the originally frozen grid,
budgets and thresholds. Version1 was posted to #11 before implementation;
version1.1 clarified numerical roundoff and report/held-out isolation before
saved training. [Lossless protocol matrix](matrix.json) stores the complete plan,
one full training-protocol template and overrides for all40 cells. Reconstruct
each protocol by deep-copying the template and applying the ordered path/value
overrides, then verify `StudyProtocol.from_dict(restored).sha256` against the
recorded hash. All40 reconstructed protocols were verified against the original
frozen files; no configuration information is omitted by this representation.

[Measured summary](summary.json) includes all25 observed training cells and15
pruned cells, calibration/fit histories, frozen held-out predictions, selected
versus suggested allocation, costs, event-order checks and artifact hashes.
The212 recorded top-level artifact hashes and all25 per-member artifact manifests
were verified. Checkpoint/cache tensors and raw logs remain local in
`runs/allocation_validation_v1/` and
`runs/issue_planning/allocation_full_tests.log`; these are not public download
links. Their identities are preserved in the published summary.

All **138 offline CPU tests passed in88.616 seconds**, including all10 new tests
and existing independent ensemble/frozen-soup regressions. The subprocess exit
code was0 and the log SHA-256 is recorded in the summary:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The saved diagnostic used a local validator that calls the published example's
exact freeze/execute functions and verifies event order, source cleanliness,
hashes, budgets and reconstructed protocols. Reproduce with a fresh directory:

```powershell
python examples/allocation_study.py --output runs/allocation_reproduction --run
```

No source or thresholds changed after seeing results. Do not rerun and retune
until the promotion gate passes: a new experiment requires a new protocol.

| Original #11 criterion | Supporting evidence |
| --- | --- |
| Source/design choices recorded before implementation | Original version1 GitHub preregistration; version1.1 clarification before saved diagnostics; explicit local-fit/source-fidelity exclusions |
| Exhaustive toy feasibility, budget and selected allocations | `test_exhaustive_reference_budget_ceiling_and_ledger` and `test_exact_budget_boundary_and_deterministic_ties`; independent cost/loss reference over all finite rows |
| Units/counts, fit range, negative physical values and leakage | Exact real-model count references including padded/tied parameters; wrong count/unit rejection; rank/rectangle/grid/range checks; role traps reject report and held-out data before values are read |
| Complete dry-run manifest and separate estimated/measured costs | All40 protocols and proposal rows freeze before training; unmeasured cost labels; actual results and unneeded rows preserved; explicit original training/cache charges |
| Frozen held-out metrics/promotion and actual rung results | Five held-out executions; excess CE0, loss MAE0.288086, runtime MARE0.019916; loss gate fails and promotion remains false |
| Small fixed-text end-to-end planning/scoring example | All25 required cells complete their schedules; frozen proposal retained; predetermined fallback/weights saved before final report cache; measured production1.063373 seconds under30 |
| Relevant regressions/defaults/source attribution | 138 passing tests; all original training/evaluation paths and frozen recipes unchanged; research source and parameterization differences documented |
| GitHub field notes/revision/results/exclusions before closure | This criterion mapping is published to #11 with validated/evidence commits; component stays open pending review/merge; parent remains open and empirical scaling conclusions remain pending |

### Actual execution and costs

The complete plan had width16/32, depth2, epochs2/4 fitting rungs, and width24,
depth2, epochs3 held out. Each used LR multipliers0.5/1 crossed with decay0/0.1,
seeds42/43, context16, heads4 and vocabulary256. Exact total parameter counts
were14,336 /40,960 /26,112 respectively, including embeddings/padding.
All fitting rungs chose the tested pair LR multiplier1/decay0, so the measured
HP-transfer coefficients are constant. This finite boundary winner does not
identify a continuous optimum or establish a nontrivial scaling trend.

The20 fitting runs completed360 updates,23,040 input presentations and22,080
valid target predictions. The five held-out runs completed90 updates,5,760
presentations and5,520 valid targets. All reuse the same438 unique authored
training tokens; repeated practice and different seeds are not fresh data.

| Held-out check | Frozen requirement | Measured result | Decision |
| --- | ---: | ---: | --- |
| Prescribed-minus-best-grid calibration CE | <=0.05 nats/token | 0 | Pass |
| Loss-surrogate MAE across M1/M2 | <=0.10 nats/token | **0.288085906895** | **Fail** |
| Runtime mean absolute relative error | <=0.50 | 0.019915555833 | Pass |
| Overall promotion | All three pass, completed cells, no overrun | **False** | **Keep conclusions pending** |

The predicted versus measured held-out calibration losses were:

| Ensemble size | Predicted CE (nats/token) | Observed CE (nats/token) |
| --- | ---: | ---: |
| 1 | 1.447870441042 | 1.171166970478 |
| 2 | 1.426332382986 | 1.126864039761 |

The local loss fit's maximum absolute fitting residual was0.225019154501
nats/token; it did not bound the held-out error. Runtime's empirical reserve
covered all five held-out measured costs in this run; that is a measured
coverage fraction, not a certified guarantee. Four of five M2 calibration weight
fits hit their256-iteration limit without convergence; their flags/histories
remain in the summary. The final M1 fallback uses fixed weight1.

The retained unpromoted suggestion was width32/epochs4/M2 at LR multiplier1,
decay0, with predicted CE0.398179115432 nats/token and reserved cost4.213391
seconds under the common30-second ceiling. This suggestion's member checkpoints
were already part of the exploration; it was not promoted for final reporting.
The predetermined width16/epochs2/seed42/M1 fallback reported
**CE3.059169864267 nats/token and BPB4.413449192415**, on123 valid report targets.
This demonstrates persisted choice and scoring, not a useful benchmark allocation.

Preparation took6.318606 seconds separately. Total study execution took33.441953
seconds under180; completed member training, including their artifact
serialization, totaled30.939010 seconds. The fallback production charge was
1.063373 seconds, including original training/calibration/selection costs and
final report work. Final study serialization/hashing took0.369964 seconds
separately. All are empirical CPU times. No failed live training cells occurred;
failure/budget-pruning retention was exercised by regression tests. The15 unused
seed43 configurations remain pruned, with no measured cost substituted for their
unexecuted training.

### Scope of the result

The software, budget guards, numerical references and diagnostic completed.
The local loss model **failed its held-out promotion gate**. Empirical loss
transfer, broader allocation validity and equal-budget gains therefore remain
pending. The implementation criteria do not require successful promotion, and
they have not been narrowed or silently changed to turn this negative result
into an improvement claim.

## Follow-ups and remaining limits

- [Parent #1](https://github.com/ThePyProgrammer/slowrun/issues/1) retains the
  overall research roadmap and decisions about further allocation experiments.
  Replacing the rejected local loss model, broadening grids or testing nonlinear
  scaling needs a new preregistered study and explicit budget; this run supplies
  no successful empirical transfer conclusion.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns distributed
  target-hardware execution. The planner's protocol adapter supports plain
  sequential CPU FP32 CE; other runtime/objective combinations require separate
  accounting adapters and validation.
- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) remains the existing
  Tiny candidate campaign with its own scope and gates. This diagnostic neither
  runs nor expands that campaign and does not settle GPU/FineWeb gain per minute.

The model interpolates only its measured range, with one held-out rung and one
small authored corpus. Transformed grid minima can sit on grid boundaries;
residuals are empirical, not statistical confidence bounds. Dense-FLOP work is a
proxy over total parameters, not exact kernel cost or the paper's count. Cached
artifacts do not erase original costs. Semantic source disjointness cannot be
certified by hashes alone. Later functional changes require new checks; the
subsequent evidence commit adds documentation only.
