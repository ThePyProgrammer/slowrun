# Independent checkpoint ensemble validation

Validated implementation: `fb66079df793869f76067e96d9e16e47e1773abe`.
Saved diagnostics used a clean checkout at that revision. Subsequent evidence
publication changes documentation only. [Issue #10](https://github.com/ThePyProgrammer/slowrun/issues/10)
remains open pending review/merge; parent #1 remains open.

## Explain it to me like I'm 10: before and after

Two models can give different chances for the next piece of text. We now combine
their probabilities, choosing each model's share using a separate practice set
called calibration. We save those shares before making the ensemble's report
predictions. This does not guarantee a better result on new text. The measured
tiny example below completed; the fitter reached its iteration limit.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Declare models | Frozen trajectory soup within one exact training horizon | Also accept **independently hashed checkpoint files**, including different widths/depths |
| 2. Predict | Reconstruct/load each fixed soup member | **Load private CPU FP32 models and cache aligned correct-target log probabilities** |
| 3. Choose shares | Use archived fixed soup weights | **Uniform or calibration-only deterministic EM**, recording iterations and convergence |
| 4. Freeze | Fixed profile supplied before evaluation | **Save weights and candidate/cache hashes before ensemble report inference** |
| 5. Report | Mix probabilities and compute CE/BPB | **Validate disjoint report provenance and identical evaluator/target order**, then score declared outputs |
| 6. Restore/account | Restore the live soup model | **Caller RNG and all module modes preserved on exceptions**; record training/inference/fitting/storage costs |

The old soup implementation and frozen resources remain unchanged. Model training
protocols fix the live checkpoint in advance; the existing study runner also
reports that checkpoint individually. Those report scores are never passed to
the fitter or used to select candidates. The new ensemble generates report caches
only after both uniform and fitted selections have been saved.

## Code changes (TL;DR)

- [`ensembles.py`](../../../../src/slowrun/evaluation/ensembles.py): immutable
  member/contract declarations, checked tensor caches, stable probability mixing,
  uniform/EM selection, hash-checked persistence and separate report scoring.
  Only correct-target probabilities are cached; memory use grows with tokens
  and members. Fitting reduces chunks without retaining a full probability matrix.
- [`evaluation` exports](../../../../src/slowrun/evaluation/__init__.py) expose
  this separate API without changing `evaluate_model` or `evaluate_soup`.
- [Standalone example](../../../../examples/checkpoint_ensemble_study.py) freezes
  both member training protocols, then a protocol with actual checkpoint hashes,
  and saves calibration choices before report cache inference.
- [Nine tests](../../../../tests/test_ensembles.py) cover independent numeric
  references, isolation, failure restoration, alignment/integrity and event order.
  [Usage](../../../checkpoint_ensembles.md) documents supported paths and exclusions.

Representative actual-code excerpt, abridged with surrounding context omitted:

```python
joint = torch.stack([caches[i].log_probs[start:start+chunk_size]+weights[i].log() for i in active])
parts.append(joint.logsumexp(0))
```

This computes `log(sum_i weight_i * probability_i(correct target))`; it does not
average model parameters or logits. The research reference is
[Baron et al., appendix B.5](https://arxiv.org/html/2610.37842v1).
Implementation commit: [fb66079](https://github.com/ThePyProgrammer/slowrun/commit/fb66079df793869f76067e96d9e16e47e1773abe).

## Validation and completion evidence

The [version 1 contract](protocol.md) was recorded in issue #10 before implementation.
[Full frozen protocols](matrix.json) contain both training plans and the subsequent
ensemble plan with actual member hashes. [Measured summary](summary.json) includes
selections/loss histories, identities, costs and a manifest of 23 verified local
artifacts. Published JSON records are complete records, not public copies of
checkpoint/cache tensors. Those larger files and raw logs remain local under
`runs/ensemble_validation_v1/` and `runs/issue_planning/ensemble_full_tests.log`.
The summary records their hashes honestly; those paths are not download links.

All **128 offline CPU tests passed in 90.302 seconds**, including all nine new
tests and the existing frozen soup tests:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The local log includes PowerShell's `NativeCommandError` wrapper for redirected
verbose stderr; unittest's completed result is `Ran 128 tests ... OK`, with no
failed tests. The saved diagnostic command was
`python runs/issue_planning/validate_ensembles.py` (local validator), using the
published example's exact freeze/run functions. Reproduce the authored diagnostic
with a fresh directory using:

```powershell
python examples/checkpoint_ensemble_study.py --output runs/ensemble_reproduction --run
```

| Original #10 criterion | Evidence |
| --- | --- |
| Review source/design before implementation | Preregistered version 1 contract; original research appendix B.5; issue design comment |
| Hand-calculated CE, singleton and zero weights | `test_probability_not_logit_or_parameter_average_and_special_byte_accounting`; singleton checkpoint agrees with `evaluate_model` at rtol1e-5/atol1e-6 |
| Finite simplex and report isolation | Deterministic nonincreasing calibration NLL; weights sum1 within1e-6; report trap rejects before tensor validation/access; a counterexample worsens report loss |
| Reject identities/order/masks and restore failures | Input/target/document/position/mask fingerprints; split/tokenizer/bytes/context/window checks; cache/checkpoint tampering; all mixed modes, parameters/gradient flags and CPU RNG preserved |
| Tiny independent-model example and soup preservation | Two separately initialized/trained architectures; both selections saved before report cache generation; all original soup tests pass; compatible same-run snapshot test |
| Relevant regressions, defaults and attribution | 128 passing tests; existing training/evaluation paths and archived resources unchanged; explicit source and portable limitations |
| GitHub completion notes and honest closure | Criterion mapping and field notes published to #10 with implementation/evidence commits; issue stays open until review/merge, parent #1 stays open |

Each member used six epochs, batch2/accumulation2, context16, vocabulary256,
heads4, one CPU thread, FP32 SDPA and a separate 60-second boundary-checked budget.
The shared authored source has 438 unique training tokens; each member consumed
2,304 training input presentations and 2,210 valid target predictions over
36 updates. Calibration and report have separate declared source ranges and
cache/token identities. Report CE uses 123 valid targets. Seeds42/43 and both
complete optimizer schedules were frozen before either member trained.

| Declared output | Report CE (nats/token) | BPB (bits/byte) | Member weights |
| --- | ---: | ---: | --- |
| Width32/depth2, seed42 | 0.501712748448 | 0.723818494136 | 1, 0 |
| Width48/depth3, seed43 | 0.433731491113 | 0.625742271307 | 0, 1 |
| Uniform ensemble | 0.447905823345 | 0.646191510125 | 0.5, 0.5 |
| Fitted ensemble | 0.433678429408 | 0.625665719448 | 0.001030474941, 0.998969525059 |

Member table entries use cached FP64 reductions of FP32 inference. Original
study reductions differ by less than3e-8 nats/token, within the frozen tolerance.
EM reduced calibration CE from0.288647392480 to0.261280724324 nats/token,
but **did not converge**: it exhausted256 iterations at tolerance1e-10.
These are bounded fitting results, not certified optimal weights. The tiny report
difference from the larger member is not evidence of a general benchmark gain.

Measured member wall times through scoring/checkpoints were4.453821 and2.124086
seconds; final training serialization/hashing totaled0.026937 seconds separately.
The ensemble pipeline took0.918095 seconds, including private loads, cache
generation/serialization, fitting, saved selections and reporting. Its components
included0.042317 seconds loading,0.063086 inference,0.070440 selection,
0.027349 cache/selection serialization+hashing and0.008279 final report scoring.
The enclosing wall also includes validation/provenance checks and overhead;
component times are not expected to sum to it. The final ensemble manifest
serialization/hash time is recorded separately in the summary.

Four member/split caches required16 forward calls and512 input-token visits,
11,808 tensor bytes /30,020 serialized file bytes. Two checkpoint files total
610,912 bytes. Cost totals include both original member training runs: this is
not a comparison against a larger single model at equal time. Timings are
empirical CPU measurements, not certified bounds or GPU throughput estimates.

## Follow-ups and remaining limits

- [#11](https://github.com/ThePyProgrammer/slowrun/issues/11) consumes this API
  for bounded model/epoch/ensemble allocation and hyperparameter transfer. It
  remains blocked on #10 review/merge and its own preregistered comparisons.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) and
  [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) own distributed
  target-hardware execution and comparative Tiny evidence. No GPU campaign ran.
- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) remains open for the
  remaining components and measurements. This component does not settle allocation,
  snapshot selection or gain per minute.

CPU FP32 SDPA/full-context evaluation only; no GPU/AMP/FP8, distributed streaming,
adapter/TTT composition, report-based selection or architecture conversion.
Declared split identities/hashes cannot certify semantic disjointness. Fitting
is deterministic but iteration bounded. Checkpoints/cache tensors and raw logs
remain local; summary/protocol envelopes are versioned here. Later functional
changes need new checks; the evidence publication commit adds documentation only.
