# Same-corpus distillation validation

Validated implementation: `6f45dd5918d6c8488633198c09516feb0155f8b1`.
Saved training ran once at this clean revision. Subsequent evidence publication
changes documentation only. [Issue #13](https://github.com/ThePyProgrammer/slowrun/issues/13)
tracks review/merge; parent #1 remains open.

## Explain it to me like I'm 10: before and after

A teacher can show the student several plausible next text pieces, rather than
just the one answer in the passage. We now combine those teacher probabilities
with the original labels. The teacher must have a completed, verifiable study
using exactly the permitted training source. In the measured tiny example both
students learned, but the distilled student scored worse than ordinary CE.
Implementation correctness is different from finding a useful learning benefit.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Declare supervision | Original hard labels or MTP | Optional **distillation config and same-corpus teacher artifact**, default off |
| 2. Verify source | No teacher lifecycle | **Check actual protocol/result/checkpoint/manifest hashes**, completed horizon, tokenizer, source split and byte table |
| 3. Predict | Student forward | **Private eval/no-grad frozen teacher**, then student on the same original inputs |
| 4. Form loss | Original CE | **(1-alpha) CE + alpha times optional T-squared forward KL**, excluding padded vocabulary and ignored targets |
| 5. Update | Student optimizer/accumulation | Same student ownership and valid-token accumulation; **teacher stays outside optimizer/gradients**, checked by fingerprints |
| 6. Evaluate | Clean next-token CE/BPB | Same clean evaluator; **no teacher inference or mixed training-loss substitution** |
| 7. Persist/account | Student config/checkpoint/work | **Teacher provenance, label/input hashes, loss components and original teacher costs**, separate from student wall components |

Forward KL measures how the student's probabilities differ from the teacher's,
weighted by the teacher's probabilities. Temperature T changes how spread out
those probabilities are. Alpha zero uses ordinary CE directly and does not load
or run a teacher. Neither same-corpus provenance nor this CPU diagnostic certifies
semantic duplicate absence or the honesty of arbitrary metadata.

## Code changes (TL;DR)

- [`teacher.py`](../../../../src/slowrun/training/teacher.py): immutable
  `TeacherArtifact`, actual completed-study and student-source verification;
  `FrozenTeacher` privately loads FP32 weights under preserved CPU RNG, freezes
  parameters, snapshots tensors, checks versions/fingerprints, restores detected
  tensor mutations before failure and restores per-call modes/RNG on exceptions.
- [`config.py`](../../../../src/slowrun/training/config.py): default-off
  `DistillationSpec` under `ObjectiveSpec`, explicit alpha/T/T-squared and optional
  original-horizon linear annealing; incompatible objective/training policies fail.
- [`distillation.py`](../../../../src/slowrun/training/distillation.py): masked
  real-vocabulary CE/forward-KL tensor helper, detached teacher targets, source
  input/label hashes and branch accounting. Each model's existing softcap is used
  once, before temperature normalization.
- [`build_objective`](../../../../src/slowrun/training/objectives.py) delegates
  effective alpha0 directly to CE. [`Trainer`](../../../../src/slowrun/training/trainer.py)
  owns the separate provider, rejects nonstudent optimizer parameters, preserves
  valid-token accumulation, keeps student/teacher recurrence counts separate and
  records actual branch calls/components.
- [Study protocol](../../../../src/slowrun/studies/protocol.py) validates the
  actual teacher/student data contract; [runner](../../../../src/slowrun/studies/runner.py)
  records provenance/costs/failure state/checkpoint metadata and supports a shared
  parent budget at existing work boundaries. The
  [allocation adapter](../../../../src/slowrun/studies/allocation.py) rejects the
  extra teacher policy until its simpler runtime model has an appropriate adapter.
- [Sequential CPU example](../../../../examples/distillation_study.py),
  [11 reference/invariant tests](../../../../tests/test_distillation.py), and
  [usage](../../../distillation.md). Teacher weights are absent from student
  checkpoint state and optimizer groups; metadata points to the verified artifact.

Representative actual-code excerpt, abridged with surrounding context omitted:

```python
log_teacher=(teacher/temperature).log_softmax(-1)
log_student=(student/temperature).log_softmax(-1)
kl=(log_teacher.exp()*(log_teacher-log_student)).sum(-1).mean()
scaled=kl*(temperature**2 if temperature_squared else 1)
loss=(1-alpha)*ce+alpha*scaled
```

References: pinned [unlimited-track trainer](https://github.com/qlabs-eng/slowrun/blob/4eb2cce258b9edb97862f65349e130507d7c433c/unlimited/train.py)
and [Han et al.'s July report](https://seungjuhan.me/logit-distillation-pretraining/).
This is a single-teacher portable implementation, not a literal reproduction of
unlimited-track chains or a guarantee of data/compute efficiency.
Implementation commit: [6f45dd5](https://github.com/ThePyProgrammer/slowrun/commit/6f45dd5918d6c8488633198c09516feb0155f8b1).

## Validation and completion evidence

The [version 1 contract](protocol.md) was posted before implementation.
[Full bound protocol matrix](matrix.json) contains the teacher artifact and all
four complete protocols. [Measured summary](summary.json) also preserves the
original pre-teacher plan and positive-student template. Only actual artifact
paths/hashes were bound after the teacher completed, before any student started;
all other student settings were fixed in advance.

All **160 offline tests passed in 130.908 seconds**, process exit code 0:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The raw test log, checkpoints and histories remain local under
`runs/issue_planning/distillation_full_tests.log` and
`runs/distillation_validation_v1/`; these are not public download links. All 31
recorded workflow artifact hashes verified, along with teacher-source linkage,
all four protocol hashes, original-label/input hashes and the teacher fingerprint.
The summary records the actual local artifact identities honestly.

The local validator's first postprocessing attempt replayed each epoch with a
fresh loader and hit its epoch-order guard **after all training had completed**.
The audit was corrected to replay one loader in order, then resumed against saved
results; no training was repeated and no protocol or threshold changed. Binding
was guarded during execution; saved start times and binding-file timestamps were
also checked during resumed verification. This audit correction changes no library
code or measured training result. Reproduce with a fresh directory:

```powershell
python examples/distillation_study.py --output runs/distillation_reproduction --run
```

| Original #13 criterion | Supporting evidence |
| --- | --- |
| Source/design choices recorded before implementation | Original version 1 GitHub preregistration, pinned source, explicit weighted forward-KL/T-squared convention and exclusions |
| Independent CE/KL loss/gradient references including T and ignored targets | Hand-computed scalar distributions/gradients at FP32 rtol1e-5/atol1e-6; T1/T2, both scaling conventions, loss masks and padded-column invariance |
| Alpha0 exact parity and frozen teacher through training/errors | Exact CE loss/gradient/update/dropout RNG test with teacher factory forbidden; saved CE/alpha0 trajectories/weights/report exact; teacher/student forward/backward failures and deliberate buffer mutation restoration; final fingerprint unchanged |
| Vocabulary/padding/tokenizer/provenance/ownership checks | Logical vocabulary/context/source/cache/byte-table/hash mismatches reject; actual teacher/student physical padding and softcaps may differ with real-vocabulary normalization; nonstudent optimizer ownership rejects |
| Tiny same-corpus sequential example, costs/labels/clean validation | One teacher plus three complete 36-update students; original-label/input hashes, raw/weighted components, actual checkpoint hashes and costs; fixed clean report never invokes teacher |
| Existing regressions, defaults and attribution | 160 passing tests including prior source/frozen-soup/window/allocation tests; legacy configs decode disabled; default existing methods retain their behavior |
| GitHub field notes/revision/results/exclusions before closure | Criterion mapping posted to #13 with implementation/evidence commits; issue remains open pending review/merge, parent open, empirical improvement and unsupported paths unclaimed |

### Actual learning and accounting

Teacher: width48/depth3/seed43. Students: width32/depth2/seed42. All use the
same 438 unique authored training tokens, vocabulary256/context16/heads4, six
epochs, batch2/accumulation2, existing optimizer/schedule, fixed live candidate,
CPU FP32 SDPA, one thread and a 60-second per-run cap under the shared240-second
workflow budget. Each completed36 updates,72 objective calls,2,304 input slots
and2,210 valid training targets. These repeated presentations are not fresh data.

| Declared run | Initial clean train CE | Final clean train CE | Report CE (nats/token) | BPB (bits/byte) |
| --- | ---: | ---: | ---: | ---: |
| Teacher, different size/seed | 5.545396634234 | 0.215764136172 | 0.433731497788 | 0.625742280936 |
| Student ordinary CE | 5.546032334408 | 0.304335082450 | 0.501712775812 | 0.723818533614 |
| Student alpha0 | 5.546032334408 | 0.304335082450 | 0.501712775812 | 0.723818533614 |
| Student alpha0.5, T2, T-squared, constant | 5.546032334408 | 0.318238008959 | **0.546497507793** | 0.788429244351 |

Both ordinary and distilled students learned the diagnostic, but distillation had
**worse** report CE by0.044784731981 nats/token. CE/alpha0 loss histories, every
checkpoint tensor and report metrics matched exactly. Report uses123 valid
targets/bytes. The larger teacher is a provenance/supervision artifact, not an
equal-compute comparison against the student. No hyperparameters or candidates
were chosen from report scores.

The distilled student's first update recorded raw CE5.546444177628, raw
KL2.001374661922 and mixed loss6.775971412659. Its last recorded minibatch update
had raw CE0.381750807166, raw KL0.032300469466, scaled KL0.129201877862 and
mixed loss0.255476340652. These mixed training-objective values are not clean
whole-split next-token CE and must not replace the table's clean metrics.

The frozen teacher completed72 online inference calls over2,304 additional input
slots/recurrent visits, with no teacher backpropagation. All original-label/input
hashes matched the replayed source loader. Its initial/final tensor, buffer,
gradient-flag and mode fingerprints matched; no integrity restoration occurred in
the actual diagnostic. Mutation/exception cleanup was tested separately.

| Cost scope | Measured seconds |
| --- | ---: |
| Teacher wall through scoring/checkpoints | 4.925378 |
| Original teacher including final serialization/hashing | 4.941886 |
| Ordinary CE student wall | 1.710620 |
| Alpha0 student wall | 1.790703 |
| Distilled student wall | 2.215013 |
| Teacher load/verification/snapshot inside distilled wall | 0.040738 |
| Online teacher inference component inside distilled wall | 0.284536 |
| Charged standalone distilled method: student wall plus original teacher | 7.156902 |
| Whole sequential workflow, teacher trained once | 11.886193 |
| Final workflow manifest serialization/hashing, separate | 0.058508 |

The shared budget is checked inside recorded work boundaries, not only between
runs. Per-run final serialization, provenance binding and protocol verification
explain why the whole workflow exceeds the sum of reported run-wall timers.
Cold setup and a single CPU seed pair preclude throughput conclusions; component
teacher load/inference times are already inside student wall and must not be
added twice. Teacher checkpoint storage was439,847 bytes, private tensor snapshot
storage432,384 bytes, and returned-logit storage high-water32,768 bytes. These
are not certified peak-process memory measurements. Costs are empirical estimates.

## Follow-ups and remaining limits

- [#14](https://github.com/ThePyProgrammer/slowrun/issues/14) owns perturbed
  teachers and matched clean-distillation controls; it depends on this component's
  review/merge. This clean teacher baseline does not implement perturbations.
- [Parent #1](https://github.com/ThePyProgrammer/slowrun/issues/1) retains the
  remaining research roadmap and any newly budgeted comparisons. A new teacher,
  alpha/temperature schedule or positive-result search requires a new protocol.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) and
  [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) retain their existing
  distributed/hardware campaign scopes. No GPU or Tiny campaign was run or added.

Only eager CPU FP32 SDPA/plain Torch CE with a single verifiable same-corpus
teacher is covered. AMP/GPU/compile/FP8/MTP/meta/MIR/noisy or transformed inputs,
window schedules, teacher chains and synthetic text remain excluded. Annealing
has unit coverage but no live comparison here. Integrity hashes/snapshots do not
certify dishonest provenance/code, and metadata does not implement exact training
resume. Later functional changes need new checks; evidence publication is docs only.
