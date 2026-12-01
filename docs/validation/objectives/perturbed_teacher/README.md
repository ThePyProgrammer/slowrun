# Early perturbed-teacher validation

Validated implementation: `4ddfaad779793b5c0d39d459d12765334be20d9c` on 2026-12-01. Baseline main:
`96a6d2c1713767fd6c50d1cd43752b7aa10bb38e`. [Issue #14](https://github.com/ThePyProgrammer/slowrun/issues/14)
tracks review/merge; dependencies #2/#13 are complete and parent #1 remains open.
Successful saved training ran once at this clean functional revision. The later
evidence publication changes documentation only.

## Explain it to me like I'm 10: before and after

A teacher gives the student probabilities for possible next text pieces. We can
now add a small random mixture of token embeddings (the vectors representing text
pieces) early in training, then finish with ordinary inputs. We separately test
disturbing the teacher, student or both. The implementation and safety checks
passed, but all three noisy variants scored worse than clean distillation on the
fixed report text in this tiny run. That observation does not prove the idea
cannot work elsewhere. A completed artifact and a useful learning gain are
different things.

| Ordered event | Before (#13) | After (#14) |
| --- | --- | --- |
| 1. Freeze study | Clean same-corpus teacher/student specs | **Five complete student templates before teacher training; all five bound protocols before any student run** |
| 2. Read inputs | Integer tokens become embeddings | Same integer path by default; optional **unnormalized embedding-input API**, input norm exactly once |
| 3. Select phase | Clean distillation throughout | **Original update indices 0–17 noisy,18–35 clean**, with independent teacher/student streams |
| 4. Predict | Frozen teacher and student see original tokens | Selected sides add **Gaussian-weighted random token embeddings before input norm**; original labels/documents remain |
| 5. Form loss/update | Mixed original-label CE and teacher forward KL, student optimizer only | Same alpha0.5/T2/T-squared convention; **student-side noise affects the shared CE/KL forward**, gradients include sampled embedding rows |
| 6. Evaluate | Clean next-token CE/BPB, fixed live checkpoint | Same evaluator and fixed candidate; **zero sigma must exactly match the clean control** |
| 7. Preserve/account | Teacher provenance/state and training/inference costs | Plus **side seeds/draw hashes, eligibility, lookup counts, RMS, phase and preparation/projection costs** |

These rows describe actual implemented/executed behavior; improved robustness was
only a hypothesis. CE is cross entropy, reported in nats per predicted token;
lower is better. KL compares the student's probability distribution with the
teacher's. BPB means bits per byte and is reported separately.

## Code changes (TL;DR)

Functional commits:
[embedding/noise implementation a868134](https://github.com/ThePyProgrammer/slowrun/commit/a8681342a7c996588d99caf6754ce101ad2cde72)
and [canonical-plan fix 4ddfaad](https://github.com/ThePyProgrammer/slowrun/commit/4ddfaad779793b5c0d39d459d12765334be20d9c).

- [`GPT.forward_features_from_embeddings` / `forward_from_embeddings`](../../../../src/slowrun/models/gpt.py)
  share input norm, normalized anchors, positions/documents, recurrence/execution
  and final norm/readout with the integer path; external gradients remain attached.
- [`TokenNoiseSpec` / `DistillationSpec`](../../../../src/slowrun/training/config.py)
  add an optional validated schedule/side/noise config, legacy default None, and
  positive-base-alpha guard. The transition leaves a clean stage in the original
  horizon, including when `max_steps` ends early.
- [`sample_token_noise` / `project_token_noise`](../../../../src/slowrun/training/token_noise.py)
  use isolated CPU SHA256 identities for each side and ID/Gaussian stream, sample
  only logical unprotected vocabulary IDs, and project through each model's own
  embedding table. No labels, loss masks, future-token values or blending enter
  the sampler; protected/padding positions receive no added noise.
- [`FrozenTeacher.logits`](../../../../src/slowrun/training/teacher.py) applies
  teacher projection inside its existing private eval/no-grad/RNG-preserving,
  fingerprint/version-checked lifecycle. Teacher ownership/provenance checks persist.
- [`DistillationObjective`](../../../../src/slowrun/training/distillation.py),
  [`Trainer`](../../../../src/slowrun/training/trainer.py),
  [`StudyProtocol`](../../../../src/slowrun/studies/protocol.py) and
  [`run_study`](../../../../src/slowrun/studies/runner.py) wire original-horizon
  phases, identities, row/provider work accounting, checkpoint metadata and costs.
  Zero/disabled/late phases call the original integer path without extra RNG.
- [`perturbed_teacher_study.py`](../../../../examples/perturbed_teacher_study.py)
  freezes and verifies the five controls, propagates the shared budget, separately
  times preparation/serialization and audits the saved outcomes. The JSON fix
  makes the in-memory plan match its saved representation before verification.
- [`test_token_noise.py`](../../../../tests/test_token_noise.py) supplies twelve
  independent/reference/invariant tests. [Usage](../../../perturbed_teacher.md)
  documents supported runtime, noise units and historical metric names.

Abridged literal diff from the implementation commit; surrounding context omitted:

```diff
+    def forward_from_embeddings(self, embeddings, **kwargs):
+        return self.head(self.forward_features_from_embeddings(embeddings, **kwargs))
```

## Validation and completion evidence

The [version 1 preregistration](protocol.md) was also posted
[on GitHub before implementation](https://github.com/ThePyProgrammer/slowrun/issues/14#issuecomment-7325519515).
The [full bound matrix](matrix.json) preserves all five student protocols and the
teacher descriptor. [Summary](summary.json) contains the original full plan,
teacher protocol, data/cache/code/hardware identities, costs, phase/draw audit and
artifact hashes. Units, tolerances and the negative-result acceptance rule were
frozen before training; no result-driven grid/schedule/budget changes were made.

| Original criterion | Evidence at validated revision |
| --- | --- |
| 1. Source semantics/design before implementation | Version 1 contract and GitHub preregistration; additive token-space family, independent-side draws and exclusions explicitly chosen |
| 2. Embedding zero-path outputs/parameter gradients | `test_embedding_outputs_all_parameter_gradients_anchors_recurrence_and_external_gradients`: FP32 rtol1e-5/atol1e-6, normalized embedding anchors, tied weights, U-Net/recurrent topology, positions/documents, input gradients; separate validation/readout checks |
| 3. Clean/zero parity, no extra RNG, independent controls/transitions | Full Trainer loss/gradient/update/dropout-RNG exact parity; all zero/none/late/no-eligible draws bypassed; direct sparse projection/gradient reference; side/hash controls, invalid horizons, exact transition and early-stop tests; saved clean/zero histories/weights/reports exactly equal |
| 4. Frozen teacher and causality | Future-token and future-document changes preserve earlier student logits and teacher probabilities exactly at fixed shapes; prefix-only loss has zero later-embedding gradient; no-grad/RNG/state tests cover normal/noisy-forward/student-forward/backward failures; all saved provider fingerprints unchanged |
| 5. Complete artifacts and learning diagnostic | Fresh teacher plus five students complete 36 updates; all final clean training CE values below initial; 46 workflow hashes verified; full schedules/noise units/source/costs and source-label replay preserved |
| 6. Existing regressions/defaults/source attribution | All 172 offline tests pass, including existing independent source-reference tests and 12 new tests; legacy codec/default paths retained; paper attribution and deviations explicit |
| 7. Criterion-by-criterion GitHub notes | These notes, validated commit, commands/results, failed-attempt details and exclusions are copied to issue #14 before resolution; issue stays open pending review/merge |

Command: `.venv/Scripts/python.exe -m unittest discover -s tests -v`.
Result: **172 passed in 123.962 seconds**. The full suite passed
once before the preflight rejection (124.775 seconds), then passed again after the
JSON fix; the latter log identity is in summary.json. The only earlier focused
test failure was an incorrect expected history length: four optimizer updates
were being confused with six accumulated microbatch calls. Correcting the test
expectation did not change the loader or training behavior.

Saved diagnostic command at the clean revision:
`.venv/Scripts/python.exe runs/issue_planning/validate_perturbed_teacher.py`.
That local-only audit script calls the public example's freeze/execute functions,
then verifies every recorded hash and replays original input/label hashes using
one loader across all six epochs. The reproducible repository entry point is
`examples/perturbed_teacher_study.py --output <new-directory> --run`.

All cells used the same authored ASCII source/byte tokenizer: 438 unique training
source positions (not distinct vocabulary symbols), vocab 256/context 16/heads 4,
six epochs, batch 2/accumulation 2, 36 updates. Teacher width 48/depth 3/seed 43;
students width 32/depth 2/seed 42. CPU FP32 SDPA, one thread, fixed live candidate,
the existing optimizer/schedule,60 seconds each/shared360 seconds. Each cell made
2,304 original input presentations, 2,210 valid training predictions and 72
microbatch/objective calls; each student additionally made 72 online teacher calls
on 2,304 input positions. No teacher calls occur during clean evaluation. Final
report scoring used 123 tokens/bytes, without report-based selection.

All students had initial clean training CE 5.546032334; teacher initial CE 5.545396634.
Noise controls retained alpha 0.5, T 2, T-squared True, constant, sigma 0.4/k 8/seed 1729,
until_update 18 and no protected IDs. `zero_sigma` used both sides/sigma 0.

| Cell | Final clean train CE (nats/token) | Report CE (nats/token) | Report BPB (bits/byte) | Child wall (seconds) |
| --- | --- | --- | --- | --- |
| teacher | 0.215764136 | 0.433731498 | 0.625742281 | 4.598035 |
| clean | 0.318238009 | 0.546497508 | 0.788429244 | 2.145857 |
| zero_sigma | 0.318238009 | 0.546497508 | 0.788429244 | 2.189325 |
| teacher_only | 0.316498172 | 0.566462811 | 0.817233089 | 2.196102 |
| student_only | 0.340684037 | 0.572542555 | 0.826004305 | 2.158394 |
| both | 0.340319383 | 0.571373614 | 0.824317879 | 2.247463 |

All three noisy report losses are worse than clean distillation in this one
paired run. We publish every fixed result; no transferable benefit or statistical
conclusion follows from this corpus/seed. The small differences in training CE
also do not establish report improvement. Clean/zero checkpoint **tensor values**
match exactly; checkpoint file hashes differ because metadata/configuration differ.

Every active side had 36 noisy calls over 1,152 eligible input positions, adding
9,216 embedding lookups during the first 18 updates. The `both` cell therefore
added 18,432 lookups; all last 18 updates and clean/zero cells added none. These
generated lookup IDs are auxiliary work, not new corpus tokens. The teacher-only
teacher stream matches `both` in seeds, IDs, coefficients and eligibility; the
student-only stream likewise matches its side in `both`. Learned student embedding
vectors may diverge after updates, even when token-space random draws match.
Mean call coefficient RMS was 0.141280252 for teacher draws and 0.142085224 for
student draws. Per-call embedding delta/base RMS and projection costs are retained
in local histories; derived stage summaries are in summary.json. Sigma describes
coefficient scale, not a prescribed embedding-space RMS.

Noise preparation took 0.026346 seconds (teacher-only), 0.024724 seconds (student-only)
and 0.046822 seconds (both). Corresponding early projection totals were 0.015008,
0.015934 and 0.032284 seconds. Preparation is included in student wall; projection
also overlaps teacher inference/student forward-loss timers. Do not add these
overlapping components again. Historical `clean_ce` denotes original-label CE
on the recorded clean/perturbed student input; final training/report CE is clean.

Original teacher training plus its serialization cost **4.612135 seconds**.
The joint execution took 20.644038 seconds, including teacher
once, setup/binding, all students, checks and artifact work inside its timer.
Sum of child walls was 15.535177 seconds. Separately
measured initial plan preparation: 2.003398 seconds;
final workflow serialization/hashing: 0.070113 seconds;
saved-artifact postprocessing: 0.926386 seconds.

| Standalone student method | Teacher original training + child wall + child serialization (seconds) |
| --- | --- |
| clean | 6.776007 |
| zero_sigma | 6.821371 |
| teacher_only | 6.828547 |
| student_only | 6.790142 |
| both | 6.887704 |

Teacher load/inference and noise operations are already inside child wall.
Shared budget checks occur at work boundaries and cannot preempt an individual
Torch call. These are empirical durations with equal update horizons and wall
ceilings, not certified bounds, comparable throughput estimates or an iso-wall
production result. Process startup, preparation-metadata writing and publication
are excluded. CPU peak memory for noise intermediates was not measured; existing
returned-logit storage accounting is not process peak memory.

The first saved attempt at `a8681342a7c996588d99caf6754ce101ad2cde72` failed
**before any training**: saved JSON lists compared unequal to in-memory tuples.
Its failed result has no cell results and records 0.002528 seconds in the execution
timer; initial preparation took 2.087949 seconds. The canonical-plan fix and new
round-trip regression assertion preceded a freshly frozen attempt 2. Both attempts
are preserved, including the rejected attempt's four recorded file hashes. No
training results were discarded or selected, and successful saved training ran
once. This is a fixed preflight defect, not a successful first attempt.

Raw checkpoints, full histories, failed preflight artifacts, the local audit
script and test log remain local. Successful artifact root:
`runs/perturbed_teacher_validation_v1_attempt2/`; rejected root:
`runs/perturbed_teacher_validation_v1/`; test log:
`runs/perturbed_teacher_tests.log`. Summary.json records 46 successful workflow
file hashes, the failed-preflight hashes and the final test-log hash; it does not
invent public checkpoint URLs. Published matrix/summary are unchanged copies of
the local measured records, not edited frozen training artifacts.

## Follow-ups and remaining limits

- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) retains the research
  roadmap and its remaining components. #14 supplies this component's portable
  implementation and negative diagnostic; it does not close the parent.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns the distributed
  runner and hardware validation; [#18](https://github.com/ThePyProgrammer/slowrun/issues/18)
  retains its existing preregistered Tiny candidate campaign. This diagnostic
  neither changes that campaign's scope nor establishes GPU/FineWeb/Tiny gains.
- [#15](https://github.com/ThePyProgrammer/slowrun/issues/15) owns a separate
  cached entropy-guided dropout investigation; it must freeze its own controls,
  scoring costs and validation. These results do not establish that method.
- [#13](https://github.com/ThePyProgrammer/slowrun/issues/13) provides the completed
  clean same-corpus baseline. Its restrictions remain: eager CPU FP32 SDPA, no
  transforms/MTP/MIR/meta/corruption/windows/AMP/GPU/compile combinations. Exact
  training resume, document/adjacent blending, external teachers and a full paper
  reproduction are excluded. Single paired student seed/authored corpus limits
  transfer claims; no further campaigns are authorized by publishing these notes.

Source: [Cai et al., sections 2/5 and appendix D](https://arxiv.org/html/2611.11598v1).
Independent additive token-space noise is adapted to our mixed CE/KL same-corpus
baseline; source teachers, losses/data and empirical gains are not reproduced.
No additional issue was created for already documented limits. Evidence supports
completion at the validated functional revision; future changes need their own
checks and may regress this behavior. Issue #14 remains open pending PR merge.
