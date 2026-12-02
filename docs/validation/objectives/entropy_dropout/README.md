# Cached entropy-guided dropout validation

Validated implementation: `fb84d7d0c4fc438a587508d7f07f46e64133e732` on 2026-12-01. Baseline main:
`93ffaf53e35e5a9ac8742338595cb7cd233ee521`. [Issue #15](https://github.com/ThePyProgrammer/slowrun/issues/15)
tracks review/merge. Dependencies #2/#6 are complete; #14 supplies the embedding
API. Successful saved training ran once at this clean functional revision;
subsequent evidence publication changes documentation only. Parent #1 remains open.

## Explain it to me like I'm 10: before and after

We can now hide some input text pieces while keeping the original answers. A
frozen scorer estimates uncertainty about each piece from its preceding text.
The targeted policy hides selected low-uncertainty inputs; the random control
hides exactly the same number in other eligible places. Both replace the input's
vector with a fixed average vector. This is different from removing an answer
from the training loss. In this tiny run, targeting was less harmful than random
masking, but both scored worse than ordinary clean training. Better generalization
was a hypothesis, not a requirement or a demonstrated result.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Prepare study | Original training data and optional corruption policies | **Freeze a same-corpus scorer and all four complete student templates** before training |
| 2. Score source | No contextual entropy cache | **Verify completed plain-CE scorer; compute distribution entropy from causal document prefixes**, never report data |
| 3. Align cache | Packed tokens/documents without source positions | Opt-in **original source indices follow both document and row shuffles**; default loader output stays unchanged |
| 4. Freeze controls | No entropy/dropout artifact binding | **Bind only actual scorer/cache descriptors and freeze all four full protocols before any student run** |
| 5. Choose inputs | Integer model path or configured unrelated policy | Optional **fixed low-entropy gate, sigmoid curriculum and isolated random draws**; random placement matches each targeted per-row count |
| 6. Predict/update | Ordinary embeddings -> model -> original CE | Selected inputs use a **detached, static initial-student vocabulary mean before input norm**; original targets/loss masks and single student forward remain |
| 7. Evaluate/account | Clean next-token evaluator and training costs | Same clean evaluator; **exact zero-strength control, scorer/cache provenance, costs and mask/source hashes** |

These events describe implemented/executed behavior. Entropy measures the spread
of a probability distribution; here it is in nats. CE is cross entropy in nats per
predicted token (lower is better), and BPB is bits per byte, reported separately.
No fixed mask, cache file or completed run alone establishes useful learning.

## Code changes (TL;DR)

Implementation commit: [fb84d7d](https://github.com/ThePyProgrammer/slowrun/commit/fb84d7d0c4fc438a587508d7f07f46e64133e732).

- [`entropy_cache.py`](../../../../src/slowrun/training/entropy_cache.py):
  `categorical_entropy` computes real-vocabulary predictive entropy; `build_entropy_cache`
  shifts each causal prediction to its following original source token; immutable
  `EntropyCacheArtifact` binds tensor/file/source/scorer/packing identities and costs.
  Document-first tokens are ineligible, with no invented BOS. Chunk boundaries
  reset context, explicitly distinct from later shuffled training rows.
- [`DocumentBatches`](../../../../src/slowrun/data/document_batches.py),
  [`build_batches`](../../../../src/slowrun/experiment.py) and
  [`StudyData.batches`](../../../../src/slowrun/studies/data.py) carry opt-in
  training-only source indices through the existing shuffles without changing
  tokens, labels, counts or default/evaluation metadata.
- [`EntropyDropoutSpec`](../../../../src/slowrun/training/config.py) adds an
  optional defaultNone training policy, original-horizon sigmoid schedule, modes,
  protected IDs and a verified cache requirement for positive strength. Unsupported
  objective/policy combinations reject. [`TeacherArtifact.verify`](../../../../src/slowrun/training/teacher.py)
  now also rejects entropy-regularized scorers/teachers as plain-CE artifacts.
- [`EntropyInputDropout`](../../../../src/slowrun/training/entropy_dropout.py)
  validates batch/source alignment, freezes the initial student's logical-vocabulary
  mean, computes the fixed train gate, samples isolated masks and matches random
  per-row counts. `replace_with_mean` retains unmasked input gradients; the static
  replacement is detached. Labels/loss masks never select the masked inputs.
- [`Trainer`](../../../../src/slowrun/training/trainer.py),
  [`StudyProtocol`](../../../../src/slowrun/studies/protocol.py) and
  [`run_study`](../../../../src/slowrun/studies/runner.py) wire the policy, clean
  bypass, identities, checkpoint metadata, work counters and separate scorer/cache
  costs. No online scorer runs during student training or evaluation.
- [`entropy_dropout_study.py`](../../../../examples/entropy_dropout_study.py)
  freezes the full workflow, binds all controls before students, propagates the
  shared budget and checks saved parity/counts/learning. Twelve new tests in
  [`test_entropy_dropout.py`](../../../../tests/test_entropy_dropout.py) cover
  independent references and lifecycle/provenance invariants. See [usage](../../../entropy_dropout.md).

Abridged literal implementation excerpt; surrounding context omitted:

```python
def replace_with_mean(model,tokens,mask,mean):
    if mask.shape!=tokens.shape or mask.dtype!=torch.bool or mean.shape!=(model.spec.width,):
        raise ValueError('Mean replacement needs a matching boolean mask and width vector')
    return torch.where(mask.unsqueeze(-1),mean.detach(),model.embedding(tokens))
```

This excerpt matches the committed function; imports and surrounding code are omitted.

## Validation and completion evidence

The [version 1 contract](protocol.md) and
[GitHub preregistration](https://github.com/ThePyProgrammer/slowrun/issues/15#issuecomment-7335142095)
preceded implementation and saved training. [Matrix](matrix.json) preserves all
four bound student protocols and actual scorer/cache descriptors. [Summary](summary.json)
contains the original full plan/scorer protocol, generation revision, actual data/
tokenizer/cache/checkpoint/hardware identities, costs, 72-call mask audit and hashes.
Both JSON files are unchanged copies of measured local records. No post-result
grid, schedule, budget, tolerance or acceptance changes were made.

| Original criterion | Evidence at validated revision |
| --- | --- |
| 1. Source semantics/design before implementation | Version 1 protocol and GitHub preregistration; source elements, same-corpus/global-threshold/count-matched adaptations, context and exclusions explicitly frozen |
| 2. Hand entropy/order/cache mismatch references | Exact categorical distributions and real-vocabulary padding exclusion; independent per-token causal-prefix reference; first-token handling; changed source/tokenizer/packing/context/byte table/scorer/file checks reject |
| 3. Eligible embedding replacement and original labels | Fixed-mask embedding-row gradient reference; protected/unscored positions stay unmasked; indices follow original shuffles; target/loss-mask changes cannot affect masking; no target loss-mask substitution |
| 4. Zero strength, curriculum and RNG | Full Trainer loss/parameter-gradient/update/dropout-RNG equality to CE at rtol0/atol0; zero cache/embedding/RNG bypass spies; sigmoid endpoints/center and original early-stop horizon; isolated deterministic paired mask streams |
| 5. Tiny scorer/cache/control diagnostic and costs | Fresh scorer plus four students complete 36 applied updates and learn; targeted/random match all per-row counts over 72 calls; clean/zero histories/weights/reports match exactly; scorer stays frozen; 41 artifact hashes and saved source/mask replay verify; scoring/cache costs separately recorded |
| 6. Existing regression suite/defaults/source attribution | All 184 tests pass, including the previous 172 and 12 new tests; legacy codec/default paths preserved; source attribution and deviations in code/usage/protocol |
| 7. GitHub completion field notes | These notes, criterion mapping, validated commit, command/results and exclusions are posted on #15 before resolution; issue stays open pending review/merge |

Command: `.venv/Scripts/python.exe -m unittest discover -s tests -v`.
Result: **184 passed in 141.510 seconds**, including twelve new
tests. Focused entropy tests also passed (12 tests in 9.857 seconds). Test-log hash
is in summary.json. No unresolved test failures or regressions were observed.

Saved diagnostic command at the clean implementation revision:
`.venv/Scripts/python.exe runs/issue_planning/validate_entropy_dropout.py`.
This local-only script calls the public example's freeze/execute functions, then
audits saved hashes and replays source indices, token/label hashes and both masks
using one loader through all six epochs. The repository entry point is
`examples/entropy_dropout_study.py --output <new-directory> --run`.

The scorer and all student templates were frozen before training. Only actual
scorer/cache fields were bound; all four full protocols were frozen before any
student. Data is the existing authored ASCII source/byte tokenizer: 438 unique
training source positions (not distinct vocabulary symbols), 256 real vocabulary
IDs, context 16/heads 4, six epochs, batch 2/accumulation 2, 36 updates, existing
optimizer/schedule, CPU FP32 SDPA one thread, fixed live candidate. Scorer:
width 48/depth 3/seed 43; students: width 32/depth 2/seed 42. Each run had a 60-second
ceiling and shared 360-second execution budget. Initial students had clean train
CE 5.546032334; scorer initial CE 5.545396634.

Each cell made 2,304 original training input presentations,2,210 valid training
predictions and 72 microbatch/objective calls. Scoring separately made 36 scorer
calls over 420 source-prefix input presentations and assigned420 entropy scores;
the 18 document-first tokens remained ineligible. None of that auxiliary scoring
creates fresh corpus data. Report scoring used 123 tokens/bytes, with the clean
standard evaluator and no report-driven candidate selection.

| Cell | Final clean train CE (nats/token) | Report CE (nats/token) | Report BPB (bits/byte) | Child wall (seconds) |
| --- | --- | --- | --- | --- |
| scorer | 0.215764136 | 0.433731498 | 0.625742281 | 5.183248 |
| clean | 0.304335082 | 0.501712776 | 0.723818534 | 1.763823 |
| zero | 0.304335082 | 0.501712776 | 0.723818534 | 1.885442 |
| targeted | 0.332653676 | 0.555047074 | 0.800763661 | 1.883938 |
| random | 0.329399164 | 0.576170510 | 0.831238338 | 1.890893 |

Targeting scored better than matched random masking in this one paired run,
but **both masked variants were worse than clean CE**. This is negative evidence
for improvement under this particular diagnostic, not proof about other datasets,
seeds or budgets. Training CE decreased in every cell. No transfer, statistical
significance, data-efficiency or iso-wall improvement is claimed. No winner was
chosen using report scores.

Clean/zero loss histories, every checkpoint tensor value and report metrics were
exactly equal; checkpoint file hashes differ because policy metadata/configs
differ. Both positive methods used max_rate 0.5/fraction 0.5/midpoint 0.5/sharpness 12,
seed 1729, no protected IDs, and threshold **0.170145631 nats**. Their static
initial-student mean hashes match. Mean replacement occurs before input norm;
logical vocabulary rows include real protected IDs and exclude padded rows.

Across 72 microbatches, each positive policy had 2,209 eligible input presentations
and 1,119 gated presentations, and selected **151 inputs**. Targeted/random
per-row counts, upper bounds, sampled rates, source/label hashes and gate identities
matched at every call; mask locations differed in 40 calls. The postprocessing
audit independently regenerated both masks and verified targeted selections stayed
inside the low-entropy gate. This matches random counts, not its entropy ordering.
Tied scores all pass <=; an exact half-size gate is not promised.

The initial mean, cache/source/scorer hashes and all policies were immutable
through the saved workflow; the scorer's cache-generation provider fingerprint
was unchanged. Scorer/checkpoint/result/manifest hashes were reverified after each
student; no scorer inference occurs during student/evaluation calls. Error tests
exercise student forward/backward failures without changing the mean or scorer.

Original scorer training plus its serialization cost **5.195970 seconds**.
Full cache generation (verification/load, scoring, cache serialization, manifest
serialization/hashing) cost **0.829228 seconds**;
the caller's later descriptor publication is outside that cache timer. Setup
inside student wall cost 0.038230 seconds (targeted) and 0.042696 seconds (random);
mask preparation inside wall cost 0.063724 seconds and 0.070072 seconds respectively.

The joint execution took **17.362110 seconds**, charging the
fresh scorer/cache once and including protocol binding/verification, all children
and enclosing work. Initial plan preparation was separately measured at
2.125714 seconds; final workflow serialization/hashing:
0.066366 seconds; saved-artifact audit:
1.018399 seconds. No saved attempt failed or was selected
away; successful saved training ran once at the clean revision.

For a standalone positive method, measured scorer+cache+child-wall+child-serialization
components total 7.928143 seconds
(targeted) and 7.934756 seconds
(random). Clean/zero student wall+serialization were 1.778243 seconds and 1.903587 seconds;
those methods require no scorer/cache by themselves. Per-method component totals
exclude outer workflow plan/binding/audit/publication work; the joint ledger records
enclosing execution separately. Do not add in-wall setup/masking a second time.
Process startup, preparation-record writing and publication are excluded.

Equal update horizons and time ceilings do not establish equal measured wall time
or comparable throughput. Timers are empirical, with checks at work boundaries;
an individual Torch call cannot be preempted. CPU peak memory was not measured.
Scorer/cache tensors, generated masks and repeated source presentations are
separate from unique training source positions.

Raw checkpoints, entropy tensor/cache manifest, full histories, the local audit
script and test log remain local. Root: `runs/entropy_dropout_validation_v1/`;
test log: `runs/entropy_dropout_tests.log`. Summary.json records41 successful
workflow file hashes and the test-log hash rather than inventing public artifact
URLs. Published summary/matrix retain the exact local record bytes. The public
example, source-policy description and tests explain the independent replay.

## Follow-ups and remaining limits

- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) keeps the research
  roadmap and remaining implementation/transfer work open. #15 contributes the
  portable cache/dropout component and negative diagnostic; it does not complete
  the parent or demonstrate from-scratch FineWeb transfer.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns distributed-runner
  and hardware validation; [#18](https://github.com/ThePyProgrammer/slowrun/issues/18)
  retains its existing Tiny campaign. This diagnostic changes neither campaign
  scope nor hardware evidence and authorizes no additional GPU campaign.
- [#16](https://github.com/ThePyProgrammer/slowrun/issues/16) owns the next separate
  Functional-SAM optimization investigation. It needs its own reference/schedule/
  cost controls; these dropout results do not establish that optimizer.
- [#6](https://github.com/ThePyProgrammer/slowrun/issues/6) supplies earlier input
  corruption controls; [#14](https://github.com/ThePyProgrammer/slowrun/issues/14)
  supplies the completed embedding API. This policy does not compose those
  regularizers or teacher distillation; initial scope is eager CPU FP32 SDPA CE.
  MTP/MIR/meta/corruption/windows/transforms/AMP/GPU/compile/distribution and exact
  training resume are excluded. Handwritten batches must preserve the declared
  packing contract; source indices cannot certify arbitrary caller context.

Source: [Wang et al., section3/appendixA.4](https://aclanthology.org/2026.emnlp-main.902.pdf).
Same-corpus scoring, global frozen quantile and count-matched random placement are
explicit adaptations; domain-adaptation/replay conditions and published gains
are not reproduced. Single paired student seed/authored corpus limits transfer
claims. No duplicate follow-up issue was opened for these documented limits.
Completion is supported at the validated revision; later changes require their
own checks and may regress behavior. #15 stays open pending PR review/merge.
