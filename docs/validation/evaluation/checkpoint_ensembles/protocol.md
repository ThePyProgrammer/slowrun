# Independent-checkpoint ensemble contract (version 1)

Recorded before implementation/saved diagnostics for issue #10. Functional main
baseline: `6e218e8fa7af9051fcb37dcd96cdcd906e2790aa`; evidence layout migration:
`66d2a00` (documentation/comment-only). Freeze the clean implementation revision
and actual member checkpoint hashes before ensemble inference or fitting.

## Research and design choices

[Baron et al., arXiv:2610.37842v1, appendix B.5](https://arxiv.org/html/2610.37842v1)
combines probabilities and fits member weights on calibration data. Implement
`-log(sum_m weight_m * p_m(correct target))` using logsumexp, not logit or parameter
averaging. This original implementation is separate from frozen TrajectorySoup
profiles; it does not recreate the paper's allocation/snapshot-selection sweep.

Members are immutable declarations of ID, actual checkpoint file SHA-256 and
tokenizer SHA-256. Load fresh private models with weights_only through load_model;
verify checkpoint hashes before/after loading and preserve caller Torch RNG.
Allow differing widths/depths, but require a common logical vocabulary, context,
tokenizer/byte table and full-context fixed-chunk evaluation. First scope: CPU
FP32 SDPA, no adapters, window schedules, TTT or altered evaluator. Reject shorter
attention windows and mismatched checkpoint context. These restrictions are
explicit; original trajectory-soup behavior is not changed.

Cache only valid correct-target log probabilities (FP64 storage from FP32 model
inference), target IDs and their byte counts. Bind complete StudyData split
identity/role, tokenizer, byte-table hash, evaluation contract, ordered input/
target/document/position/loss-mask tensor fingerprints and member hash. Validate
nonempty finite nonpositive log probabilities, token/byte dimensions and integrity
hashes. Persist using weights_only-safe tensors/JSON, exclusive files and hashes.
Byte-count-zero specials still affect CE, while BPB follows existing LossMetrics.

Fitting accepts calibration-role caches only, not a dataset dictionary/report
arrays. All member caches must agree exactly on split identity, target order,
masks, byte table and scoring contract. Candidate IDs/hashes are unique and
ordered. Uniform weights are supported. Fit nonnegative simplex weights by
deterministic maximum-likelihood EM from uniform initialization, using FP64
chunked logsumexp responsibilities, maximum256 iterations, tolerance1e-10 and
chunk_size65536 by default. Record seed42 as provenance (EM consumes no RNG),
candidate/cache hashes, iterations/convergence/loss history and selection time.
Do not claim exact optimization when an iteration limit is reached.

Freeze/save selected weights before producing report caches. Report scoring
requires report-role caches, the same ordered candidates/evaluation contract and
disjoint source ranges/cache/token identities from calibration. Fit cannot read
report arrays through its API. Provenance declarations/hashes detect accidental
changes, not dishonest source declarations or semantic duplicates.

State restoration includes every module's original train/eval flag, including
mixed modes, on success or exception. Do not mutate caller parameters/grad flags.
Private checkpoint loading/scoring preserves caller Torch RNG. Log member load/
inference calls/input-token visits, fitting iterations/time, cache tensor/file
storage and serialization time separately. Sum all costs in the example; cache
reuse does not make original member training/inference free.

## Frozen acceptance and diagnostic rules

- Hand-calculated probability mixtures, singleton/zero weights, different member
  probabilities and extreme negative log probabilities match independent CE/BPB
  references at FP64 rtol=1e-10, atol=1e-12. Singleton checkpoint-cache metrics
  match ordinary FP32 evaluator at rtol=1e-5, atol=1e-6 (reduction precision differs).
- Weights finite/nonnegative, sum to1 within1e-6; deterministic fitting has
  nonincreasing calibration NLL within1e-10 and never accesses report caches.
  Test a calibration-optimal mixture that does worse on independent report data.
- Mismatched input IDs/target order/masks/tokenizers/splits/contexts/windows/byte
  tables and mutated caches/checkpoints fail. Save/load/cache-selection integrity
  round trips; live model modes/weights/RNG restore after deliberately raised errors.
- Independent models of different widths/depths and same-run snapshot files are
  valid members when evaluation contracts agree; no equal architecture requirement.
- Run all existing offline tests including frozen soup tests and new references.
  Keep all existing default training/evaluation behavior unchanged.
- Freeze two authored-text member training protocols before training: seeds42/43,
  width32/depth2 and width48/depth3, common vocabulary256/context16/heads4, six
  epochs, batch2/accumulation2, existing optimizer/schedule, CPU FP32 SDPA, one
  thread, fixed live checkpoint, 60-second boundary-checked budget each. No GPU.
- After training, freeze an ensemble protocol with actual checkpoint hashes,
  exact calibration/report identities, evaluator/byte-table hashes, fitting
  settings/candidate order, uniform/fitted reporting and a 60-second pipeline
  budget before cache inference/selection. Only calibration drives weights.
- Save weights before report inference; record both member/uniform/fitted report
  CE/BPB without choosing the best on report. Require finite completed results,
  verified hashes and valid weights, not an improvement over the best member.
  Publish full protocols, selected weights, counts/timings/storage and exclusions.

Any replacement diagnostic or changed tolerance needs a new version before
execution. #11 owns budget allocation and #3/#18 own target-hardware gains.
Larger ensembles, streaming distributed fitting, GPU/AMP/FP8 and exact training
resume are excluded from this portable implementation's validation claims.
