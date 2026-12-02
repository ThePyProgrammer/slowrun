# Early perturbed-teacher contract (version 1)

Recorded for issue #14 before implementation/saved diagnostics. Baseline main:
`96a6d2c1713767fd6c50d1cd43752b7aa10bb38e`.

## Source and selected scope

Reviewed [Cai et al., arXiv:2611.11598v1, sections2/5 and appendixD](https://arxiv.org/html/2611.11598v1).
Use its additive token-space noise family: add sigma times a sparse Gaussian
combination of k=8 uniformly drawn logical-vocabulary embeddings, sampled with
replacement per position; coefficients have variance1/k before scaling. The paper
also tests independent teacher/student draws. We choose separate side streams so
teacher-only and both controls share their teacher draws, and student-only/both
share their student draws. No document or neighboring-token blending.

This adapts the noise to #13's same-corpus teacher and existing mixed CE/forward-KL
alpha/temperature baseline. It does not copy the paper's external teachers, pure-KL
loss, data, schedules or gain claims. Transfer to a restricted-data teacher remains
an empirical question, not an implementation acceptance requirement.

## Proposed API and invariants

Add explicit GPT.forward_features_from_embeddings / forward_from_embeddings
methods accepting B,T,width floating embeddings. Preserve input normalization
exactly once, normalized anchor mixing, positions, document metadata, execution
plans, recurrence/backprop-pass policy and final normalization/readout. The integer
path retains its operations; external embeddings retain parameter/input gradients.

Add default-off DistillationSpec.perturbation with mode in none/teacher/student/both,
finite sigma>=0, integer k(default8), until_update>=0, seed and protected logical IDs.
Active iff sigma>0, mode includes the side, and0<=attempted update index<until_update.
Require until_update<original planned horizon so a clean phase exists. Early stops
do not compress/restart the schedule. Alpha0 never samples noise or invokes teacher;
reject positive-noise configurations with base alpha0 to avoid an undocumented CE
augmentation policy. Effective alpha0 under annealing remains ordinary CE.

At each active valid input position, independently sample k IDs from allowed real
vocabulary (never padded/protected IDs), and k N(0,1) weights scaled by sigma/sqrt(k).
Add sum(weight * that model's embedding(sampled ID)) to its original input embedding,
before the unchanged input norm. Do not normalize/sum-to-one coefficients. Padding
document positions and protected original tokens receive no noise. All-unsupported
positions, sigma0, mode none and late-clean stages perform no random draws or extra
embedding lookups. No eligibility decision or seed reads labels, loss masks or
future token values. Original CE labels and valid-target masks remain unchanged;
student-side noise affects the shared student CE/KL forward, not a second clean pass.

Use isolated CPU SHA256(seed,rank,planned_update,microbatch,side,substream) generators
for token-ID and Gaussian draws. Side keys do not include mode or token contents.
Sampling depends only on shape, explicit identity and static vocabulary/protection;
fixed-shape future-token changes cannot alter a prefix's draws. Record seeds, draw
hashes, noise units/location, actual eligible positions/lookup vectors and schedule.
Different teacher/student widths use their own embedding tables, never shared
latent vectors or a dimension-based noise scale.

Keep the teacher in its existing private eval/no-grad, RNG-preserving and version/
fingerprint-checked lifecycle. It may consume a validated noise draw through the new
embedding API; no weight/buffer mutation or gradients. The student path remains
differentiable. Clean evaluation always uses integer inputs without noise. Same
source/tokenizer/context/real-vocabulary checks and original teacher costs persist.
Initial runtime scope remains eager CPU FP32 SDPA/Torch CE distillation with existing
accumulation/recurrence; all #13 incompatible combinations still reject.

Record noise preparation and enclosing teacher/student costs, extra embedding lookup
counts, realized RMS/coefficients in token-space units, stage/identity/draw hashes,
original labels/inputs and immutable teacher artifact hashes. Separate generated
lookup IDs from fresh corpus tokens and repeated original input presentations.
Costs are empirical; no automatic throughput/peak-memory or gain-per-minute claim.

## Frozen validation and bounded diagnostic

- Embedding path versus integer path: outputs and parameter gradients at CPU FP32
  rtol1e-5/atol1e-6, including normalized residual anchors, U-Net/shared recurrence,
  explicit positions, documents and gradients through external embeddings.
- Direct sparse-noise projection/gradient reference, protected/padded IDs, separate
  teacher/student streams and deterministic repeated identities. Check all zero/
  disabled/late cases consume no extra RNG or embedding-path calls. Exact clean
  distillation parity at rtol0/atol0 for zero-noise controls where operations match.
- First/last/exact transition, invalid horizon/types and early-stop stage tests;
  no teacher/student-side cross-effects. Future-token/future-document changes cannot
  change earlier logits or teacher target probabilities under fixed-shape draws.
  Teacher state and caller RNG remain unchanged after normal/error paths.
- Config/legacy decoding, provenance, original labels/counts, checkpoint metadata,
  all original offline regressions and independent-reference tests must pass.
- Freeze one teacher protocol and all five complete student templates before any
  training. Same authored ASCII source as #13; teacher width48/depth3/seed43;
  students width32/depth2/seed42, vocab256/context16/heads4, six epochs,
  batch2/accumulation2,36 updates, existing optimizer/schedule, fixed live candidate,
  CPU FP32 SDPA, one thread,60-second per-run caps and shared360-second budget.
- Bind only the actual completed clean teacher artifact after teacher training;
  freeze every full student protocol before any student runs. Student controls:
  clean distillation, both/sigma0, teacher-only, student-only, both. All retain
  alpha0.5,T2,T-squaredTrue,constant; noise uses sigma0.4,k8,seed1729,
  until_update18,protected_ids empty. First18 updates noisy as selected, last18 clean.
- Require complete finite learning diagnostics (final clean training CE below initial),
  matched updates/input/target counts, exact clean/sigma0 loss-history/checkpoint/
  report parity, unchanged teacher fingerprints, valid hashes and scheduled noise
  counts. Publish all report CE/BPB results without choosing the winner on report.
  No improvement is required; no post-result schedule/noise/hyperparameter changes.
- Equal-budget preparation means the same frozen update horizon and60-second ceiling
  for each paired student; measured wall/costs may differ. This is not a validated
  iso-wall-time production comparison. Charge original teacher training once in the
  joint workflow and to each standalone method; do not add in-wall inference twice.
- Shared budget checks at existing work boundaries; no preemption of individual Torch
  calls. Preserve incomplete/failure records. Time initial plan preparation and final
  manifest serialization separately; do not imply certified bounds or GPU results.

Any changed empirical grid, budget or promotion rule needs a new version before
results. #1 retains the research roadmap; #3/#18 retain their existing distributed/
hardware scopes. Document blending, adjacent blending, full paper reproduction,
external pretrained teachers and successful empirical transfer remain excluded.
