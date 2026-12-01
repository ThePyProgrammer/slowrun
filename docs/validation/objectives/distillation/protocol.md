# Same-corpus teacher/student contract (version 1)

Preregistered for issue #13 before implementation and saved training diagnostics.
Baseline main: `b1c1254f571eaef3b2841f2a12845e408a87cdec`.

## Source and chosen semantics

Reviewed the pinned [unlimited-track trainer](https://github.com/qlabs-eng/slowrun/blob/4eb2cce258b9edb97862f65349e130507d7c433c/unlimited/train.py)
and [Han et al.'s July report](https://seungjuhan.me/logit-distillation-pretraining/).
The source uses a preceding frozen teacher with mixed hard CE and forward KL.
Teacher bias and cost mean distillation does not guarantee better eventual loss.
This scope implements one same-corpus teacher, not multi-generation chains,
teacher ensembles, external pretraining or perturbed/synthetic inputs.

Add default-off ObjectiveSpec.distillation with explicit alpha in[0,1], positive
temperature T, temperature_squared bool(defaultTrue), and anneal='constant' or
'linear'. For valid original next-token targets only, use

    (1-alpha_eff)*CE(student, labels)
        + alpha_eff * (T*T if temperature_squared else 1) * KL(teacher || student)

CE is untempered. KL normalizes the real-vocabulary logits after each model's
existing readout/softcap, then averages the sum over vocabulary across valid
tokens. Exclude padded vocabulary columns. Apply the same ignored-target/loss
mask to both terms; preserve original labels, token IDs, positions and documents.
Linear alpha uses alpha*(1-step/(total_steps-1)) for horizons>1, first alpha and
last0; a one-update horizon uses alpha. Stage indices use the original planned
horizon, not early-stop length. Effective alpha0 delegates to ordinary CE and
performs no teacher inference; base alpha0 also avoids teacher loading entirely.

TeacherArtifact is an immutable declaration of actual checkpoint, frozen teacher
protocol, completed result and artifact-manifest paths/hashes; include source
revision, tokenizer identity and training-cache hash. Verify all actual files,
protocol/checkpoint linkage, completed applied horizon and original teacher costs.
Require an ordinary CE, fixed-live, CPU FP32 SDPA teacher study without external
teachers, data transforms, noise, meta-gradients or window schedules. Verify
the teacher/student logical vocabulary/context, tokenizer/byte table and full
training split identity match; physical padding/model width/depth may differ.
Student report/calibration splits must remain disjoint from teacher training.
Hashes bind declared evidence, not independent certification of honest provenance
or semantic duplicate detection. Reject unverifiable/external teacher claims.

Load a fresh private teacher with weights_only under preserved CPU RNG, freeze
its parameters, keep it outside the student module/optimizer, and run eval/no-grad
on the same input metadata. Use the teacher's own configured recurrent passes,
not the student's changing training passes. Initial scope: eager CPU FP32 SDPA,
Torch CE, accumulation and sequential/U-Net/recurrent student execution. Reject
AMP/GPU/compile/FP8/MTP/meta/MIR/input-corruption/window-schedule/data-transform
combinations rather than silently composing untested policies. Clean evaluation
continues through ordinary evaluate_model and never invokes the teacher.

Retain a private tensor snapshot, inspect tensor versions around teacher calls,
restore modes/RNG on success and exceptions, and restore detected accidental
teacher mutations before raising. Check tensor/buffer/gradient/flag fingerprints
at study boundaries. Only student parameters can enter optimizer groups. Teacher
checkpoint files remain immutable; report any integrity-restoration events.
This does not defend against dishonest code bypassing tensor version tracking.

Record raw CE/KL, scaled and weighted components, effective alpha/T, original
label/input hashes, valid-target counts and actual student/teacher forward/pass
visits. Record teacher load/verification/snapshot and inference work, original
teacher training/serialization cost, checkpoint/snapshot/returned-logit storage,
plus complete student update/evaluation time. Distinguish original teacher work
outside the student timer from load/inference already inside it; do not double
count or make reused teacher training free. Partial/failed inference keeps
attempted/completed counters and empirical timing; no certified runtime bound.

## Frozen acceptance and bounded example

- Independent hand/scalar CE and forward-KL/gradient references at CPU FP32
  rtol1e-5/atol1e-6, including T=2, both T-squared conventions, ignored targets,
  loss masks, padding invariance and different readout softcaps/padding sizes.
- Alpha0 matches ordinary CE loss/gradients/update/dropout RNG exactly, with no
  teacher loading/forward; linear endpoints and early-stop horizon tested.
- Teacher parameters/buffers/gradients/flags remain unchanged across student
  training and deliberate teacher/student forward/backward exceptions. Test
  detected teacher-buffer mutation restores before failure. Optimizer ownership
  rejects any teacher/nonstudent parameter. No teacher calls during evaluation.
- Reject vocabulary/context/tokenizer/source/cache/byte-table/hash/horizon or
  undeclared-teacher mismatches. Legacy objective records decode disabled;
  checkpoint metadata preserves config/artifact provenance and original labels.
  Run all existing offline tests and new independent-reference/invariant tests.
- Freeze teacher/CE/alpha0 protocols and the complete positive-student template
  before teacher training. Teacher: authored ASCII, seed43, width48/depth3;
  students: seed42, width32/depth2; common vocab256/context16/heads4, six epochs,
  batch2/accumulation2, existing optimizer/schedule, fixed live candidate, CPU
  FP32 SDPA, one thread. Each full horizon36 updates;60-second cap per run.
- Once teacher training completes, bind only its actual artifact paths/hashes to
  the predeclared positive template (alpha0.5,T2,T-squaredTrue,constant), verify
  same-corpus contracts, then freeze the complete positive student protocol before
  any student runs. The unknown teacher checkpoint hash is not invented before
  training. Controls use ordinary CE and alpha0; no report-based selection.
- Whole sequential workflow cap240 seconds, starting before teacher-run preflight;
  preparation/final manifest serialization separately timed. Boundaries cannot
  preempt individual Torch calls. Preserve partial/failure records and mark
  interrupted/over-budget horizons incomplete.
- Require complete finite metrics, verified hashes, static teacher fingerprints,
  exact CE/alpha0 loss history/checkpoint-tensor/report parity and clean final
  student training CE below initial CE. Report all declared CE/BPB results and
  original teacher/student costs without requiring distilled improvement. No GPU,
  equal-wall-time, FineWeb/Tiny or gain-per-minute claim from this example.

Changes to data, schedules, budgets, thresholds or semantics require a new version
before new results. #14 owns perturbed teachers; #3/#18 retain their existing
distributed/hardware scopes. Better eventual loss and broad transfer are not
completion requirements for this portable implementation.
