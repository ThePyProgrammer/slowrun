# Same-corpus teacher/student distillation

Distillation trains a student using both original next-token labels and the
probabilities of a frozen teacher. `ObjectiveSpec.distillation` is default off.
The supported same-corpus workflow requires a completed, verifiable plain-CE
teacher study; a bare external checkpoint cannot establish a fixed-data result.

```python
from slowrun.training import (
    TeacherArtifact,
    DistillationSpec,
    ObjectiveSpec,
    TrainingSpec,
    Trainer,
)

teacher = TeacherArtifact.from_study('runs/teacher/protocol.json', 'runs/teacher/run')
objective = ObjectiveSpec(
    distillation=DistillationSpec(
        teacher=teacher,
        tokenizer_sha256=datasets['train'].tokenizer_sha256,
        training_cache_sha256=datasets['train'].identity()['cache_sha256'],
        alpha=0.5,
        temperature=2,
        temperature_squared=True,
        anneal='constant',
    )
)
trainer = Trainer(student, TrainingSpec(objective=objective))
```

For fixed-data claims, use `StudyProtocol`: it verifies the student's actual
training split, byte table and tokenizer against the teacher evidence. The direct
Trainer API checks declared identities but cannot certify the origin of arbitrary
batches supplied by a caller. Provenance hashes detect accidental changes, not
dishonest declarations or semantic duplicates.

The loss is `(1-alpha)*CE + alpha*(T*T if enabled else 1)*KL(teacher || student)`.
CE uses untempered student logits. Forward KL normalizes each model's existing
softcapped **real-vocabulary** logits at temperature T, sums over vocabulary and
averages over the same valid targets. Physical padded columns are excluded, even
when teacher/student padding sizes differ. Original ignored labels and loss masks
apply to both branches. There is no teacher-generated text or relabeling.

Alpha0 delegates to ordinary CE without loading or invoking a teacher. Optional
`anneal='linear'` starts at alpha and reaches0 at the last planned update for
horizons longer than one; a one-update horizon uses alpha. An early stop retains
the original denominator. This schedule has reference tests; the saved diagnostic
uses constant alpha and does not claim empirical annealing benefits.

`FrozenTeacher` privately loads FP32 weights under preserved CPU RNG and keeps
them outside student parameter/optimizer ownership. It runs eval/no-grad on the
same token/document/position inputs, using its own configured recurrent passes.
It snapshots tensors once, checks versions around inference, restores detected
accidental mutations before raising, restores modes/RNG on exceptions and checks
state fingerprints at study boundaries. This is not a defense against dishonest
code bypassing version tracking. The saved checkpoint file is not updated.

Teacher and student must share logical vocabulary/context, tokenizer and training
split. Width, depth, softcap and physical padding may differ. The teacher must be
a fixed-live plain CE CPU FP32 SDPA study, without data transforms, noise, meta,
window schedules or a previous distillation chain. Student scope is eager CPU
FP32 Torch CE, with accumulation and sequential/U-Net/recurrent execution.
AMP/GPU/compile/FP8, MTP/meta/MIR, transformed/noisy inputs and window scheduling
are rejected. #14 owns perturbed teachers as separate work.

Training history records raw/weighted CE and KL, alpha/T conventions, original
input/label hashes, valid targets, teacher/student forward work and measured
components. Clean evaluation always uses ordinary CE and never calls the teacher.
Checkpoint metadata retains the objective and artifact declaration; this does not
implement complete training resume. Legacy configs decode with distillation off.

Student wall time includes teacher verification, loading/snapshot and online
inference. Original teacher training/serialization is an additional external cost.
`distillation.charged_method_seconds` combines those scopes; `teacher_seconds`
describes a component that partly overlaps student wall, so do not add it again.
Snapshot/checkpoint/returned-logit storage is recorded, not certified process
peak memory. Provider counters retain teacher work from failed student attempts;
completed-update rows alone can omit an in-flight attempt. Timings are empirical.

Freeze teacher/CE/alpha0 protocols and the positive student's complete template
without training:

```powershell
python examples/distillation_study.py --output runs/distillation_plan
```

Add `--run` using a fresh directory to train the teacher, bind only its actual
artifact paths/hashes to the frozen positive template, freeze that full protocol,
then run all three students. Unknown checkpoint hashes are not invented ahead of
training. Each run has a60-second cap; the shared240-second budget is checked
inside recorded training work boundaries. Preparation/final manifest serialization
are separate. Individual Torch calls cannot be preempted; partial/failure records
remain incomplete. Original teacher training is charged once in the joint workflow
and remains charged to a standalone distilled-method comparison.

See the [frozen contract](validation/objectives/distillation/protocol.md).
The source motivation is the pinned
[unlimited-track trainer](https://github.com/qlabs-eng/slowrun/blob/4eb2cce258b9edb97862f65349e130507d7c433c/unlimited/train.py)
and [Han et al.'s report](https://seungjuhan.me/logit-distillation-pretraining/).
Neither distillation nor this CPU diagnostic guarantees better eventual loss,
equal-budget efficiency, or FineWeb/Tiny performance.
