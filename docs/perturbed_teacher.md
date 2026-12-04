# Early perturbed-teacher distillation

Issue [#14](https://github.com/ThePyProgrammer/slowrun/issues/14) extends the
[same-corpus distillation workflow](distillation.md). An optional early phase adds
random token embeddings to the teacher, student or both, then finishes with clean
inputs. This implements the additive noise family in
[Cai et al., §2/5/D](https://arxiv.org/html/2611.11598v1). It is an adaptation to
our mixed hard-label/KL objective and same-corpus teachers; published gains with
external pretrained teachers do not establish a benefit here.

```python
from slowrun.training import DistillationSpec, TokenNoiseSpec

# Bind teacher and data hashes using the verified #13 workflow.
config = DistillationSpec(
    teacher=teacher_artifact,
    tokenizer_sha256=teacher_artifact.tokenizer_sha256,
    training_cache_sha256=teacher_artifact.training_cache_sha256,
    alpha=0.5,
    temperature=2.0,
    perturbation=TokenNoiseSpec(
        mode='both',
        sigma=0.4,
        k=8,
        until_update=18,
        seed=1729,
        protected_ids=(),
    ),
)
```

`until_update` is an exclusive, zero-based attempted-update boundary: with a
36-update horizon, indices0–17 use noise and18–35 use clean distillation. It must
leave at least one clean update in the original planned horizon. `max_steps`
stops early without compressing the schedule. `mode` accepts `teacher`, `student`,
`both` or `none`; omitting `perturbation` preserves ordinary distillation.

At each eligible position, draw k real vocabulary IDs uniformly with replacement
and k independent Gaussian coefficients with standard deviation sigma/sqrt(k).
Add the weighted sum of that model's own embedding rows **before input
normalization**, without coefficient normalization. Sigma is a token-space
coefficient scale, not an embedding-space standard deviation. Teacher/student
widths may differ. Protected IDs cannot be sampled; original protected tokens and
negative document IDs receive no added noise. Labels and loss masks never decide
noise eligibility. Generated lookup IDs are auxiliary work, not fresh data.

Teacher/student and ID/coefficient streams have isolated CPU generators keyed by
seed, rank, original update index, microbatch and side. A side's draws match its
draws in the `both` control. This matches random IDs and coefficients; learned
student embedding vectors may diverge after updates. Fixed-shape future-token/document changes cannot
change a prefix's draws. Zero sigma, disabled side, late-clean and all-ineligible
batches bypass all random draws and use the original integer model path.

The private teacher remains in eval/no-grad mode outside the student optimizer.
Student-side noise changes the shared CE/KL forward; it does not add a separate
clean CE pass. Historical loss key `clean_ce` therefore means original-label CE
on the recorded student input; inspect `hard_target_ce_input` for clean versus
perturbed. Final training/report evaluations are always clean, ordinary next-token
CE/BPB, and never invoke the teacher. Base alpha0 with positive active-side noise
is rejected; an annealed effective alpha0 takes the existing ordinary-CE bypass.

`GPT.forward_features_from_embeddings` and `GPT.forward_from_embeddings` also
support external unnormalized B,T,width floating inputs matching the model table's
dtype/device. Both retain gradients and apply the same input norm, normalized
anchors, positions/documents, execution plan, recurrence and final norm/readout.

The initial supported runtime is eager CPU FP32 SDPA, with the #13 exclusions:
no AMP/GPU/compile, transforms, MTP, MIR, meta-gradient, corruption or attention
window schedules. Document/adjacent blending and full paper reproduction are
excluded. There is no exact-training-resume RNG/loader restoration guarantee.

The paired diagnostic freezes the teacher and five complete student templates
before training; only actual teacher-artifact fields are bound afterward, then
all five student protocols are frozen before any student run:

```powershell
.venv/Scripts/python.exe examples/perturbed_teacher_study.py --output runs/noise_plan
.venv/Scripts/python.exe examples/perturbed_teacher_study.py --output runs/noise_run --run
```

The second command opts into six short authored-text CPU runs, each capped at
60seconds with a shared360-second execution budget. The plain invocation only
freezes a plan. Initial preparation and final serialization/hashing are timed
separately. Teacher training is charged once jointly and to each standalone
method; inference/projection already overlap student wall time. Noise preparation,
side seeds/hashes, eligible positions, lookup counts and realized RMS are logged.
Bounds are checked at work boundaries, not preemption of a Torch call.

See the [frozen validation contract](validation/objectives/perturbed_teacher/protocol.md)
for tolerances, comparison rules and exclusions. Equal update counts and time
ceilings do not imply equal measured wall time or a Tiny Track result.
