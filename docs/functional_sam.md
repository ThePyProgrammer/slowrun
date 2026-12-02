# Functional-SAM training steps

[Issue #16](https://github.com/ThePyProgrammer/slowrun/issues/16) adds an opt-in
training-step strategy separate from support/query meta-gradient adaptation.
`TrainingSpec.step_strategy=None` retains the existing path.

```python
from slowrun.training import SharpnessSpec, TrainingSpec, Trainer

training = TrainingSpec(step_strategy=SharpnessSpec(kind='functional_sam', rho=0.05))
trainer = Trainer(model, training)  # eager CPU FP32 SDPA
```

[Singh et al., section4.1/equation11 and appendixC](https://arxiv.org/html/2502.02407v1)
define the finite-perturbation functional VJP. This independent implementation
retains the original CE derivative with respect to returned logits, detaches it,
and applies it through the perturbed model's Jacobian. Ordinary SAM instead
recomputes the loss derivative at the perturbed weights. Neither is the existing
support/query normalized descent update. Preconditioning and Hessian methods are
outside this initial scope; published gains are not reproduced by this API.

For the entire accumulation group, let L be original masked next-token CE,
r=dL/dF(theta), and g=J(theta)^T r. Compute e=rho*g/max(global_L2(g),epsilon),
then assign h=J(theta+e)^T stop_gradient(r) to the original parameters. The
perturbation and residual are detached: no differentiation through e or r, and no
extra addition of the clean gradient. `kind='sam'` selects the separately named
ordinary-SAM diagnostic with the same perturbation geometry. Row loss is clean CE;
Functional-SAM's probe is a VJP, not a perturbed CE loss.

All trainable parameters enter the global L2 direction once, including tied
weights; no preconditioner is applied. Epsilon defaults to1e-12 and clamps only
the norm denominator. Forward/backward/parameters are FP32; the norm's sum of
squares uses FP64 to avoid norm-only overflow. The model function includes the
existing readout softcap and logical-vocabulary slice, so the relevant Jacobian
includes the softcap derivative at each parameter point. Original ignored targets,
loss masks, positions and document attention remain intact.

Both passes use copied parameter leaves and buffers through
`torch.func.functional_call`. Live parameters/buffers stay bitwise unchanged until
the intended outer optimizer call. Outer gradients are assigned only after every
probe succeeds; optimizer momentum/state updates occur once, outside the strategy.
No actual weight perturbation needs undoing. Nonfinite logits/gradients or
exceptions stop before that outer call, retain failure-phase records and restore
entry CPU RNG. An arbitrary failure partway through the outer optimizer itself
does not have atomic optimizer rollback. Custom Python side effects are not
transactionally restored.

Each probe replays its microbatch's clean CPU RNG state, preserving the global
state reached after one clean sweep. Zero radius delegates directly to the
ordinary single-pass path without shadow copies or extra draws. Module modes
follow Trainer; private buffers are cloned per invocation. Snapshot/fingerprint,
shadow storage and detached residual accounting describe scoped tensors, not
process peak memory. Large vocabularies/accumulation groups can make residual
storage expensive; this portable reference does not claim production throughput.

Supported scope: built-in GPT, eager single-device CPU FP32 SDPA/Torch CE,
accumulation, tied weights, recurrence and outer clipping. Unsupported AMP/FP8,
GPU/compile/distribution, meta-gradient/MTP/MIR/distillation/entropy/corruption/
window schedules/data transforms and parameter backward hooks reject. Original
parameter hooks cannot transparently transfer to shadow leaves. Exact training
resume and arbitrary custom-module side-effect rollback are excluded. Recorded
teacher/scorer artifacts reject sharpness-trained models as plain-CE sources.
The allocation planner's plain-CE convenience adapter rejects this strategy until
it has a validated cost model for the additional work.

Run a frozen dry plan, or opt into the short authored-text CPU diagnostic:

```powershell
.venv/Scripts/python.exe examples/functional_sam_study.py --output runs/sharpness_plan
.venv/Scripts/python.exe examples/functional_sam_study.py --output runs/sharpness_run --run
```

All five full protocols are frozen before any training: baseline, zero radius,
Functional-SAM and SAM at36 updates each, plus a72-update baseline. The latter
matches the two-pass methods at144 model forward/reverse microbatch calls using
its own complete72-update LR schedule. It makes twice the original presentations
and optimizer updates; it is a counted-work proxy, not certified equal FLOPs or
actual wall. The36-update baseline supplies an equal-update comparison. Both
comparisons preserve complete declared horizons and distinguish repeated probes
from unique source tokens.

Each run has a60-second ceiling and a shared360-second workflow budget. Initial
preparation and final serialization are timed separately. Snapshots, copies,
direction formation, clean/probe sweeps, optimizer, evaluation and artifact work
remain in their enclosing wall timers. Component times overlap those totals;
do not add them twice. Checks at work boundaries cannot preempt a Torch call.
No positive gain or report-selected winner is required. See the
[version1 contract](validation/optimization/functional_sam/protocol.md) for exact
references, tolerances, controls and acceptance rules.
