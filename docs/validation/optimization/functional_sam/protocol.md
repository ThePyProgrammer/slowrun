# Functional-SAM contract (version 1)

Recorded 2026-12-02 for issue #16 before implementation/saved diagnostics.
Baseline main: `0af675d9c8f23e75bb76d1caae0a59b80adf116b`. Dependency #2 complete.

Source: [Singh et al., arXiv:2502.02407v1, section4.1/equation11 and appendixC](https://arxiv.org/html/2502.02407v1).
Use the finite-perturbation functional VJP, not penalty-SAM or a Hessian method.
The secondary [forgetting study](https://arxiv.org/abs/2605.02105) does not establish
a Slowrun CE gain. Independent PyTorch implementation; no copied JAX snippet.
Preconditioned/angle-SAM, full paper reproduction and guaranteed gains are excluded.

## Update definition (symbolic pseudocode)

For the whole optimizer accumulation group, original valid targets/masks and the
model's returned logical-vocabulary, already-softcapped logits F:

```
L = sum_i (valid_count_i / total_valid) * CE(F(theta, x_i), y_i)
r_i = stop_gradient(dL / dF_i(theta))
g = sum_i J_i(theta)^T r_i
e = stop_gradient(rho * g / max(global_L2(g), epsilon))
Functional-SAM: h = sum_i J_i(theta + e)^T r_i
Ordinary SAM diagnostic: h = dL(theta + e)/dtheta
assign h to the original parameters; clip if configured; one outer optimizer step
```

All trainable parameters enter the norm/perturbation exactly once, including tied
weights. No perturbation preconditioner; norm is global L2, epsilon1e-12. Forward/
backward/parameters remain FP32; accumulate the norm's sum of squares in FP64 to
avoid norm-only overflow. The original CE derivative is detached and retained
only for Functional-SAM. Do not differentiate through g/e/r or add the clean g
again. Softcap derivatives belong to each model Jacobian, including at the probe.
Unused parameter gradients remain None; all valid microbatches share one direction.

## API, state, RNG and scope

DefaultNone TrainingSpec.step_strategy; SharpnessSpec kind functional_sam or sam,
rho>=0 finite, epsilon>0 finite. Serialized supported-only geometry fields:
global_l2/identity/all_trainable/replay_clean. Keep MetaGradientSpec separate.
rho0 delegates directly to the existing one-pass Trainer path, with no shadow
copies or extra draws, so loss/gradients/update/RNG match baseline exactly.

For positive radius, use torch.func.functional_call with copied parameter leaves
and buffers for both passes. Original parameter/buffer tensors and ownership stay
bitwise unchanged through strategy success/errors/nonfinite stops before the
intended outer update. No optimizer call/state/momentum update happens inside the
strategy. Original gradient assignment occurs only after all probes succeed.
Snapshot/fingerprint checks and failed-attempt state identify phase and counts.
An arbitrary failure partway through the outer optimizer itself is not a promise
of atomic optimizer rollback; this work protects the inner perturbation lifecycle.

Replay each microbatch's clean CPU RNG state for its probe, then retain the global
state after one clean sweep. On strategy failure, restore its entry CPU RNG.
Buffers are private copies per invocation; model train/eval follows Trainer.
Built-in GPT, eager CPU FP32 SDPA/Torch CE only, with accumulation, document masks,
positions, tied weights, recurrence and outer gradient clipping. Reject AMP/FP8/
GPU/compile/distributed execution, meta/MTP/MIR/distillation/entropy/corruption/
window schedules/data transforms and original-parameter backward hooks. Exact
resume and arbitrary custom-module side-effect rollback are excluded.

Record clean/probe forward/reverse calls, source/label hashes, valid targets,
clean CE, ordinary-SAM probe CE (not a Functional-SAM loss), norm/radius/actual
displacement, detached residual bytes, scoped shadow storage, stage times, RNG
hashes, original fingerprints, failure phase and outer-update status. Account for
all actual model passes via the existing study observer. Probe reuse does not add
new unique source tokens; report original presentations separately from passes.

## Frozen validation and bounded diagnostic

Independent analytic nonlinear tiny-model Jacobians/CE residuals, including masks
and softcap, must match nonzero-radius functional gradients and a hand-calculated
complete SGD/momentum/decay update at FP32 rtol1e-5/atol1e-6. Compare accumulation
and a real GPT Jacobian reference; test ordinary SAM and support/query descent
produce distinct gradients on a nondegenerate case. Test exact rho0 baseline
loss/gradient/update/dropout-RNG parity; replay states; original bitwise parameter/
buffer/ownership preservation after success and errors/nonfinite gradient stops;
optimizer states update once only; codec/checkpoint/failure records and explicit
unsupported-mode errors. Run the full existing offline suite.

Freeze five full protocols before any saved training: baseline36, zero36,
functional36, sam36, baseline_workmatched72. Existing authored ASCII/byte tokenizer,
vocab256/context16/width32/depth2/heads4, seed42, batch2/accumulation2, CPU FP32 SDPA
one thread, fixed live, same existing optimizer/schedule policies. First four:
six epochs/36 updates; work-matched baseline:twelve epochs/72 updates, with its
own complete72-update schedule. Positive rho0.05, epsilon1e-12, no preconditioner.
60seconds each, shared360seconds. Initial preparation and final serialization
separately timed; checks at work boundaries, not preemption of a Torch operation.

Equal-work proxy: baseline_workmatched, functional and sam each execute144 model
forward/reverse microbatch calls. This matches counted model passes, not certified
FLOPs or actual wall, because copies/VJP/CE/storage costs differ. The work-matched
baseline makes twice the original presentations/updates; same-source reuse and
complete LR horizons remain explicit. baseline36/zero36 provide equal-update and
exact-zero controls. Do not label either comparison a production iso-wall result.

Require every cell finite/complete with final clean train CE below initial;
baseline36/zero36 exact history/tensor/report equality; same original source/counts
for the36-update cells; clean/probe work counts and state checks valid; matched
144-call totals for the equal-work proxy and all artifact hashes verified. Publish
every fixed clean report CE/BPB and duration without report selection or a gain
criterion. No result-driven grid/budget/tolerance/promotion changes. Parent #1 and
#3/#18 retain their remaining implementation/distributed/hardware/campaign scopes.
