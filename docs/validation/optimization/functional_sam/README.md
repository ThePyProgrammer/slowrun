# Functional-SAM validation

Validated implementation: `5002fddfd44578b010ef0e714e46c78e0b170e87` on 2026-12-02. Baseline main:
`0af675d9c8f23e75bb76d1caae0a59b80adf116b`. [Issue #16](https://github.com/ThePyProgrammer/slowrun/issues/16)
tracks review/merge; dependency #2 is complete and parent #1 remains open.
Saved training ran once at this clean functional revision. The subsequent
evidence publication changes documentation only.

## Explain it to me like I'm 10: before and after

We want to test an update that considers a nearby version of the model. Ordinary
SAM asks that nearby model for new errors. Functional-SAM keeps the original
model's error signal and changes the model through which that signal travels.
The existing support/query method is another algorithm: it takes a temporary
descent step using one part of a batch and learns from another part. Tests now
distinguish all three. The functional implementation worked, but in this tiny
experiment it scored worse than both ordinary-training baselines. Its better
score than ordinary SAM does not establish a useful generalization gain.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure step | Ordinary training or support/query meta-gradient | Optional **separate SharpnessSpec**, default None; explicit functional_sam or ordinary sam diagnostic |
| 2. Compute direction | One ordinary backward, or support descent | **Clean full-accumulation CE gradient and detached clean-logit derivative**, one unpreconditioned global L2 direction |
| 3. Evaluate nearby model | Meta branch temporarily changes live weights | **Copied parameter leaves/buffers** through functional_call; live tensors stay unchanged |
| 4. Compute outer gradient | Query CE in meta branch | Functional-SAM uses **perturbed model Jacobian times original detached error signal**; ordinary SAM recomputes perturbed CE |
| 5. Handle randomness/errors | Existing single-pass RNG or meta policy | **Probe replays each clean microbatch RNG**, success advances one clean sweep, failure restores entry RNG and records phase |
| 6. Update optimizer | Existing Muon/AdamW call | **Only after every probe succeeds**, assign outer gradients and call optimizer once; no inner momentum/state update |
| 7. Evaluate/account | Clean evaluator and ordinary work counters | Same clean evaluator, plus **clean/probe calls, original fingerprints, norm/storage/timing and source hashes** |

These are actual implemented/executed events. Improved loss or flatter minima were
hypotheses, not acceptance requirements. A Jacobian describes how predictions
change when parameters change; a vector-Jacobian product (VJP) sends an error
signal backward through that model. CE means cross entropy in nats per token
(lower is better); BPB is bits per byte and is reported separately.

## Code changes (TL;DR)

Implementation commit: [5002fdd](https://github.com/ThePyProgrammer/slowrun/commit/5002fddfd44578b010ef0e714e46c78e0b170e87).

- [`SharpnessSpec`](../../../../src/slowrun/training/config.py) and optional
  `TrainingSpec.step_strategy` serialize kind/radius/epsilon, global_l2 norm,
  identity preconditioner, all_trainable scope and replay_clean RNG. Zero radius
  delegates to the existing ordinary path. Unsupported policy combinations reject.
- [`sharpness_gradients`](../../../../src/slowrun/training/sharpness.py) computes
  the clean accumulated direction, clones parameter/buffer state, obtains the
  probe VJP with the detached original residual, verifies finite gradients and
  original fingerprints, then assigns original gradients. It never calls an optimizer.
  Forward/backward/parameters remain FP32; only norm sum-of-squares uses FP64.
- [`Trainer`](../../../../src/slowrun/training/trainer.py) dispatches the strategy
  separately from meta-gradient adaptation, retains the existing outer clip/update/
  averaging lifecycle, checks parameter ownership and records the strategy state.
- [`StudyProtocol`](../../../../src/slowrun/studies/protocol.py) and
  [`run_study`](../../../../src/slowrun/studies/runner.py) persist configs, actual
  clean/probe work, metadata and failure phases. [`TeacherArtifact.verify`](../../../../src/slowrun/training/teacher.py)
  rejects sharpness-trained artifacts as plain-CE teacher/scorer sources. The
  [`allocation adapter`](../../../../src/slowrun/studies/allocation.py) rejects
  two-pass steps rather than silently pricing them with its plain-CE proxy.
- [`functional_sam_study.py`](../../../../examples/functional_sam_study.py)
  freezes all five full protocols before training, checks zero parity and work/state
  invariants, propagates the shared budget and records every fixed result.
- [`test_sharpness.py`](../../../../tests/test_sharpness.py) adds twelve analytic/
  Jacobian/optimizer/parity/state/RNG/distinction/persistence tests; an existing
  [`allocation test`](../../../../tests/test_allocation.py) also checks rejection
  of unsupported strategy costs. [Usage](../../../functional_sam.md) states the
  formula, scope, storage costs and comparison limits.

Abridged literal implementation excerpt; surrounding branch/context omitted:

```python
grads=torch.autograd.grad(logits,[probe[name] for name in trainable],grad_outputs=residuals[stream],allow_unused=True)
```

`residuals[stream]` is detached from the clean pass. This is the functional VJP,
not a second CE derivative, a Hessian approximation or the support/query update.
The model's returned logical-vocabulary logits already include its softcap, whose
Jacobian derivative is evaluated at the corresponding clean/probe parameters.

## Validation and completion evidence

The [version 1 contract](protocol.md) and
[GitHub preregistration](https://github.com/ThePyProgrammer/slowrun/issues/16#issuecomment-7336100424)
preceded implementation and saved runs. [Matrix](matrix.json) preserves all five
complete frozen protocols; [summary](summary.json) includes the original full plan,
source/tokenizer/cache/code/hardware identities, costs, source/state audit and all
recorded file hashes. Both JSON files are unchanged copies of measured local
records. No post-result grid, schedule, tolerance, budget or promotion change.

| Original criterion | Evidence at validated revision |
| --- | --- |
| 1. Source/reference semantics before implementation | Version 1 protocol and preregistration; equation11/appendixC reviewed; detached clean residual, geometry, copied-state/replay policy, scope and counted-work grid explicitly frozen |
| 2. Nonzero gradients and full optimizer update | Independent scalar analytic logits/Jacobians/CE residuals with nonlinear softcap match functional and ordinary SAM gradients; hand-calculated complete SGD momentum/decay update matches at FP32 rtol1e-5/atol1e-6; explicit GPT per-output Jacobians cover accumulation, ties and recurrence |
| 3. Zero parity, restoration, optimizer state | Exact rho0 loss/parameter-gradient/update/dropout-RNG parity at rtol0/atol0; copied-state identity/bitwise checks after success and clean/probe forward/reverse/nonfinite-gradient errors; no optimizer call on failure, warm momentum unchanged during both sweeps, exactly one outer update |
| 4. Algorithm distinction | Nondegenerate nonlinear model produces distinct gradients for Functional-SAM, ordinary SAM and existing normalized support/query descent; analytic references distinguish the formulas |
| 5. Learning/config persistence/unsupported modes | All five cells complete/learn; codec/legacy/checkpoint metadata and failed-phase records tested; unsupported AMP/FP8/GPU/compile/distributed/meta/policies/parameter hooks reject; allocation adapter rejects unvalidated two-pass costs |
| 6. Existing regressions/defaults/attribution | All 196 tests pass, including previous 184 plus 12 new tests and the added allocation rejection case; default path remains unchanged; source semantics and exclusions explicit |
| 7. GitHub completion field notes | These criterion-by-criterion notes, validated commit, commands/results, actual timings, local artifact identities and limits are posted on #16 before resolving; issue stays open pending review/merge |

Command: `.venv/Scripts/python.exe -m unittest discover -s tests -v`.
Result: **196 passed in 111.098 seconds**. The suite also passed
before the final allocation guard (196 tests in 140.066 seconds); after adding its
rejection case the full suite was rerun. The original focused run had one test
fixture mismatch: the hand reference used weight_decay 0.04 while Trainer's default
schedule supplied 0.8. The test now explicitly configures 0.04, preserving the
independent expected update. A diagnostic scalar was also detached to avoid an
unnecessary autograd warning. No unresolved failures or regressions observed.

Saved diagnostic command at the clean revision:
`.venv/Scripts/python.exe runs/issue_planning/validate_functional_sam.py`.
That local-only script calls the public example's freeze/execute functions, then
audits saved hashes, perturbation norms, state fingerprints and source/label replay
using one loader across all epochs. Repository entry point:
`examples/functional_sam_study.py --output <new-directory> --run`.

All five full protocols were frozen before any saved training. Existing authored
ASCII source/byte tokenizer: 438 unique training source positions (not vocabulary
symbol count), vocab 256/context 16/width 32/depth 2/heads 4, seed 42,
batch 2/accumulation 2, CPU FP32 SDPA one thread, fixed live candidate, existing
optimizer/schedule policies. Positive radius 0.05, epsilon 1e-12, all trainable
parameters, no preconditioning. First four: six epochs/36 updates. Work-proxy
baseline: twelve epochs/72 updates and its own complete 72-update LR schedule.
Each run had a 60-second ceiling and a shared 360-second execution budget.

Initial clean train CE was 5.546032334 for every cell. Final report used 123 tokens/
bytes, with the unchanged clean evaluator and fixed live candidate. No report
score chose a checkpoint or subsequent configuration.

| Cell | Updates | Final clean train CE (nats/token) | Report CE (nats/token) | Report BPB (bits/byte) | Child wall (seconds) |
| --- | --- | --- | --- | --- | --- |
| baseline | 36 | 0.304335082 | 0.501712776 | 0.723818534 | 2.307290 |
| zero | 36 | 0.304335082 | 0.501712776 | 0.723818534 | 0.894984 |
| functional | 36 | 0.319225924 | 0.521561157 | 0.752453695 | 1.222835 |
| sam | 36 | 0.331455154 | 0.545490149 | 0.786975932 | 1.304911 |
| baseline_workmatched | 72 | 0.162870479 | 0.439312307 | 0.633793686 | 1.174943 |

Functional-SAM was better than ordinary SAM in this one paired run, but **worse
than both the 36-update and work-proxy baselines**. Every cell learned by the frozen
clean-training-CE criterion. No transferable improvement, statistical significance,
flatter-minimum guarantee, data-efficiency, GPU/Tiny or iso-wall gain is claimed.
All fixed results are reported. Baseline/zero histories, every checkpoint tensor
value and report metrics match exactly; file hashes differ because metadata differs.

| Cell | Original input presentations | Valid original targets | Loader microbatches | Model forward/reverse calls (each) | Forward input visits |
| --- | --- | --- | --- | --- | --- |
| baseline | 2304 | 2210 | 72 | 72 | 2304 |
| zero | 2304 | 2210 | 72 | 72 | 2304 |
| functional | 2304 | 2210 | 72 | 144 | 4608 |
| sam | 2304 | 2210 | 72 | 144 | 4608 |
| baseline_workmatched | 4608 | 4422 | 144 | 144 | 4608 |

Each positive strategy used 72 clean and 72 probe forward calls, and 72 clean and 72
probe reverse calls. Probes reuse original inputs and labels; they create no new
unique source data. Functional/SAM thus revisit 4,608 input positions per forward/
reverse sweep total, from2,304 original presentations. The work-proxy baseline has
the same144 model forward/reverse calls and 4,608 input visits, but twice the original
presentations/optimizer updates and a distinct complete schedule. Equal counted
passes do not certify equal FLOPs, backward loss operations, memory or actual wall.

Original tensor fingerprints matched before and after every positive strategy,
before the intended outer update. All positive updates used a nonzero finite clean
norm; measured displacement stayed within 1e-6+1e-5*0.05 of radius 0.05. Functional
displacement range: 0.049999992225–0.050000005021; ordinary SAM:
0.049999991068–0.050000007779. Original-label/input hashes replayed successfully
over all 72 positive microbatch records per method.

Maximum snapshot tensor storage was 164,864 bytes and copied clean/probe parameter
storage 327,680 bytes in each method. Functional-SAM retained 65,536 bytes of detached
logit residuals per accumulation group; SAM retained none. These are scoped tensor
counts, excluding activations, gradient copies, transient buffers and allocator
overhead; they are not process peak memory. Failure tests preserve original
parameter/buffer values and ownership, restore entry RNG and leave optimizer state
untouched. Probes replay clean dropout masks and successful RNG advances one clean
sweep. Exact resume and arbitrary custom-module/outer-optimizer rollback remain
excluded, as preregistered.

| Method | Strategy total (seconds) | Clean sweep (seconds) | Probe sweep (seconds) |
| --- | --- | --- | --- |
| functional | 0.477249 | 0.222781 | 0.189185 |
| sam | 0.482086 | 0.212665 | 0.204295 |

Strategy totals also include snapshot/copy/direction/state checking. These timers
are already inside child wall, which additionally covers setup, optimizer,
evaluation/checkpoints and enclosing work; do not add them twice. The baseline's
larger first-run wall may include cold setup effects and cannot establish relative
throughput. These very short sequential CPU runs were not a timing benchmark.

Joint execution took **7.639234 seconds**, including all five
children and orchestration. Initial plan preparation was separately measured:
1.999678 seconds; final workflow serialization/hashing:
0.027033 seconds; successful saved-artifact audit:
0.667968 seconds. Process startup, preparation-record
writing and publication are excluded. Timers are empirical; budget checks occur
at work boundaries and cannot preempt an individual Torch operation.

The first local postprocessing audit incorrectly expected the 12-epoch valid-target
count to be exactly twice the six-epoch count: 4,420. Actual count: 4,422, because
document shuffles change cross-document targets ignored during packing. The saved
workflow had already completed and passed its frozen checks. Audit-only correction
replayed all 12 epochs and verified the actual count; double presentations/updates
and matched144 forward/reverse calls remain true. Functional/SAM reuse 4,420 valid
target-gradient positions across two sweeps, versus4,422 in the longer baseline.
No library/protocol change or training rerun was needed. The initial failed audit's
duration was not recorded; it is not included in the successful audit timer.
Acceptance rules were not narrowed, and no training results were discarded.

Raw checkpoints/full histories, the local audit script and test logs remain local.
Root: `runs/functional_sam_validation_v1/`; final test log:
`runs/functional_sam_tests.log`. Summary.json records 38 workflow file hashes plus
the test-log hash, and retains the audit correction honestly rather than inventing
public checkpoint URLs. Published matrix/summary are unchanged measured-record copies.

## Follow-ups and remaining limits

- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) retains the research
  roadmap, remaining components and useful-transfer evidence. #16 contributes
  this portable functional strategy and negative local comparison, not parent closure.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns distributed-runner
  and hardware validation; [#18](https://github.com/ThePyProgrammer/slowrun/issues/18)
  retains its Tiny campaign. This diagnostic changes neither scope nor hardware
  evidence and does not authorize additional GPU campaigns.
- [#17](https://github.com/ThePyProgrammer/slowrun/issues/17) owns the next separate
  fixed-parameter-sparsity investigation, including Muon/decay interactions. These
  sharpness results do not establish sparsity behavior or cost savings.
- [#11](https://github.com/ThePyProgrammer/slowrun/issues/11) provides a plain-CE
  allocation convenience adapter; its unvalidated sharpness cost path rejects.
  A future adapter needs its own cost evidence. No duplicate follow-up was opened.

Source: [Singh et al., equation11/appendixC](https://arxiv.org/html/2502.02407v1).
This is an independent unpreconditioned PyTorch implementation of the functional
VJP. Preconditioned/angle/Hessian variants, full paper reproduction, exact resume,
unsupported policy/AMP/GPU/compile/distribution combinations and original-parameter
hooks are excluded. The secondary [forgetting study](https://arxiv.org/abs/2605.02105)
does not establish this CE comparison. Single authored corpus/paired seed limits
transfer claims. Completion applies at the validated revision; later changes
need their own checks and may regress behavior. #16 stays open pending PR review/merge.
