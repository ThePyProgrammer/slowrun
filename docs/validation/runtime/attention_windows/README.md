# Training attention-window validation

Validated implementation: `d71531c842dfd939f1ada2f9ec53ee55e36890b7`.
Saved diagnostics used a clean checkout. The subsequent evidence commit changes
documentation only. [Issue #12](https://github.com/ThePyProgrammer/slowrun/issues/12)
tracks review/merge; parent #1 remains open.

## Explain it to me like I'm 10: before and after

The model can now look back over fewer earlier text pieces during early practice,
then look farther back later. We keep the size of each practice batch and the
final exam the same. The implementation passed its checks, and the constant
schedule exactly matched the old behavior. The measured short-to-full example
learned the tiny text but scored worse than the static control. Shorter attention
is not automatically faster or better.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure | Static architecture window pattern | Optional **immutable training-window stages**, default off |
| 2. Choose stage | No training-window schedule | **Original planned update index**, unaffected by an early stop |
| 3. Predict/backpropagate | Static bounds for every layer | **Scoped per-layer training overrides**, retained through accumulation, objective branches and shared recurrence |
| 4. Restore | No temporary bounds | **Restore every prior override on success or exception**, including nested scopes |
| 5. Evaluate | Fixed architecture windows | Same fixed windows, **even inside an active short training scope** |
| 6. Persist/account | Existing config, checkpoints and work counts | **Schedule ID/stage/windows/restoration metadata**, with supplied-length backend bounds and preparation time; original token/update counts unchanged |

A window W means W previous keys plus the current token, at most W+1 keys.
It does not mean W total tokens. Full-context evaluation still respects causal,
document and padding masks. No sequence-length or position rescaling is added.

## Code changes (TL;DR)

- [`training/windows.py`](../../../../src/slowrun/training/windows.py):
  `WindowStage`, `AttentionWindowSchedule`, validation and stable schedule IDs;
  `resolve_attention_windows` uses immutable layer short/long classes and pins the
  last layer to configured full context by default; `temporary_attention_windows`
  restores nested overrides with `finally`.
- [`TrainingSpec`](../../../../src/slowrun/training/config.py) adds optional
  `attention_windows`; [exports](../../../../src/slowrun/training/__init__.py)
  expose it. [`Trainer.step`](../../../../src/slowrun/training/trainer.py) wraps
  the existing update with the scope, records attempted/applied stage state and
  preserves the original planned horizon under `max_steps`. Eager Torch only;
  compiled schedules and fused-FP8 objectives fail explicitly.
- [`Attention.forward`](../../../../src/slowrun/nn/transformer.py) consults a
  transient override only in training mode. Static `Attention.window`, immutable
  specs, RoPE, layer modifiers and backend conventions remain unchanged.
- [Protocol codec](../../../../src/slowrun/studies/protocol.py) supports legacy
  records missing the new field and validates runtime/context/horizon choices.
  [Study runner](../../../../src/slowrun/studies/runner.py) preserves schedule,
  stage/restoration state, costs and checkpoint metadata on complete/failed runs.
- [Checkpoint saving](../../../../src/slowrun/models/checkpoint.py) rejects an
  active override scope. Loading builds static architecture windows; schedule
  metadata is provenance, not full trainer-resume support.
- [Allocation adapter](../../../../src/slowrun/studies/allocation.py) rejects
  this new runtime policy until its cost model has an appropriate adapter.
  [Eleven window tests](../../../../tests/test_windows.py) and the
  [allocation guard regression](../../../../tests/test_allocation.py) cover the
  independent references and integration. [Usage](../../../attention_windows.md)
  and [example](../../../../examples/window_study.py) document the opt-in workflow.

Representative actual-code excerpt, abridged with surrounding context omitted:

```python
active = self.training_window if self.training and self.training_window is not None else self.window
window = (-1, -1) if active >= t else (active, 0)
y = self.backend(q, k, v, window_size=window, document_ids=document_ids)
```

Source motivation: the pinned
[two-hour Slowrun schedule](https://github.com/qlabs-eng/slowrun/blob/a51d5e0e90d53bc6c8988d24a7bc9971ffa710f3/two_hour/train.py).
This implementation uses update stages and fixed RoPE/evaluation, rather than
literally porting the source's epoch/YaRN behavior. Its default final-layer pin
uses configured context, even when a stage's long bound is smaller.
Implementation commit: [d71531c](https://github.com/ThePyProgrammer/slowrun/commit/d71531c842dfd939f1ada2f9ec53ee55e36890b7).

## Validation and completion evidence

The [version 1 contract](protocol.md) was posted to #12 before implementation.
[All three complete frozen protocols](matrix.json) were saved before training.
[Measured summary](summary.json) includes full results, schedule/last-state
records, derived stage costs, exact parity checks and artifact hashes. The raw
checkpoint/history/audit files remain local under `runs/window_validation_v1/`;
the raw test log is `runs/issue_planning/window_full_tests.log`. Those paths are
not public download links. All 15 recorded run-artifact hashes and three audit
file hashes verified; each frozen protocol's hash validated on load.

All **149 offline CPU tests passed in 119.675 seconds**, process exit code 0:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The saved diagnostic used a local validator calling the published example's
freeze/run functions. Observer-only attention pre-hooks recorded active bounds
without modifying tensors or backends; identical instrumentation was used for
all cells. Reproduce with a fresh directory:

```powershell
python examples/window_study.py --output runs/window_reproduction --run all
```

| Original #12 criterion | Supporting evidence |
| --- | --- |
| Source/design recorded before implementation | Version 1 GitHub preregistration, pinned source and explicit update/final-layer/backend conventions |
| First/last/boundary/early-stop/recurrence tests; disabled/constant parity | Boundary/type/horizon/layer-class tests; exact losses, gradients, updates and dropout RNG for CE/MTP; U-Net/recurrent scope tests; early-stop keeps original horizon |
| Independent local/causal/document/GQA references | Explicit dense masks and Q/K/V attention reference, FP32 rtol1e-5/atol1e-6 for outputs and mean-squared-output gradients; previous-key off-by-one and full-sentinel tests |
| Fixed evaluation cannot inherit a partial training bound | Eval inside nested short scopes equals baseline; forward/backward exceptions restore prior overrides; active-scope saves reject; loaded checkpoints use static windows |
| Counts/config/checkpoints and compilation-cost status | Matched 36 updates/72 microbatches/2,304 presentations/2,210 targets; saved schedule and stage state; failure artifacts retain failed/restored state; compiled schedules reject and GPU stage cost stays pending |
| Relevant regressions/defaults/attribution | 149 passing tests, including original frozen soup/source tests; disabled runtime behavior preserved; legacy decoding and source fidelity documented |
| GitHub field notes and honest closure | Criterion mapping posted to #12 with implementation/evidence commits, actual results and exclusions; issue remains open pending review/merge and parent stays open |

### Measured readiness result

All three runs used width32/depth2/heads4, context16, vocabulary256, batch2,
accumulation2, six epochs, seed42, CPU FP32 SDPA, one thread and fixed live
selection, with a separate 60-second work-boundary cap per run. The common
architecture pattern SSSL with short_fraction1 gives static evaluation[16,16].
The authored source contains 438 unique training tokens; repetitions and multiple
runs do not create fresh data. Each run completed 36 updates, 72 objective calls,
72 microbatches, 2,304 input presentations and 2,210 valid training targets.

| Control | Training bounds | Final clean train CE | Report CE (nats/token) | BPB (bits/byte) |
| --- | --- | ---: | ---: | ---: |
| Static, schedule disabled | [16,16] throughout | 0.304335082450 | 0.501712775812 | 0.723818533614 |
| Constant full schedule | [16,16] throughout | 0.304335082450 | 0.501712775812 | 0.723818533614 |
| Short-to-full | [4,16] updates1–18; [16,16] updates19–36 | 0.326902361097 | **0.543459070407** | 0.784045705803 |

Initial clean training CE was 5.546032334408 nats/token for all three. Static and
scheduled training both learned this diagnostic, but short-to-full had **worse**
report CE by 0.041746294595 nats/token. Constant loss trajectories, report metrics
and every checkpoint tensor matched static exactly, at rtol0/atol0.
Final reporting uses 123 valid targets/bytes, with no report-based choice.

Each run's audit observed 144 training attention calls and 56 evaluation calls.
The scheduled training calls followed the declared stage sequence exactly; all
evaluation calls used static full context. History stores resolved backend bounds
for supplied input lengths; those are configuration, not call counters. Actual
invocation evidence comes from the audit and existing objective-work records.

| Control | Fit wall (seconds) | Sum of synchronized update seconds | Window preparation seconds | Wall through scoring/checkpoints |
| --- | ---: | ---: | ---: | ---: |
| Static | 0.916958 | 0.840813 | Not applicable | 4.451596 |
| Constant | 0.881060 | 0.801307 | 0.005941 | 1.626920 |
| Short-to-full | 0.923861 | 0.841955 | 0.005910 | 1.677087 |

Preparation is Python stage configuration; synchronized update times include it
and restoration. Initial setup was 2.771397 seconds for the first static run,
versus 0.013823/0.024115 seconds for the later controls. Those cold-start
differences make the enclosing wall ratios unsuitable as speedup evidence.
Final serialization/hashing is separately recorded in each artifact manifest.
Stage cost aggregates in the summary use the existing measured history and are
postprocessing, not a new timed experiment.

These are empirical eager CPU times with audit hooks. Dense SDPA masks do not
prove sparse-kernel savings. No GPU, compiled stage boundary, memory/throughput,
gain-per-minute, FineWeb or Tiny improvement has been validated. No protocol,
schedule or tolerance changed after observing the negative comparison.

## Follow-ups and remaining limits

- [Parent #1](https://github.com/ThePyProgrammer/slowrun/issues/1) retains the
  remaining components and research decisions. Changing the tested schedule or
  seeking a positive learning result requires a new preregistered comparison.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns distributed
  execution. [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) retains
  its existing Tiny candidate campaign and hardware gates; this diagnostic does
  not expand that campaign or validate scheduled-window GPU compilation.

Eager Torch objectives only. Compiled schedules, fused FP8, variable-length
batching, YaRN/long-context extrapolation and exact trainer resume are excluded.
Static layer classes/modifiers remain as constructed. Metadata permits inspection
of the last attempted stage, not an automatically resumed optimizer trajectory.
Later functional changes need new checks; the evidence commit changes docs only.
