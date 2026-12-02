# Fixed parameter sparsity validation

Validated implementation: `263b4cb47798e8fe7074bec00818d8a64f649ca2` on 2026-12-02. Baseline main:
`a5546691aaf763c291e53408c2ff37e626a12a51`. [Issue #17](https://github.com/ThePyProgrammer/slowrun/issues/17)
tracks review/merge; dependency #2 is complete and parent #1 stays open. Saved
training ran once at the clean functional revision; this evidence commit changes
documentation only.

## Explain it to me like I'm 10: before and after

A connection is one number the model can learn. A fixed mask tells selected
connections to stay zero, like keeping some switches off. Previously the optimizer
could change every projection connection. Now those switches stay off through
predictions, gradients, optimizer updates and checkpoint loading. The tensors are
still full-sized, so the zeros do not automatically save memory or time.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure/build | Dense projection tensors | Optional **FixedSparsity**, exact per-matrix disabled count and isolated seed; None/zero preserve dense behavior |
| 2. Initialize | Ordinary recipe initialization | Same initialization, then **immutable boolean masks and exact inactive zeros**, without rescaling enabled values |
| 3. Predict from tokens | Embedding, dense projections/attention/MLP, readout | Same flow, with **masked projection weights before dense multiplication and head fusion**; embeddings/readout stay dense |
| 4. Backpropagate CE | Dense weight gradients | **Inactive gradients exactly zero**; CE is the same next-token error measure |
| 5. Compute Muon direction | Dense momentum, polar iterations, variance scaling | **Mask gradient/momentum, run dense polar, mask direction before aggregate variance**; named post_polar_mask_v1 adaptation |
| 6. Update/decay | Original full-shape rate and cautious decay | Same full-shape rules, then **enforce inactive weight/state zeros**; unused active parameters do not update |
| 7. Save/evaluate/account | Dense checkpoint and clean evaluator | **Persistent masks, canonical topology/zero checks and separate allocated/active/nonzero counts**; unchanged clean evaluator |

These are implemented events checked by tests and the saved runs below. A useful
transfer gain remains a hypothesis. Structural active capacity counts allowed
connections even if their current values are zero. CE is cross entropy in nats per
token (lower is better); BPB is bits per byte, reported separately.

## Code changes (TL;DR)

Implementation commit: [263b4cb](https://github.com/ThePyProgrammer/slowrun/commit/263b4cb47798e8fe7074bec00818d8a64f649ca2).

- [`FixedSparsity`](../../../../src/slowrun/specs.py) adds validated rate/seed/roles,
  layout, initialization and optimizer-policy fields; legacy GPT specs default None.
- [`install_fixed_masks`, `validate_fixed_masks`, `sparsity_report`](../../../../src/slowrun/models/sparsity.py)
  define isolated uniform fixed-count masks, authoritative ownership, canonical hashes,
  reset/load invariants and metadata-only counts. [`RoleLinear.forward`](../../../../src/slowrun/models/parameters.py)
  masks weights before projection; [`HeadMixing.project`](../../../../src/slowrun/nn/head_mixing.py)
  masks before fusion while continuing to reject adapters/hooks.
- [`muon_direction` / `MuonAdamW`](../../../../src/slowrun/training/optim.py) enforce
  coordinate masks and the explicit post-polar, pre-variance rule. Full-shaped
  momentum/Adam moments are masked; reduced Muon variance retains aggregate semantics.
  Group construction passes original parameters and authoritative model buffers.
- [`GPT`](../../../../src/slowrun/models/gpt.py), checkpoint save/load and parameter
  averages preserve topology and reject incompatible values before loading them.
  [`Trainer`](../../../../src/slowrun/training/trainer.py) validates native ownership,
  runtime scope and pre/post-step zeros; study metadata records checks/counts/cost limits.
  Positive sparsity rejects unvalidated teacher/scorer/allocation adapter paths.
- [`fixed_sparsity_study.py`](../../../../examples/fixed_sparsity_study.py) freezes all
  six full protocols and capacity counts before training, applies the shared budget,
  checks exact zero-rate parity and publishes every fixed result.
- [`test_fixed_sparsity.py`](../../../../tests/test_fixed_sparsity.py) adds 13
  independent reference, parity, topology, runtime, recurrence, persistence and
  evidence tests. [Usage](../../../fixed_sparsity.md) explains the adaptation and limits.

Abridged literal implementation excerpt, surrounding context omitted:

```python
g = x.float()
if mask is not None: g.masked_fill_(~mask,0)
dim = -1 if g.size(-2) >= g.size(-1) else -2
v = g.square().mean(dim=dim, keepdim=True)
```

The mask is applied after the dense polar iterations and before reduced variance.
Variance averages the full original axis, including disabled zeros. Momentum is
masked separately, and final raw weights are zeroed after cautious decay/update.

## Validation and completion evidence

The [version 1 contract](protocol.md) and
[GitHub preregistration](https://github.com/ThePyProgrammer/slowrun/issues/17#issuecomment-7336709597)
preceded implementation and saved diagnostics. [Matrix](matrix.json) contains all
six full frozen protocols; [summary](summary.json) contains the original plan,
data/tokenizer/cache/code/hardware identities, mask hashes, costs and saved artifact
hashes. JSON files are unchanged copies of measured local records. No post-result
grid, budget, schedule, numerical tolerance or promotion criterion changed.

| Original criterion | Evidence at validated revision |
| --- | --- |
| 1. Source/reference semantics before implementation | Preregistration names the fixed unstructured topology, per-matrix count/init, selected roles, post-polar/pre-variance semantics, ownership and exclusions; paper/official Adam prune-regrow differences explicit |
| 2. Exact inactive zeros/state/recurrence/ties | Scalar forward/gradient reference; warm masked Muon/AdamW state, cautious/decoupled decay, error enforcement, reset, checkpoint, recurrent U-Net/tied embedding exclusion and same-mask EMA/recency tests; 36 invariant checks per positive saved cell |
| 3. Independent masked update reference | NumPy polynomial/variance/norm/cautious-decay reference on nondegenerate tall/wide matrices across three warm steps and row-equilibration modes; independent AdamW moments/counters/decay/load projection at FP32 rtol1e-5/atol1e-6 |
| 4. Dense zero parity/counts/invalid masks | Exact loss, gradients, model/optimizer state and dropout RNG for zero rate; saved 36-update dense/zero histories/tensors/reports exact; deterministic fixed counts, invalid mask/checkpoint/ownership cases and meta no-real-allocation/no-RNG tests |
| 5. Learning/config/real costs | All six cells complete and reduce clean training CE; checkpoint specs/masks/metadata persist; measured dense-kernel wall and storage below; exact active-capacity dense controls; no sparse-speed claim |
| 6. Existing regressions/defaults/attribution | All 209 tests pass, previous 196 plus 13 new cases, including source-reference head mixing; default/zero preserve dense arithmetic and source differences are documented |
| 7. GitHub field notes | These criterion-by-criterion notes, validated revision, commands/results/times/local artifacts/exclusions are posted on #17 before resolving; #17 stays open pending PR merge |

Command: `.venv/Scripts/python.exe -m unittest discover -s tests -v`.
Result: **209 passed in 130.361 seconds**.
The initial complete suite had 14 errors in 208 tests (137.585 seconds):
head mixing's old guard rejected the new RoleLinear forward method even with
sparsity disabled. The corrected path recognizes the standard role projection,
masks before fusion and retains adapter/hook rejection. All nine existing head
mixing tests and the expanded 13-case sparsity suite passed before the final full
run. The failure log remains local at `runs/fixed_sparsity_tests_initial_failure.log`.
An intermediate full suite also passed 209 tests in 128.760 seconds; final review
then added explicit device=meta construction without real CPU allocation, with
the no-mask-draw/RNG test expanded and the complete suite rerun. No unresolved
regression was observed in the final suite.

Saved diagnostic command at the clean revision:
`.venv/Scripts/python.exe runs/issue_planning/validate_fixed_sparsity.py`.
The local audit invokes the committed example, validates all manifests, reloads
checkpoints, replays the same loader over all six epochs, verifies initial enabled
values against the same-seed dense model, and publishes every result. It does not
search the report split. Model/data seed 42, mask seed 1729; V256/T16/width32/depth2,
heads4, batch2/accumulation2, CPU FP32 SDPA one thread, fixed live candidate,
existing optimizer/schedule/EMA/recency policies, six epochs and 36 updates per cell.
Per-cell limit 60 seconds, shared execution limit 420 seconds.

| Cell | Allocated parameters | Structural active | Final train CE | Report CE (nats/token) | Report BPB (bits/byte) | Child wall (seconds) |
| --- | --- | --- | --- | --- | --- | --- |
| dense | 40960 | 40960 | 0.304335082 | 0.501712776 | 0.723818534 | 1.038705 |
| zero | 40960 | 40960 | 0.304335082 | 0.501712776 | 0.723818534 | 0.934591 |
| sparse25 | 40960 | 34816 | 0.376531991 | 0.644374336 | 0.929635659 | 1.012235 |
| dense_match25 | 34816 | 34816 | 0.290592711 | 0.555674941 | 0.801669481 | 1.000736 |
| sparse50 | 40960 | 28672 | 0.482246443 | 0.720326680 | 1.039211728 | 1.059677 |
| dense_match50 | 28672 | 28672 | 0.274959177 | 0.498138102 | 0.718661370 | 0.869959 |

Both sparse cells scored **worse than the full dense baseline and their respective
capacity-matched dense controls**. No local improvement was observed for either
frozen positive rate. The smaller dense_match50 control's slight advantage over full
dense is one paired diagnostic, not evidence of a general architecture gain.

All six learned by the frozen training-CE criterion. Dense and zero matched every
loss value, checkpoint tensor and report metric exactly; metadata/file hashes
differ. Every sparse cell retained its initial mask hashes and exact raw inactive
zeros, including checkpoint reload. All enabled initial sparse values matched the
same-seed dense values exactly. Every fixed score is retained. This one corpus and
paired seed establish neither transferable improvement nor statistical significance.

Dense_match25 and dense_match50 change only the MLP hidden ratio from 4.0 to 2.5
or 1.0. Their allocated counts exactly equal sparse structural active counts:
34,816 and 28,672. Equal capacity does not mean equal architectures, FLOPs, storage,
or actual wall; masks retain the 40,960-parameter dense tensor shapes. Structural
active counts are not substituted into dense FLOP estimates or allocation pricing.

Each cell used 438 unique source tokens,
2304 input presentations, 2210
valid original targets, 72 loader microbatches/objective calls and
36 optimizer updates. Source-count replay used one persistent
loader across all six shuffled epochs. The report evaluator scored the unchanged
123 targets/bytes. No auxiliary teacher, scorer, selection or perturbation work.

| Cell | Inactive parameters | Final numeric nonzeros | Mask buffer bytes | Mask preparation (seconds) |
| --- | --- | --- | --- | --- |
| dense | 0 | 40960 | 0 | 0.000000 |
| zero | 0 | 40960 | 0 | 0.000000 |
| sparse25 | 6144 | 34816 | 24576 | 0.001849 |
| dense_match25 | 0 | 34816 | 0 | 0.000000 |
| sparse50 | 12288 | 28672 | 24576 | 0.001586 |
| dense_match50 | 0 | 28672 | 0 | 0.000000 |

Full parameter and optimizer tensors remain allocated; the boolean buffers are
additional storage. Numeric nonzeros count actual values, whereas structural active
capacity includes enabled zeros. Mask preparation is inside child wall. Mask hash
checks, gradient projection, dense polar/matmuls, optimizer and setup/evaluation
work are included too. These tiny sequential CPU runs include cold setup effects
and are not a timing benchmark or peak-memory measurement.

Joint execution: **6.583112 seconds**, including all six child
runs and orchestration. Separately measured initial plan preparation:
3.349083 seconds; final workflow serialization/hash:
0.032262 seconds; saved-artifact audit:
0.780323 seconds. Child serialization costs also appear in
summary.json and are inside workflow time. Component timers overlap; do not add
them twice. Process startup, preparation-record writing and publication are excluded.
Budget checks occur at work boundaries and cannot preempt individual Torch ops.

The first successful local audit took 0.691308 seconds. Postprocessing was clarified
to separate original child mask-preparation time from fresh checkpoint-reload mask
construction time; the table uses the original child's recorded timer. Summary
retains both and labels this clarification. The successful repeat audit above
reused all saved runs; no library/protocol change or training rerun was needed.

All **45 workflow artifact hashes** and child manifests
verified. Raw checkpoints, full histories, local audit script and test logs remain
local: `runs/fixed_sparsity_validation_v1/`, `runs/issue_planning/validate_fixed_sparsity.py`
and `runs/fixed_sparsity_tests.log`. Summary includes hashes; no public raw-artifact
URLs are invented. The checked-in matrix and summary preserve measured bytes.

## Follow-ups and remaining limits

- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) retains useful-transfer
  evidence and roadmap acceptance. #17 contributes the portable component and bounded
  comparison; no parent acceptance criterion is silently narrowed.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns distributed-runner
  and hardware validation; [#18](https://github.com/ThePyProgrammer/slowrun/issues/18)
  owns the Tiny campaign after infrastructure readiness. No GPU campaign was run.
- [#11](https://github.com/ThePyProgrammer/slowrun/issues/11) owns the plain-CE
  allocation convenience adapter, which rejects this unvalidated sparse path.
  Future cost support needs separate validation. No duplicate follow-up was opened.

Source: [Wu et al., section 3.1/appendices C/F](https://arxiv.org/html/2606.01155v1)
and [official code at 94414a8](https://github.com/boqian333/sparse-dc-scaling/tree/94414a83665d80bf15d3e081bbdf02c1a64118c1).
The paper's Adam/dynamic prune-regrow setup is not reproduced. Fixed masks with
post_polar_mask_v1 are a separately named adaptation. Dynamic sparsity/regrowth,
MoE, sparse CUDA kernels, scaling-law reproduction, complete training resume,
atomic rollback of partially applied active updates and unsupported policies/
AMP/GPU/compile/distributed paths remain excluded. Completion applies at this
validated revision; later changes need their own checks and may regress behavior.
#17 stays open pending review/merge; parent #1 remains open.
