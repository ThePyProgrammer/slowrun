# Maintained-code readability cleanup

Issue [#35](https://github.com/ThePyProgrammer/slowrun/issues/35), reviewed
2026-12-02–03. The frozen [contract](protocol.md) preceded production edits.
Baseline: `c874c9a4c27049803e8f46ea2d92a126b621e554`; validated implementation:
[`0e87ce7386a443a5ec87c6856fb3464c5b8053a6`](https://github.com/ThePyProgrammer/slowrun/commit/0e87ce7386a443a5ec87c6856fb3464c5b8053a6).
All 217 existing tests pass. All 129 original Python files have identical ASTs
(abstract syntax trees, excluding source positions). No benchmark improvement is
claimed. [PR #38](https://github.com/ThePyProgrammer/slowrun/pull/38) merged on
2026-12-04 as
[`8638ef6`](https://github.com/ThePyProgrammer/slowrun/commit/8638ef62854bb262e71578e3cf253ed5a84c8624),
completing issue #35. The merge message was verified against the PR title and all
73 commit titles in their original order. The merged executable code matches the
validated revision; this closure update changes documentation only.

## Explain it to me like I'm 10: before and after

A tensor is a table of numbers with several directions, called axes. The code
already moved those numbers through the model, but some steps were squeezed
together and some axes were unexplained. The cleanup puts operations on separate
lines and explains the arrangements where they matter. It preserves the existing
calculations, including their order. This addresses an observed readability
problem; it does not establish a former learning failure.

| Order | Before: existing algorithm | After: same algorithm, clearer presentation |
| --- | --- | --- |
| 1 | Pack tokens and shift rows into next-token inputs/targets. | Same packing; **describe `[batch, time + 1]` rows, rank slices and document masks**. |
| 2 | Embed tokens, normalize, run blocks and optional recurrent passes. | Same execution; **separate stages and explain fixed anchors, skip tensors and graph detachment**. |
| 3 | Project Q/K/V, transform heads, attend and merge outputs. | Same order; **define query/KV head counts, rotations, masks and contraction axes**. |
| 4 | Compute CE or shared-head MTP and reduce valid targets. | Same losses; **spell out flattened versus document alignment and target-weighted reductions**. |
| 5 | Backpropagate and apply the selected optimizer update. | Same updates; **expand compact statements and explain Gram/variance axes, owner chunks and gather order**. |
| 6 | Evaluate losses/bytes, select declared candidates and save records. | Same evaluator/selection; **separate metric totals, prefix-only adaptation and publication stages**. |

These are explanations of actual existing execution. No new prediction or
performance result follows from adding comments.

## Code changes (TL;DR)

- [Contributor guide](../../../code_readability.md), linked from AGENTS.md and
  README: 100-column target, spaced binary operators including powers, compact
  keyword arguments, one executable statement per line, meaningful stage spacing
  and descriptive tensor axes.
- `tools/readability.py`, `pyproject.toml`, `uv.lock`, and the Readability workflow:
  YAPF **0.43.0** plus targeted pycodestyle **2.15.0** checks. The helper rejects
  AST changes, requires formatter output to stabilize within five passes, checks
  the immutable kernel hash, and covers maintained Python documentation fences.
  CI installs only those two tools and runs no training.
- Source modules, 17 examples, 20 existing test files and current documentation
  examples: formatting separated from explanatory commits. Long boolean guards
  gained redundant outer parentheses so the formatter can break between operands.
  No local renames, structural refactors, import sorting, altered assertions,
  widened tolerances or runtime docstring changes.
- Additional comments explain source readout orientation, Muon reduced state,
  GQA, MTP boundaries, entropy/source alignment, VJP residuals and rank ownership.
  Corrected misleading existing RMS and “visual embedding” comments. Maintained
  `qlabs/` code is included. The upstream FP8 kernel mirror remains unchanged.

[batches.json](batches.json) lists all **70 implementation/tooling/documentation
commits** through the validated revision, including each recorded review batch's
paths, proof and notes. Already-compliant files appear in checked scope without
necessarily having a diff. Final evidence commits follow that implementation list.

Representative literal diff, abridged from
[`402a0eef`](https://github.com/ThePyProgrammer/slowrun/commit/402a0eef4bc3c436a36ad11b60ce00c0fc614a5f),
`HeadMixing.project`; surrounding validation is omitted:

```diff
-        weight=projection.weight
+        weight = projection.weight
         if role and projection.weight_mask is not None:
-            weight=weight.masked_fill(~projection.weight_mask,0)
+            weight = weight.masked_fill(~projection.weight_mask, 0)
         return F.linear(x, cls.fuse(weight, mix))
```

Representative literal diff, abridged from
[`ce855afa`](https://github.com/ThePyProgrammer/slowrun/commit/ce855afaac4472295fc8c8022084c8101a91e022),
`HeadMixing.fuse`; other hunks are omitted:

```diff
     def fuse(weight, mix):
+        # Projection rows encode heads: [heads * head_width, input_width]
+        # -> [heads, head_width * input_width]. mix[output_head, input_head]
+        # contracts input_head while preserving head_channel/input_channel.
+        # The square mix retains the number of heads; reshape restores weight.
         heads = mix.size(0)
         return (mix @ weight.reshape(heads, -1)).reshape_as(weight)
```

## Validation and completion evidence

[summary.json](summary.json) records counts, tool versions, commands, test times,
corrected invocations and protected identities. [audit.json](audit.json) preserves
the initial baseline hashes/line counts and adds final review state, priority,
revision, source locations and per-function contract notes. Its original inventory
is also retained in Git commit `0ae4abf`.

Coverage is **130/130 maintained Python files inventoried**: 92 source, 17
examples, 20 tests and one new utility. Of these, 129 pass formatting/lint and one
has an individual kernel exemption. **37/37 Python documentation fences** are
inventoried: 24 maintained fences pass checks; 13 historical validation excerpts
remain exempt and unchanged. All 129 original Python ASTs match baseline,
including the unchanged kernel; the new tool has no pre-cleanup implementation.

The tensor audit contains **171 candidates**: 169 reviewed and two in the exempt
kernel. Attribute scanning is an aid, not a proof of semantic completeness: for
example, a loader's scalar `T` is not a transpose. Thirty-six manual additions
cover important operations the heuristic misses. Each reviewed function has a
five-aspect checklist for layout, contraction, broadcast, mask and reduction;
flags indicate that the aspect was checked, including when it is inapplicable.
Shared file notes describe supported branches; `final_line` locates the function.

| Review area | Contracts checked |
| --- | --- |
| Head mixing / attention / backends | Physical head rows, input-head contraction, different query/KV counts, Q/K versus value widths, SDPA transpose, causal/document/window masks, FA3 packed offsets. |
| Model / recurrence / modifiers | Token/features/readout layouts, padded vocabulary, fixed anchors, skip scalars, graph detachment, split-half rotations, head gates, XSA and boundary shifts. |
| Objectives / accumulation | CE flatten/restore, correct-label gather, ignored labels, valid-target weighting, flattened cross-row MTP versus document shifts, meta sequence splits. |
| Portable / distributed optimizers | Tall/wide Gram matrices, reduced variance keepdims, full versus reduced masks, source scalar casts, activity `[owners,1,1]`, padded owner batches, logical/physical readout axes and collectives. |
| Data / evaluation | `T+1` packing, rank permutations, source offsets, control/padding roles, prefix-only TTT, member/target reductions, global CE/BPB totals and calibration/report isolation. |
| Optional training policies / studies | LoRA contractions, forward KL, sparse token-noise projections, entropy offsets/mean replacement, shadow gradients/VJP/RNG replay, flattened soup coordinates, least-squares axes and recording boundaries. |
| Examples / tests / current snippets | Declaration/publication and fixture/assertion boundaries; fixed-fixture layouts and independent scalar/NumPy/source references. Original expectations and tolerances are preserved. |

| Existing tests | Validated revision | Result |
| --- | --- | --- |
| Attention, head mixing, fixed sparsity, composition and reusable helpers | `aa6a683` | **62 passed, 9.626 s**; [log](checks/attention_optimizer.log). |
| CPU/Gloo distributed kernels, source packing, two-rank references and recording | `a9272f5` | **8 passed, 27.039 s**; [log](checks/distributed.log). |
| `.venv/Scripts/python.exe -m unittest discover -s tests -v` | `0e87ce7` | **217 passed, 142.357 s**, zero skips; **153.308 s** enclosing process/capture wall; [log](checks/full_suite.log). |

Two intermediate invocations had harness errors, retained in summary.json:
Windows multiprocessing could not spawn from `<stdin>` (3 failures), and a saved
runner initially lacked the repository root on `sys.path` (4 `examples` import
errors among 98 tests). The former passed after using a real file; the standard
final discovery command passes all 217, including the latter four. No source fix,
accepted regression or tolerance change was used to clear those invocation errors.

The initial scan found 131 targets needing formatting and 11,747 targeted lint
errors. Final `python tools/readability.py check`: **153 checked, zero changes,
zero format failures, zero targeted lint errors**. The deliberately compact
operator/semicolon/inline-suite demonstration reports **9 errors before, zero
after**, spaced powers and an identical AST; its exact formatted output is in
summary.json. This is a rollout utility, with no new formatting-unit tests.
`uv lock --check` passes. Local CLI checks match CI's pinned command; the PR's
GitHub check remains the authoritative remote result.

| Original #35 criterion | Supporting evidence |
| --- | --- |
| Audit | Complete per-file/per-fence audit, baseline identity, priority, final status and exemption; distributed source is committed at baseline `c874c9a`. |
| Conventions | Linked contributor guide, AGENTS.md guidance and literal before/after diffs above. |
| Enforcement | Pinned formatter/linter and lockfile, local helper, CI workflow, 153 passing targets and 9→0 malformed-style demonstration. |
| Whitespace cleanup | Every non-exempt target passes; stage review and justified trivial-function/long-literal exceptions are recorded. |
| Shape clarity | Per-function five-aspect checklist and source comments; review-area table includes all priority contracts and manually discovered functions. |
| Scope coverage | Source, maintained Q Labs adapters, distributed code, examples, tests and current Python fences included; archive/kernel exclusions are explicit. |
| Behavior preservation | Identical ASTs for all 129 original files after every source batch; unchanged protected Git blobs, kernel raw hash, assertions and tolerances. |
| Regression evidence | Focused references and final 217-test suite pass at recorded revisions; corrected harness attempts and GPU exclusions remain visible. |
| Completion record | This evidence, actual commit ledger and verified issue field notes/checklist; PR #38 merged and #35 completed. |

Protected material has identical tracked Git blobs to baseline: archived scripts,
notebooks, historical validation records, source notices/licenses, recipe JSON
and the kernel mirror. summary.json lists the exact paths/blob IDs; the mirror
also matches its preregistered raw working-tree SHA. This does not invent a new
cross-platform raw-byte identity for every historical Windows text checkout.

## Follow-ups and remaining limits

- [#37](https://github.com/ThePyProgrammer/slowrun/issues/37) owns deferred original
  Slowrun hardware validation: CUDA/NCCL, Hopper, FA3, FP8, compilation and measured
  performance. This cleanup's CPU tests and source inspection do not complete it.
- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns separately frozen
  live ablations and depends on the applicable hardware work. No campaign was
  launched for this issue.
- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) remains the research
  roadmap. This cleanup supplies readable code; it does not close that roadmap.

Validation used Python 3.12 and PyTorch 2.15.0+cpu with Gloo available. CUDA/NCCL
were unavailable. The suite's CPU diagnostics check existing behavior; they are
not a Tiny Track reproduction or a new learning/speed result. AST equality
preserves executable syntax, not a certification of every pre-existing numerical
or hardware behavior. Later functional changes need their own evidence.
