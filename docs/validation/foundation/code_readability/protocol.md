# Readability cleanup contract, version 1

Recorded 2026-12-02 before maintained implementation formatting/comment changes.
Issue: [#35](https://github.com/ThePyProgrammer/slowrun/issues/35).
Clean baseline: `c874c9a4c27049803e8f46ea2d92a126b621e554`.
The distributed code is now committed in that baseline, rather than an untracked
audit target. Original issue baseline `6b4ec85` remains historical context.

## Scope and tooling

The initial audit contains 130 Python files: the 129 existing files in
`src/slowrun/`, `examples/`, `tests/`, plus the new readability utility in `tools/`.
It also contains 37 Python documentation fences, including the new contributor
guide. The audit covers every file/block in that scope, with a baseline identity,
review state and explicit exemption. Current guide snippets are maintained;
historical validation/source excerpts retain their recorded text. Later evidence
snippets are registered separately rather than pretending they existed at baseline.

Use a single pinned formatter: YAPF 0.43.0, pep8 base, 100 columns, 4 spaces,
`join_multiple_lines=false`, `spaces_around_power_operator=true`, compact default/
keyword assignments, no split immediately after named/default assignment, and
dedented closing brackets. pycodestyle 2.15.0 checks E225/E226/E227/E228/E231/E241/
E242/E251/E701/E702/E703. Tool versions live in dev dependencies and uv.lock;
CI uses the same pins without installing the model environment. The rollout
demonstration catches 9 errors in a deliberately compact operator/semicolon/inline-
suite example, yields 0 after formatting and keeps an identical AST.

This choice settles the issue's power-spacing requirement without mixing competing
formatters. Do not enable import sorting, broad lint autofixes or code rewrites.
The helper refuses formatter output with a changed AST and checks the exempt
kernel mirror's original byte hash. Archived Python source also has Git text
conversion disabled to preserve its bytes on fresh Windows checkouts.

## Review and commits

Use small module/domain batches, separating mechanical formatting from stage/
tensor-shape annotations. Start with attention/head mixing, portable optimizer/
objectives, distributed optimizer/trainer and data/evaluation; then cover remaining
models/training/studies/qlabs/runtime, examples, tests and current guide snippets.
Record each batch's paths, actual commit, AST result and review notes. The final
audit distinguishes automated format/AST coverage from manual stage/shape review.

Explain non-obvious reshape/view/transpose, matmul/einsum, gather/scatter, mask,
broadcast and reduction contracts. Define batch/time/model width/query/KV heads/
head width, rows/columns and rank/chunk axes where used. Cover tall/wide Gram
matrices, reduced variance keepdims, MTP alignments, recurrent/sharing boundaries,
physical versus source readout coordinates and padded distributed owner chunks.
Keep established mathematical names and all public/checkpoint/output names.

Review stages manually and add meaningful blank-line boundaries. Comments should
explain layout/invariants, not narrate every scalar assignment. Existing clear
comments/docstrings may satisfy a contract; do not add redundant labels.

## Preservation and validation

For all pre-existing non-exempt maintained Python, require identical ASTs to the
baseline with source locations excluded. Comments only: do not silently change
runtime docstrings, literal values, expressions, operation order, dtype/device,
RNG/collective order, target alignment, schedules, model/optimizer ownership or
checkpoint keys. No local renames/structural refactors are planned. If one proves
necessary, isolate/explain it and use the existing independent references; do not
weaken tolerances. The current independent CPU numerical tolerances remain those
of their tests and frozen historical protocols.

After tensor-heavy review batches, run the existing relevant reference/invariant
tests. After the final batch, run the complete offline suite, record the actual
revision/count/duration and any failure. No new formatting-unit tests or training
campaign. Preserve source notices, archived scripts, recipe/frozen JSON hashes,
licenses and original kernel bytes. CUDA/NCCL/FA3/FP8/compiled hardware behavior
remains outside this CPU cleanup evidence; deferred validation stays in #37 and
campaign #18 remains separate.

Finish only when all original #35 criteria have supporting inventory/enforcement/
shape/stage/AST/regression evidence. Update its GitHub field notes with the four
required resolution sections, before/after event table, representative actual
diffs, all small commits, criterion mapping and limitations. Keep #35 open pending
review/merge and preserve the original problem and acceptance criteria.
