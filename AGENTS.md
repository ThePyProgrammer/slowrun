# Repository guidance

## Scope and research evidence

This repository is a composable GPT library and collection of source-traced
NanoGPT Slowrun experiments. Explain the actual text-to-prediction-to-update
flow when adapting guidance from another domain. Define terms for a reader
learning machine learning; do not invent robotics sensors or hardware here.

Keep architecture, objective, data, evaluation, and runtime changes explicit.
Read `docs/tiny_track_testing.md` before planning benchmark comparisons.
Distinguish implemented components, source-fidelity differences, and unverified
hardware paths. Never equate a CPU smoke test with learning or a leaderboard
result. Do not launch costly training merely to write or resolve documentation.

## Code readability

Follow [the readability guide](docs/code_readability.md). Use the pinned YAPF
formatter and targeted pycodestyle checks through `python tools/readability.py`.
Separate mechanical formatting from stage/shape explanations in small commits.
For whitespace/comment-only edits, compare ASTs against the pre-edit revision.
Preserve arithmetic, dtype/device/RNG/collective order, public names and checkpoint
keys. Archived scripts, frozen evidence and the unmodified FP8 kernel mirror are
protected; use the audit's explicit exemptions rather than blanket exclusions.

## Issue writing

When creating or substantially rewriting an issue, include these sections:

- **Explain it to me like I'm 10:** Explain the problem respectfully in everyday
  language. Define necessary terms and use a simple example where useful.
  Keep claims conservative; distinguish observed failures, missing capability,
  hypotheses, and missing evidence.
- **How the current system works:** Describe the actual ordered data-to-model-
  to-loss-to-optimizer/evaluation flow. Reference relevant files and functions.
  Include a small existing-code excerpt or symbolic algorithmic pseudocode
  where useful. Label abridged excerpts and pseudocode, and separate current
  behavior from proposed behavior.
- **Implementation plan:** Provide a concrete ordered starting plan with code
  locations and snippets to inspect, proposed changes, dependencies, assumptions,
  and important open design choices. Do not present an untested design as an
  established solution.
- **Subtasks and completion criteria:** Use actionable checkboxes for
  investigation, implementation, meaningful regression tests, and the evidence
  required for completion. Make criteria measurable and freeze them before live
  validation. State limitations and exclusions explicitly.

For every subissue, link its parent and include **How this helps the parent
issue (like I'm 10)**. Explain its contribution, what remains for the parent,
and dependencies on other subissues.

Keep issues independently reviewable and appropriately scoped. Search existing
open and closed issues before creating duplicates; link related work. Use native
GitHub parent/subissue and blocking relationships when available. Keep the parent
open while core criteria or blocking subissues remain unresolved.

Preserve reproduction details, baseline references, units, revisions, and
validation artifacts. Distinguish empirical estimates from certified bounds,
artifact completion from successful behavior, and a conservative stop from useful
exploration. An inconclusive or interrupted attempt is not a successful run.

## Exploration and live validation

Before a live training or hardware comparison, freeze a versioned protocol that
specifies data/cache identities and splits, baseline and candidate revisions,
resolved specs, hardware/precision/backend, global batch and accumulation, seeds,
complete schedule, time/compute limits and timer boundaries, evaluator, candidate
selection, metrics with units, numerical tolerances, and decision/stop rules.
Record any changes as a new protocol version before collecting new results.

Separate unique tokens from repeated presentations, optimizer updates, recurrent
passes, and auxiliary work. Include teacher/scoring/selection costs where used.
Use matched baselines and paired seeds; keep calibration separate from final
reporting. Synthetic data checks execution, not language learning. Report losses
in nats/token and identify BPB separately. Do not count changed evaluators or
test-time training as an unchanged standard benchmark.

Use available, already-authorized resources within the stated budget. Writing
issues does not authorize executing the planned GPU campaigns. If referenced
exploration rules are absent, identify the missing rules and material assumptions;
do not fabricate them or substitute a different domain's validation protocol.

## Issue resolution

When resolving or clearing an issue, update its GitHub record with completion
field notes. Preserve the original problem, reproduction details, and acceptance
criteria. Do not leave the resolution only in chat or local documentation.
Include these sections:

- **Explain it to me like I'm 10: before and after:** Explain former behavior and
  the change in everyday language. Add a side-by-side table of ordered algorithm
  events before and after, with **bold text** identifying changed behavior.
  Distinguish predictions from actual execution and define important terms.
- **Code changes (TL;DR):** Summarize concrete files/functions and why each
  changed; link implementation commits and relevant code. Use small representative
  diffs that match actual commits. Label abridged diffs, omitted context, and
  illustrative pseudocode. Never present invented code as a literal diff.
- **Validation and completion evidence:** Map every original criterion to tests
  or measured results, identify the validated revision, and update completed
  checkboxes. Link validation notes and available artifacts. Identify local-only
  artifacts honestly; never invent public URLs. Record actual durations,
  regressions, unresolved failures, and exclusions. Do not rerun expensive live
  tests for documentation-only closure unless evidence is missing or code changed.
- **Follow-ups and remaining limits:** Link specific existing issues and explain
  their scope/dependencies. Check for existing follow-ups before creating new
  ones. Distinguish completion at the validated revision from later changes that
  block or regress behavior on the current branch.

Mark an issue **completed** only when its stated scope and acceptance criteria
have supporting evidence. Keep incomplete parents open and do not silently narrow
criteria to justify closure. For partial work, record progress and remaining work
without closing the issue. A research finding may be negative; only criteria that
explicitly require an improvement require a positive gain.

After updating an issue, verify the saved notes, checklist, relationships, and
final state. Report its link and remaining blockers. Commit repository
documentation changes in small logical commits.

## Validation evidence layout

Keep new evidence under `docs/validation/<area>/<topic>/`, with `README.md` for
measured notes, `protocol.md` for preregistration, `summary.json`/`matrix.json`
when applicable, and adjacent plots. Update [the evidence index](docs/validation/README.md).
Preserve frozen record bytes/hashes and historical paths; fix current Markdown
navigation when moving documents rather than rewriting immutable evidence.

## Pull request merge commits

When merging a pull request, use a merge commit with this exact message format:

```text
<Title of PR> (#<number of PR>)

- <First commit title in the PR>
- <Second commit title in the PR>
- <Continue for every commit in PR order>
```

Read the actual current PR title and all commit titles before merging. Preserve
their wording and list the commits in PR order, oldest first. Use the title plus
`(#<number>)` as the merge title and the Markdown bullet list as its description.
Verify the saved merge commit message, then switch to `main` and fast-forward it
to the merged remote revision. Closing a PR without merging creates no merge
commit; do not fabricate one for an unmerged closure.
