# Document-local FIM implementation validation

Validated implementation: `38ad851d5a51f8f28d7ad04467f257e1682602c4`.
The saved diagnostic used a clean checkout at that revision. The subsequent
evidence commit changes documentation only. Issue #8 tracks review/merge; parent
#1 remains open for remaining components and comparative validation.

## Explain it to me like I'm 10: before and after

Fill-in-the-Middle (FIM) cuts text into a prefix P, middle M and suffix S. During
practice, the model sees the other pieces before generating M. Markers identify
the pieces. The model still uses ordinary left-to-right causal attention; only
the training text order changes. Tests show correct reordering and accounting,
and a small text run learned. This does not establish a Tiny-track improvement.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure | Original-order batches or separate R2L policy | Independent **FIMSpec with explicit real marker IDs and PSM/SPM rates**, default off |
| 2. Prepare | Original document rows | Enabled path **splits within documents into bounded fragments**, samples route/pivots independently of model RNG |
| 3. Reorder | Original content | **PSM or SPM**, retaining boundary delimiters and every original token before declared tail dropping |
| 4. Label | Shift original rows | **Shift transformed rows**, ignore inserted controls/padding; audit valid natural targets separately |
| 5. Train/record | Existing objectives and counters | Same objectives with explicit transform guard; **natural/control/padding and route ledgers** |
| 6. Evaluate/restore | Unmarked forward evaluation/checkpoints | Same evaluator; **checkpoint metadata preserves FIM mapping** |

Both rates zero use the original loader exactly. No R2L/FIM combination is
implicit. Better ordinary forward prediction is a hypothesis requiring controls.

## Code changes (TL;DR)

- [`FIMSpec`, `DataSpec.fim`, `build_batches`](../../../../src/slowrun/experiment.py):
  immutable rates/marker mapping, nested JSON codec, default-off dispatch,
  validation against logical vocabulary and context, and rejection of enabled
  FIM+R2L. Caller registers IDs; no automatic trained-checkpoint resizing.
- [`fim_permutation`, `fim_choice`, `FIMBatches`](../../../../src/slowrun/data/fim.py):
  manual permutation oracle, source-traced automatic pivots, isolated CPU route/
  split RNG, document-local context-bounded fragments, row labels and role ledger.
  Internal protected/short content falls back to a declared forward format.
- The existing `transform_spec`/accounting interfaces are shared with
  [R2L](../../../../src/slowrun/data/reversal.py). Common
  [`validate_transform_training`](../../../../src/slowrun/experiment.py) is used by
  [`Trainer.fit`](../../../../src/slowrun/training/trainer.py) and the
  [study protocol](../../../../src/slowrun/studies/protocol.py): Torch only,
  document-aligned MTP when requested, all marker/protected IDs protected by
  combined corruption. Existing R2L output/guards retain regression coverage.
- [Runner](../../../../src/slowrun/studies/runner.py): reuse data accounting and preserve
  marker mapping in ordinary/average/mixture checkpoint metadata. Evaluation
  remains unmarked forward CE/BPB. Model architecture/checkpoint format unchanged.
- [Standalone example](../../../../examples/fim_study.py),
  [independent tests](../../../../tests/test_fim.py) and [usage](../../../building_gpts.md).

Representative actual-code excerpt, abridged with context omitted:

```python
prefix, middle, suffix = tokens[lo:lo+a], tokens[lo+a:lo+b], tokens[lo+b:hi]
first, second = (prefix, suffix) if mode == "psm" else (suffix, prefix)
pieces = (tokens[:lo], tokens.new_tensor([spec.prefix_id]), first,
          tokens.new_tensor([spec.suffix_id]), second, tokens.new_tensor([spec.middle_id]),
          middle, tokens[hi:])
```

Sources: [Chen et al., section 2.2](https://arxiv.org/html/2606.16246v1) and the
authors' [model.py at ff8dafcc](https://github.com/michaelchen-lab/data-augmentations-for-pretraining/blob/ff8dafcc5602d155aa62d199486769c683cc6665/src/model.py).
The pinned conventions are PSM `[fp,P,fs,S,fm,M]` and SPM `[fp,S,fs,P,fm,M]`.
Automatic cuts are two distinct uniform indices in [0,n), sorted a<b; prefix may
be empty while middle/suffix are nonempty. The manual helper additionally defines
equal/end cuts for empty-segment tests. This is original code, not an imported
author wrapper or a reproduction of its model/results.

Library adaptations are explicit: preserve all fragment content rather than
discard three packed content positions; keep boundary delimiters; put a complete
fragment in each row; use a separate forward marker for unchanged/fallback rows;
ignore control targets. Protected internal tokens or fewer than two body tokens
trigger forward fallback. These choices and padding costs need controlled study.

## Validation and completion evidence

The [version-1 contract](protocol.md) and author-source review were posted on
issue #8 before implementation. All **111 offline CPU tests passed in 55.124
seconds**, including eight new methods. No acceptance thresholds changed.

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

| Original completion criterion | Evidence |
| --- | --- |
| Source/reference investigation before implementation | Prior issue comment and contract pin author revision, exact PSM/SPM order/pivot distribution, markers, minimum lengths, fallback, row layout/RNG/evaluator and bounded diagnostic |
| Hand-selected reorderings/labels, no content loss or crossing | Literal PSM/SPM sequences, shifted empty-segment label oracles, preserved natural multiset/source tensor, boundary delimiters, one-fragment-per-row/doc-ID checks |
| Empty/short/truncated cases, marker validation, role accounting | Empty prefix/middle/suffix/helper input; singleton/all-protected/internal-protected fallback; hand-enumerated rows/labels/roles; dropped global-batch row with separate natural/control count; invalid IDs/context/cache checks |
| Disabled parity and reproducible split choices | Exact legacy PackedData/DocumentBatches training/order/global-RNG parity; enabled evaluation equals unmarked loader; zero creates no transform generator; stateless route/pivot repetition, separate epochs and coherent rank shards |
| Spec/checkpoint/provenance and learning diagnostic | JSON/legacy codec, all recipe defaults off, actual checkpoint mapping/weights/vocabulary, four frozen standalone CE protocols and complete clean-revision FIM50 learning run below |
| Existing regressions, defaults and attribution | Full 111-test suite includes previous source-parity/studies/IHA/stochastic-depth/corruption/R2L checks; source references and existing third-party notices preserved |
| GitHub completion field notes before resolving | This criterion map, implementation revision, actual results/artifacts/exclusions saved on issue #8; review/merge tracked separately |

Scalar FP64 CE/document-MTP losses and logit gradients match independent
per-anchor log-softmax enumeration at rtol=1e-10, atol=1e-12, including empty
prefixes, control targets, padding and delimiters. This is numerical composability
evidence, not a promoted FIM+MTP experiment. Generic training rejects FP8, wrong
MTP alignment and inadequately protected corruption; enabled R2L+FIM is rejected.
Early-stop tests distinguish yielded data from optimizer completion. No unresolved
test failures remain. Filesystem tests used execution outside the sandbox because
of the known Windows temporary-directory ACL restriction.

## Frozen standalone study and actual learning evidence

The [public matrix](matrix.json) preserves the original manifest and all four
complete protocol envelopes. Manifest SHA-256:
`2cd5f687cba2b782588f643a0946e4d2ea397e41c3dc788c890d97b9e043de34`.
Every protocol froze before the saved run and its file hash was unchanged afterward.

| Standalone CE configuration | Rates PSM / SPM | Planned updates | Execution |
| --- | --- | --- | --- |
| `off` | 0 / 0 | 36 | Frozen, unexecuted |
| `psm` | 1 / 0 among eligible fragments | 54 | Frozen, unexecuted |
| `spm` | 0 / 1 among eligible fragments | 54 | Frozen, unexecuted |
| `fim50` | 0.25 / 0.25 among eligible fragments | 54 | Completed 54/54 |

Common setup: authored ASCII source, explicitly extended logical vocabulary261
(fp256/fs257/fm258/forward259/pad260, zero-byte controls), protected newline10;
width32/depth2/context16, natural fragment capacity13, batch2/accumulation2, six
epochs, seed42, unchanged optimizer/schedule, CPU FP32 Torch/SDPA, one thread,
fixed live checkpoint selection. No reversal, corruption or MTP study is bundled.

The run used 438 raw unique original tokens across 18 documents. Every epoch
formed 36 fragments and retained all 438 original tokens with no tail drop.
Across six epochs, it yielded 53 PSM, 54 SPM and 109 forward fragments. These are
sampled probabilities, not exact quotas. The row ledger and a separate audit
computed directly from emitted token IDs/document IDs agree exactly:

| Measurement | Count |
| --- | --- |
| Completed updates / yielded microbatches | 54 / 108 |
| Total input presentations | 3,456 |
| Natural input presentations | 2,628 |
| Inserted-control input presentations | 430 |
| Padding input presentations | 398 |
| Valid natural training targets | 2,628 |
| Ignored control-target slots | 214 |
| Ignored padding-target slots | 614 |

Exact input partition: 2,628 + 430 + 398 = 3,456. Targets are separately shifted:
2,628 + 214 + 614 = 3,456. First-position controls have no preceding prediction;
an initial natural delimiter in other inputs can be input-only. Added controls
and repeated presentations are not additional unique natural source text.

| Actual metric | FIM50 CE |
| --- | --- |
| Initial clean forward training CE, nats/token | 5.5638567503 |
| Final clean forward training CE, nats/token | 0.6994216733 |
| Clean held-out reporting CE, nats/token | 1.1697559512 |
| Clean reporting BPB, bits/byte | 1.6876011098 |
| Auxiliary target predictions | 0 |
| Wall through scoring, seconds | 2.4048357997 |

Final reporting scores 123 targets/bytes; training diagnostic evaluation scores
369 clean targets. Both use the original unmarked forward evaluator, not FIM
training loss. The run meets its frozen learning criterion. No baseline was
executed, and baseline packing has only 36 planned updates versus 54 for positive
FIM. This is one tiny-text seed, not a matched-packing/compute efficacy study or
evidence of a FineWeb/Tiny gain or speedup.

Timing is empirical runner preflight-through-scoring/checkpoints, including
per-epoch transform/packing inside fit/wall time. Update-only timers exclude
loader work. Process startup/final artifact serialization are separate. The
independent pretraining tensor audit took 0.0363221001 seconds outside the runner
timer and is reported separately. The 60-second budget is checked at work
boundaries, not a certified hard deadline.

Reproduce at the validated revision with a fresh output directory:

```text
.venv/Scripts/python.exe examples/fim_study.py --output runs/fim_repeat --run fim50
```

The command freezes all four configurations before running FIM50. Public
[measured summary](summary.json) includes every epoch ledger, stage duration,
independent tensor-audit counts and protocol/checkpoint/artifact hashes. Every
artifact-manifest entry was recomputed successfully; actual live checkpoint
metadata matches the frozen FIM mapping and model vocabulary261. Histories,
checkpoints and test logs are local-only in `runs/issue_008_38ad851/matrix/` and
`runs/issue_planning/fim_tests.log`. No public checkpoint URL is claimed.

## Follow-ups and remaining limits

- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns paired-seed,
  target-hardware comparisons, including matched packing/marker controls before
  attributing effects to FIM. The other three frozen cells remain unexecuted.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns H100/distributed
  validation. Shard consistency is not a distributed trainer. GPU/compiled/FP8
  remain unverified; enabled transform objectives require Torch. CPU fragment
  preparation and padding have real costs.
- [#7](https://github.com/ThePyProgrammer/slowrun/issues/7) supplies the shared
  interfaces; reversal is separate and not enabled implicitly. [#6](https://github.com/ThePyProgrammer/slowrun/issues/6)
  owns input corruption, and [#9](https://github.com/ThePyProgrammer/slowrun/issues/9)
  owns MIR. Combined methods require separately frozen protocols/evidence.
- Callers register real IDs and accurate protected delimiters. No automatic
  tokenizer/checkpoint resizing or exact loader/RNG resume is provided. Empty
  helper segments are defined; existing source-cache format still forbids empty
  documents. Defaults and the forward evaluator remain unchanged.
- Parent [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) stays open.
  Evidence applies to the validated revision; subsequent functional changes need
  new checks. Documentation-only publication requires no expensive rerun.
