# Document-local R2L implementation validation

Validated implementation: `1f29a82c4c709c674b4c8790fe4ca92715d9a99f`.
Saved diagnostics used a clean checkout at that revision. The subsequent evidence
commit changes documentation only. Issue #7 tracks review/merge; parent #1 stays
open for the remaining research components and comparative campaign.

## Explain it to me like I'm 10: before and after

A token is a small text piece. The model can now practice some documents with
their content tokens reversed. A direction marker tells it which task to do.
Special delimiters stay in place, and the model still reads left to right using
ordinary causal attention. Tests show correct transformation and bookkeeping;
two small runs learned to predict the original forward text better than their
initial random weights. That is not evidence of a useful Tiny-track improvement.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure | Forward document batches | Optional **direction-token mapping and document reversal probability**, default off |
| 2. Transform | Original document content | **Choose each document once per epoch; reverse protected content spans** |
| 3. Pack | Existing unmarked rows | Enabled path **adds document and row direction prefixes**, then packs payloads |
| 4. Label | Shift original rows | **Shift transformed rows**, ignore control/padding/cross-document targets |
| 5. Learn/record | CE/MTP and ordinary counters | **Torch CE/document MTP plus natural/control/padding accounting**, no new model module |
| 6. Evaluate/restore | Unmarked forward evaluator/checkpoint weights | Same evaluator; **checkpoint metadata preserves direction mapping** |

Probability zero uses the original loader exactly. Positive-probability packing
changes row format and update counts; its performance effect is not isolated
from reversal by this implementation check.

## Code changes (TL;DR)

- [`R2LSpec`, `DataSpec.r2l`, `build_batches`](../../../../src/slowrun/experiment.py):
  immutable default-off data policy, JSON-friendly nested codec, strict probability/
  ID/seed validation and enabled document-aware dispatch. Logical vocabulary IDs
  must already exist; padded head slots are invalid. No automatic model resizing.
- [`reverse_document`, `reversal_choice`, `R2LBatches`](../../../../src/slowrun/data/reversal.py):
  reverse maximal non-protected spans without moving protected delimiters; isolated
  CPU SHA-256 streams keyed by seed/epoch/original doc ID, identical across ranks.
  Prefix each document and each row so long-document continuations stay conditioned.
  Discard an incomplete global row batch and account for its original tokens.
- [`Trainer.fit`](../../../../src/slowrun/training/trainer.py): require Torch and
  document-aligned MTP for this loader. Combined corruption must protect reserved
  direction/padding and natural protected IDs. Existing objectives elsewhere stay
  unchanged. No new trainable architectural state or reverse-attention backend.
- [Study protocol](../../../../src/slowrun/studies/protocol.py) and
  [runner](../../../../src/slowrun/studies/runner.py): freeze explicit RNG/data mapping,
  validate zero-byte control IDs, record loader accounting and save data metadata
  in ordinary/averaged/mixture-member checkpoints. Loading restores model shape/
  weights; metadata preserves the mapping, not exact loader/epoch resume.
- [Four-cell example](../../../../examples/r2l_study.py),
  [independent tests](../../../../tests/test_reversal.py) and
  [usage guide](../../../building_gpts.md).

Representative actual-code excerpt, abridged with context omitted:

```python
rows = torch.cat((headers[:, None], stream), dim=1)
documents = torch.cat((ids[:, :1], ids), dim=1)
row_roles = torch.cat((torch.full_like(roles[:, :1], 3), roles), dim=1)
targets = rows[:, 1:].clone()
valid = ((row_roles[:, 1:] == 1) & (documents[:, :-1] == documents[:, 1:])
         & (documents[:, 1:] >= 0))
targets[~valid] = -1
```

Research reference: [Chen et al., arXiv:2606.16246v1, section 2.2](https://arxiv.org/html/2606.16246v1).
No upstream code was copied. Whole-document epoch routing, protected-span
boundaries, repeated row markers and unmarked evaluation are explicit library
adaptations. When protected tokens occur inside a document, each content span
reverses separately; with boundary-only delimiters the entire content reverses.
This is not the paper's exact per-sample routing/offset-conditioning experiment.

## Validation and completion evidence

The [version-1 contract](protocol.md) and source review were posted on issue
#7 before implementation. All **103 offline CPU tests passed in 52.202 seconds**,
including eight new methods. No acceptance thresholds changed.

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

| Original criterion | Evidence |
| --- | --- |
| Source/reference investigation before implementation | Prior issue design comment and contract freeze document routing, delimiter/marker semantics, packing, metadata, RNG, evaluator, backend and readiness limits |
| Exact reversal, unchanged original multiset, markers and locality | Literal toy-document oracle, empty helper input, one-token/all-protected spans, fixed delimiter indices, involution and multiset checks; doc IDs and repeated prefixes prevent cross-document reversal/conditioning loss |
| Labels, empty/short docs, truncation, protected IDs, MTP boundaries | Hand-enumerated packed rows/targets/doc IDs/positions; partial-row padding, dropped global-batch tail, invalid empty/duplicate-start caches; scalar FP64 CE/document-MTP loss and logit-gradient reference at rtol=1e-10, atol=1e-12 |
| Zero probability baseline/evaluation and exact overhead | Exact training/order/global-RNG parity for legacy PackedData and DocumentBatches; enabled evaluation equals original unmarked data; literal natural/control/padding ledger and early-stop yielded-batch tests |
| Spec/checkpoint/provenance and text learning | DataSpec JSON/legacy round trips, all recipe defaults off, logical-vocabulary/checkpoint metadata round trip, four frozen full protocols, two clean-revision readiness runs below |
| Existing regressions, defaults and attribution | Full 103-test suite includes previous source-parity, studies, IHA, stochastic depth and corruption tests; original recipes remain unchanged; research attribution/third-party notices preserved |
| GitHub completion field notes before resolving | Criterion mapping, actual revision/results/hashes/exclusions published on issue #7; review/merge status is separate |

Additional invariants: choices repeat despite unrelated global RNG draws; epochs
use separate streams; two rank shards reconstruct each unsharded global batch
exactly, including shuffled epochs, with identical direction hashes. Source
direction-ID collisions and invalid probabilities/types/seeds/IDs fail. Enabled
studies reject FP8/upstream-flat MTP and inadequately protected corruption.
No unresolved test failures remain. Filesystem tests ran outside the sandbox
because of the known Windows temporary-directory ACL restriction.

## Frozen protocols and saved learning diagnostics

The [public matrix](matrix.json) preserves the original hash-bound manifest
and all four complete frozen protocol envelopes. Manifest SHA-256:
`77985ebad9ca6723fcbf41b2f92f0c25a8846e7bc86e8d2d6bb43d5856ca79ee`.
All four were frozen/validated before either saved run; their file hashes were
unchanged afterward. The two unmarked baseline cells were not executed.

| Policy | CE | Document-aligned shared-head MTP |
| --- | --- | --- |
| Zero probability, original unmarked loader | `ce_off`, frozen, 36 planned updates | `mtp_off`, frozen, 36 planned updates |
| 50% document reversal | `ce_r2l50`, completed 42 updates | `mtp_r2l50`, completed 42 updates |

Shared settings: authored ASCII text; explicitly extended logical vocabulary259
(forward256/reverse257/padding258, all zero bytes), protected natural newline10;
width32/depth2/context16, batch2/accumulation2, six epochs, CPU FP32 Torch/SDPA,
one thread, seed42, common optimizer/schedule and fixed live checkpoint choice.
MTP retains existing weights/predict3/anneal_fraction0.66, with explicit document
alignment for this task. Every training/report evaluation is **clean unmarked
forward next-token** CE/BPB, never reverse-task or auxiliary loss.

Each enabled run used 438 raw unique natural training tokens across 18 documents.
Per-epoch reversed document counts were 11, 12, 9, 12, 7, 10; 50% is a probability,
not a forced half-documents quota. Every epoch retained 430 original tokens and
dropped 8 by the incomplete global row-batch rule. Direction choices and full
data ledgers match exactly between CE/MTP.

| Measurement, per enabled run | Count |
| --- | --- |
| Completed updates / yielded microbatches | 42 / 84 |
| Total input presentations | 2,688 |
| Natural input presentations | 2,412 |
| Document-prefix input presentations | 108 |
| Row-prefix input presentations | 168 |
| Padding input presentations | 0 |
| Valid natural training targets | 2,580 |
| Ignored control-target slots | 108 |

The input-role identity is exact: 2,412 + 108 + 168 + 0 = 2,688. Inserted markers
are overhead, not additional natural unique data. Targets can outnumber natural
inputs because markers predict content. Planned full-epoch global layout counts
are separate from actual per-rank yielded counters; a failed update could still
have consumed yielded data. These complete runs also verified the optimizer
update horizon and ledger/runner target counts agree.

| Measured metric | CE + R2L50 | Document MTP + R2L50 |
| --- | --- | --- |
| Initial clean training CE, nats/token | 5.5561478778 | 5.5561478778 |
| Final clean training CE, nats/token | 1.0757511418 | 1.2633821751 |
| Clean held-out reporting CE, nats/token | 1.1814232493 | 1.4294989361 |
| Clean reporting BPB, bits/byte | 1.7044334629 | 2.0623310261 |
| Auxiliary target predictions | 0 | 2,246 |
| Wall through scoring, seconds | 4.7946346002 | 2.0519997999 |

Initial training metrics are exactly equal; final reporting scores 123 targets/
bytes. Both runs pass the frozen clean-forward learning criterion. This is not
a matched-packing/update/compute comparison: zero-probability protocols have 36
planned updates, while enabled packing has 42. Only one seed and tiny text were
used. No held-out gain or speedup is claimed; the first run has cold setup costs.
Timing is empirical runner preflight-through-scoring/checkpoint time. Per-epoch
transform/packing is included in fit/wall time; update-only timers exclude loader
work. Process startup and final artifact serialization/hashing are separate.
Both runs remained below their 60-second boundary-checked wall budgets, not
certified hard deadlines.

Reproduction commands at the validated revision, with fresh output paths:

```text
.venv/Scripts/python.exe examples/r2l_study.py --output runs/r2l_ce_repeat --run ce_r2l50
.venv/Scripts/python.exe examples/r2l_study.py --output runs/r2l_mtp_repeat --run mtp_r2l50
```

Each freezes all four protocols before running its selected cell. Original
histories/checkpoints are local-only in `runs/issue_007_1f29a82/matrix/`; test logs
are local-only in `runs/issue_planning/r2l_tests.log`. The public
[measured summary](summary.json) records every epoch ledger, stage duration,
protocol/checkpoint/artifact hash and planned horizon. All saved artifact-manifest
entries were recomputed successfully, and actual live checkpoint metadata was
verified against each frozen data mapping. No public checkpoint URL is claimed.

## Follow-ups and remaining limits

- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns paired-seed
  effectiveness/timing, including a matched packing/marker control before
  attributing effects to reversal. The unmarked baselines remain unexecuted here.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns H100/distributed
  baseline validation. Shard consistency tests are not a distributed trainer or
  evidence for GPU/compiled/FP8 execution. Epoch transformation has CPU/memory cost.
- [#8](https://github.com/ThePyProgrammer/slowrun/issues/8) owns FIM with its separate
  marker/label contract. [#6](https://github.com/ThePyProgrammer/slowrun/issues/6)
  supplies corruption; combining it requires explicit protection of every marker
  and delimiter. [#9](https://github.com/ThePyProgrammer/slowrun/issues/9) owns MIR.
- Callers register real tokenizer IDs and accurate protected delimiters; there
  is no automatic vocabulary/checkpoint expansion or exact RNG/loader resume.
  The standalone helper accepts empty input; existing cache format still forbids
  empty source documents. Default recipes/evaluation remain unchanged.
- Parent [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) stays open.
  Evidence applies to the validated implementation; later functional changes
  require new checks. Documentation-only publication needs no expensive rerun.
