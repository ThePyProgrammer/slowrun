# Source-traced distributed runner: CPU evidence, H100 gate open

Validated functional revision: `90670356b2297e60d5cb188fae56eee400fa3731` on 2026-12-02. Baseline main:
`6b4ec85f77db895e12a848a07313fe368230c233`. [Issue #3](https://github.com/ThePyProgrammer/slowrun/issues/3)
now covers implementation and portable reference validation. At the user's explicit
request on 2026-12-02, the unmet eight-H100 requirement moved to the separate open
issue [#37](https://github.com/ThePyProgrammer/slowrun/issues/37). The
[pre-transfer record](https://github.com/ThePyProgrammer/slowrun/issues/3#issuecomment-7356020010)
preserves every original criterion; no hardware test has passed. Dependency
#2 is complete; parent #1 and dependent campaign #18 remain open. Saved training
ran once at a clean revision; later evidence changes documentation only.

## Explain it to me like I'm 10: before and after

Two workers should train one model together, rather than quietly training two
different models. Each worker now calculates errors from its own examples. The
optimizer shares those gradients, gives each worker responsibility for some
weights, then shares the updated weights back. This follows the original
Slowrun runner's design. The CPU tests show that the workers agree with a serial
reference; they do not show that eight H100s finish a benchmark within its budget.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Launch | Rank metadata/helpers; general Trainer is single-device | **Explicit owned/borrowed process-group context**, rank/device/backend validation and bounded teardown |
| 2. Initialize | Independent model/trainer construction | **Validate common settings and broadcast initial parameters/buffers and post-init RNG streams**; no post-construction reseeding |
| 3. Predict/backpropagate | Local CE or custom MTP feature/head calls | Same model methods; **source accumulation/local meta rules**, explicit normalization choice; custom methods are not hidden behind DDP |
| 4. Share gradients | No generic synchronized update | **Source-style Adam all-reduce/first-axis shards and padded whole-matrix Muon reduce-scatter**; readout coordinates match source transpose |
| 5. Update | Independent portable per-parameter optimizer | **Source batched kernels and owner state**, followed by all-gather; source BF16 or separately named CPU FP32 reference numerics |
| 6. Track/evaluate/save | Single-device records/averages/checkpoints | **Source cadence/schedules, global evaluator totals, every optimizer shard and mixed-dtype model manifest** |
| 7. Handle failure | Rank-local errors could leave unsynchronized trainers | **Agreed activity/finite/phase checks, failed-state stop and finally teardown**; hard process death uses connection error/timeout |

These are implemented/executed events in the supported CPU subset. A gradient is
an error signal for changing a weight. Reduce-scatter gives each worker an averaged
piece of that signal; all-gather shares its resulting weights. CPU correctness,
hardware execution, throughput and score improvement are distinct claims.

## Code changes (TL;DR)

Implementation commit: [9067035](https://github.com/ThePyProgrammer/slowrun/commit/90670356b2297e60d5cb188fae56eee400fa3731).

- [`ShardedMuonAdamW`](../../../../src/slowrun/distributed/optim.py) ports the source
  kernels and matrix/first-axis ownership. NCCL uses AVG; CPU/Gloo uses SUM/divide.
  Global gradient presence handles rank-local absence safely. State/layout checks
  preserve ownership, padding, dtypes, counters and source readout coordinates.
- [`DistributedTrainer`](../../../../src/slowrun/distributed/trainer.py) implements
  source local accumulation/meta, rounded schedules, zero-based EMA cadence,
  stream epoch termination, finite epoch tails, global evaluation and shard/model
  checkpoint manifests. Ordinary Trainer rejects multi-rank use instead of silently
  launching unsynchronized copies. Shared role grouping was extracted without
  changing single-device numerical behavior.
- [`distributed_session` / phase guards](../../../../src/slowrun/distributed/collectives.py)
  own initialization/teardown explicitly and coordinate errors. Failed trainers
  stop; partial optimizer writes are not atomically rolled back. Borrowed groups
  remain alive after nested contexts.
- [`SourcePackedStream`](../../../../src/slowrun/distributed/data.py) ports the
  infinite source loader, including cumulative no-document-shuffle batch order and
  accumulation crossing epoch boundaries. Existing finite loaders remain available.
- [`plan.py`](../../../../src/slowrun/distributed/plan.py),
  [`run.py`](../../../../src/slowrun/distributed/run.py) and the CLI freeze/cache-check
  full resolved requests and record each rank's metrics, work, wall, states, failures
  and all file hashes. [`distributed_study.py`](../../../../examples/distributed_study.py)
  supplies the bounded CPU file-rendezvous launcher. No GPU campaign was launched.
- [`test_distributed.py`](../../../../tests/test_distributed.py) and
  [`test_distributed_plan.py`](../../../../tests/test_distributed_plan.py) add eight
  source-definition/independent-reference/integration/recording tests, including
  real processes and peer death. [Usage/fidelity table](../../../distributed_runner.md)
  records source matches, deliberate extensions and unverified hardware paths.

Abridged literal implementation excerpt; omitted surrounding branches/context:

```python
source=p.T if id(p) in self.transposed_parameters else p
grad=p.grad if p.grad is not None else torch.zeros_like(p)
if id(p) in self.transposed_parameters: grad=grad.T.contiguous()
small=p.numel()<1024 or source.shape[0]%self.world_size!=0
```

The library's physical readout stays `[vocab,width]`; optimizer-coordinate views
match the original `[width,vocab]` source. This matters for first-axis ownership
and state shapes even though Adam's arithmetic is elementwise.

## Validation and completion evidence

[Version1 contract](protocol.md) and
[GitHub registration](https://github.com/ThePyProgrammer/slowrun/issues/3#issuecomment-7352971440)
preceded implementation/saved training. [Version2 source-layout clarification](protocol_v2.md)
and [registration](https://github.com/ThePyProgrammer/slowrun/issues/3#issuecomment-7354906960)
preceded the readout-shard tests/saved training. Budgets, data grid, seeds, numerical
tolerances and acceptance rules were unchanged. [Matrix](matrix.json) is the unchanged
full frozen plan envelope; [summary](summary.json) is an unchanged measured-record
copy with serial reference, per-rank metrics, all hashes and explicit hardware flags.

| Original criterion | Evidence/status |
| --- | --- |
| 1. Source/reference choices before implementation | Pinned source hash verified against local manifest and upstream main; registered v1 contract plus v2 layout clarification; source/extension/unverified boundaries explicit |
| 2. Rank equality and global-batch reference | Two actual Gloo ranks match independent serial references at rtol1e-4/atol1e-5 across warm updates; sharded/replicated Adam moments, transposed readout, padded Muon weights/momentum/variance/counters checked |
| 3. Uneven targets, tails, ties, recurrence/MTP/meta/errors | Global-valid mode including zero-target ranks versus independent target-weighted reference; separate source-rank-mean reference for uneven counts; both Torch MTP alignments, actual two-pass U-Net recurrence, ties, local support/query meta and accumulation bypass, finite tails, source loader order, checkpoint validation, coordinated forward/nonfinite/config errors and bounded hard peer exit |
| 4. Single-device defaults and unsupported modes | Previous209 regressions plus new guards; ordinary Trainer rejects multi-rank launch/group; unsupported precision/backend/custom optimizer/soup/policies reject before training; import starts no group |
| 5. Frozen H100 protocol and actual eight-GPU baseline | **Transferred, still unvalidated:** user-requested split moves this unchanged requirement to [#37](https://github.com/ThePyProgrammer/slowrun/issues/37). Only a non-executable [hardware template](h100_template.json) exists. Node/cache/budget identities and actual full-horizon NCCL/FA3/FP8/compile loss/timing/memory artifact remain required there |
| 6. Keep issue open without hardware evidence | **Honored by the explicit split:** #37 stays open and natively blocks #18; CPU artifacts are not substituted for H100 evidence |
| 7. Regression/source/reference suite and attribution | All 217 tests pass; source AST definitions execute without module setup; kernels match bitwise on CPU; MIT notices preserved; source and implementation differences documented |
| 8. GitHub field notes and unchecked work | These original-criterion mappings, validated revision, actual commands/results/times/local artifact identities and exclusions are posted on #3; the transferred hardware criterion stays unchecked in #37 and parent remains open |

Command: `.venv/Scripts/python.exe -m unittest discover -s tests -v`.
Result: **217 passed in 187.446 seconds**.
An earlier complete suite also passed 217 tests in 198.359 seconds. The final source
audit removed an unnecessary CUDA float32 matmul precision override and froze the
actual setting; the complete suite was rerun. CPU tests validate the CPU subset;
none exercised CUDA/NCCL/FA3/FP8/compilation. No unresolved CPU regression observed.

The first focused integration run had one failure among six methods (13.789 seconds):
its independent document-MTP reference omitted document attention masks. The
corrected independent reference, including actual two-pass recurrence and metadata,
passed without changing library math or tolerances. Source-kernel, loader and
peer-death checks had already passed. The pre-readout six-method suite passed in
15.515 seconds, and the added readout-coordinate suite passed subsequently.

Saved diagnostic command at the clean revision:
`.venv/Scripts/python.exe runs/issue_planning/validate_distributed.py`.
The local validator runs the committed launcher once, then replays the same rank/
microbatch order in one process with independent local CE gradients and the AST-
extracted original source kernels (only the declared FP32 polar cast changed).
It compares every final weight and owner momentum/variance/Adam moment/counter,
all update losses/LRs, report totals and all recorded hashes. It is not another
unsynchronized Trainer used as the reference.

Frozen settings: authored ASCII/byte corpus, seed 42 on both ranks, V256/T16/
width32/depth2/heads4, one CPU thread per rank, FP32 SDPA, `fp32_reference`
numerics, `source_rank_mean` normalization, source packed stream/document shuffle,
six epochs, B2/rank, accumulation2, global 128 input positions/update, nominal 18
updates and full source epoch termination. Existing diagnostic LR/schedule/EMA/
recency settings, fixed live report, no meta/auxiliary policy. Shared 180-second
CPU execution budget including worker spawn/join and serial audit; 30-second PG
timeout. Source BF16 kernel tests are a separate claim from this FP32 learning run.

| Execution | Updates | Initial train CE | Final train CE | Report CE (nats/token) | Report BPB (bits/byte) | Rank wall (seconds) |
| --- | --- | --- | --- | --- | --- | --- |
| rank0 (global metrics) | 18 | 5.546232661 | 0.593631580 | 0.751309112 | 1.083909930 | 5.515631 |
| rank1 (global metrics) | 18 | 5.546232661 | 0.593631580 | 0.751309112 | 1.083909930 | 5.485431 |
| independent serial source-kernel reference | 18 | same initial weights | not separately scored | 0.751308873 | 1.083909586 | 2.196557 training only |

Rank metrics above are globally aggregated, not independent per-rank scores.
Both ranks completed/learned; serial weight/state/loss/metric agreement met the
frozen tolerance. Maximum absolute parameter difference:
`2.14576721191e-06`; optimizer state:
`1.71363353729e-07`; update loss:
`2.38418579102e-07`. These are empirical CPU measurements.

Each rank's report records the same global work: 18 optimizer updates, 72 local
microbatch objective calls across both ranks, 2,304 input presentations and 2,304
valid targets. There are 438 unique source tokens, reused over six packed epochs.
Source packing drops global row tails and permits cross-document targets, so
these valid-target counts intentionally differ from earlier document-aware
single-device studies. Equal initial corpus names do not make changed packing an
unchanged evaluator. The frozen report scores 128
targets/bytes, with no candidate selection or transferable-gain claim.

Parent spawn/join wall: **8.635345 seconds**;
maximum rank training wall: 0.757973 seconds;
maximum rank entry-through-checkpoint wall: 5.515631 seconds.
Initial preparation: 2.468497 seconds,
separate. Final rank-zero publication/hash: 0.018569
seconds; successful serial replay/audit: 4.389974 seconds,
including serial training oracle: 2.196557 seconds. Timers overlap;
do not add child/parent/component times twice. CPU peak memory was not measured;
CUDA memory fields are null, not zero measured GPU memory. No throughput, 900-second,
source-score or H100 performance result is claimed.

All **15 saved artifact hashes** verified, including
input caches, frozen plan, rank histories, model/every optimizer shard and manifests.
Raw files remain local under `runs/distributed_validation_v1/`; test log:
`runs/distributed_tests.log`; local audit script:
`runs/issue_planning/validate_distributed.py`. Summary retains identities/checksums;
no public raw-checkpoint URL is invented. Published matrix/summary preserve measured bytes.

## Follow-ups and remaining limits

- [#37](https://github.com/ThePyProgrammer/slowrun/issues/37) now owns the actual
  eight-H100/NCCL/FA3/FP8/compiled full-source-horizon validation, immutable resolved
  hardware protocol and measured timing/peak-memory/loss evidence. The template is
  not that evidence. No GPU resources are available on this CPU-only machine.
- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns candidate screening/
  paired confirmation after that prerequisite. No GPU campaign is authorized or
  implied by this CPU implementation/evidence publication.
- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) remains open for hardware,
  live study and final capability/evidence matrix. Its #37 checkbox remains open.
  The explicit user-requested split preserves the hardware requirement and history.

Source: [tiny/train.py at ee82218](https://github.com/qlabs-eng/slowrun/blob/ee822184ef48d5dc7390f717fe61ae4df32f0526/tiny/train.py).
Source mode ports the sharded algorithm/kernels; composable initialization and
scalar grouping, explicit failure/normalization/restore/EMA-count guards and
compilation boundaries are documented differences. The full source program,
FP8 approximation, GPU numerical tolerance, warmup/performance, original checkpoint
format and source score are not certified by CPU parity. Restoring model/optimizer
does not restore loader/RNG/schedule/EMA accumulators; no exact-resume or atomic
rollback guarantee. Completion evidence applies to the validated CPU revision;
later changes need their own checks. #3's revised implementation scope has portable
completion evidence; #37 stays **open** with the original unmet hardware acceptance
criterion. No code, test result, frozen matrix/summary bytes or GPU-validation
claim changed for this administrative split, and no training was rerun.
