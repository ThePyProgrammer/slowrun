# Source-traced distributed runner contract, version 1

Recorded 2026-12-02 before implementation and saved training for issue #3.
Baseline main: `6b4ec85f77db895e12a848a07313fe368230c233`.
Dependency #2 is complete. Parent #1 and campaign #18 remain open.

## Reference and fidelity target

Use Q Labs Slowrun `tiny/train.py` at
[`ee822184ef48d5dc7390f717fe61ae4df32f0526`](https://github.com/qlabs-eng/slowrun/blob/ee822184ef48d5dc7390f717fe61ae4df32f0526/tiny/train.py),
matching `scripts/current/train.py` SHA256
`c62b0dc1c0dff102ec2bce38f052720ac1331a8f83bb3ebaaf87b4f22123c586`.
Upstream main was checked against this same commit before design. Do not import
the training program: it executes setup/training at module scope.

Trace `DistMuonAdamW` and its two update kernels, `DataLoader`, initialization,
accumulation, meta-gradient branch, LR/momentum/WD/SWA scheduling, EMA cadence,
evaluation and teardown. The target is its optimizer-owned gradient synchronization,
not an ordinary DDP wrapper. No double reduction. An accurate source port does not
establish source-sized throughput or reproduce a published score.

## Chosen execution and numerical rules

- Opt-in `slowrun.distributed` package and CLI; ordinary Trainer/defaults stay
  single-device. Explicit process-group context uses Gloo/CPU or NCCL/one CUDA
  device per rank; reject partial/mismatched launch configuration. Teardown owned
  groups in finally without a failure-path barrier. Borrowed groups remain owned
  by callers. Timeout bounds collective waits; hard rank death is fail-stop.
- Match source same seed on every rank, broadcast rank-zero initial parameters
  and buffers, and validate common model/training/optimizer layout first. Source
  CUDA parameter policy keeps embeddings BF16 and other weights FP32 with BF16
  autocast; CPU stores FP32. Tied CUDA embeddings need separate validation and
  initially reject. Source Muon polar arithmetic remains BF16 even on CPU.
- `source` numerics preserves the source kernels' batched equations, scalar
  conversion/rounding, momentum/state dtypes, five polar coefficients, aggregate
  variance, norm scaling, aspect-ratio LR and cautious decay. `fp32_reference`
  is a separately labeled CPU-only diagnostic that replaces BF16 polar/scalar
  arithmetic with FP32. Never call it source BF16 parity.
- Adam parameters smaller than1024 elements or whose first dimension is not
  world-divisible use all-reduce. Others reduce-scatter contiguous first-axis
  shards, keep local Adam moments/counters, update locally and all-gather weights.
  Muon groups homogeneous matrices, pads matrix count to a rank multiple,
  reduce-scatters whole matrices, updates rank-owned momentum/variance and weights,
  then all-gathers weights. Queue reductions before computing/gathering updates.
  NCCL uses source AVG; Gloo uses SUM then division by world size, with that
  backend numerical difference explicit. No sparse masks or row equilibration.
- Agree global gradient presence first. Missing local gradients contribute zero;
  globally unused parameters keep weights/state/counters unchanged. This guards
  a source assumption about matching local activity and prevents mismatched
  collective order. Finite-gradient agreement precedes updates on all ranks.
  Nonfinite values stop every rank, without local optimizer overflow/skip drift.
  No FP16 GradScaler; FP16 is unsupported. No atomic rollback after communication
  or optimizer failure; mark trainer failed and prohibit continuation.
- Default `source_rank_mean` averages local microbatch means, divides by the
  actual accumulation count, then averages ranks, matching source accumulation.
  It is not global valid-token normalization when counts differ. Every source-mode
  microbatch must have valid targets. Explicit `global_valid_tokens` weights
  summed target losses by world_size/global_valid_count before the optimizer's
  rank average. It supports zero-target ranks, rejects global zero targets, and
  is a deliberate extension. Log both counts and actual presentations.
- Objectives execute through original/compiled model methods without DDP:
  CE forward, Torch MTP forward_features/head, and existing optional FP8 MTP
  (CUDA/Hopper only, with its existing contract). Same exact gradient reduction
  covers all methods and unique tied/recurrent parameters. CUDA/compile/FA3/FP8
  implementation paths remain unverified until hardware evidence exists.
- Source meta applies only at its configured cadence and accumulation one:
  each rank splits its batch in half, backward0.5 support loss, normalize all
  selected local plastic gradients together, adapt by eta, backward0.5 query loss,
  restore parameters, then perform the one sharded outer optimizer step.
  Source scope MLP/all Muon matrices and constant/LR-scaled eta are explicit.
  Restore all plastic snapshots rather than only owner arithmetic undo: nonowners
  would be overwritten by all-gather, and exact snapshot restoration is safer on
  errors. A reference must simulate rank-local adaptation, not a different
  single-global-batch support/query split. Meta with accumulation>1 bypasses as
  source does; reject meta with global-valid normalization initially.
- Port source's infinite packed loader permutation and epoch carry, including
  cumulative batch permutations when document shuffling is off. Full global
  sequence batches drop unused rows; accumulation can cross epoch boundaries.
  `round(consumed_global_tokens_per_epoch * epochs / total_batch_tokens)` defines
  the schedule horizon; ending by loader epoch can require one final accumulation
  group beyond that estimate, as upstream. Explicit max_steps is an early stop,
  not a redefined schedule. Finite epoch iterables use a separately documented
  extension: actual tails divided by actual count, common update count required.
- Source round-based warmup/warmdown, momentum ramp, WD step boundaries and late
  cosine LR cycles; source EMA cadence is zero-based (step0 then everyN).
  Correct EMA using the actual recorded update count rather than inferring it
  from a floor division. Same-dtype EMA buffers; recency-weighted late snapshots
  once per completed epoch. No soup, TTT, distillation, MIR, entropy, sharpness,
  sparse weights, custom optimizers, transforms or attention-window policies yet.
- Aggregate evaluation nats/valid targets/byte-weighted nats/bytes, never means of
  rank means. Rank-zero model checkpoint plus every optimizer shard, world/rank/
  layout identities, manifest checksums and synchronized write outcomes. A shard
  from a different rank/world/layout rejects before load. This is not complete
  deterministic resume: loader/RNG/schedule/averaging state remains separate.
- Collective phase agreement for preparation, forward/backward, serialization
  and evaluation errors; preserve failure records and always tear down. Do not
  use CPU success to certify fault tolerance after arbitrary process death.

## Frozen tests and bounded CPU diagnostic

Independent tests extract only named AST definitions from the pinned script,
strip compile decorators, and execute kernels/loader in a minimal namespace.
Source kernels match CPU outputs/states bitwise for three warm updates, tall/wide
matrices, inactive/padded slots and Adam moments/decay. Never execute module setup.
Two-rank CPU/Gloo tests compare every rank and a single-process reference at
FP32 rtol1e-4/atol1e-5. Check weights and optimizer state across warm updates,
sharded/replicated Adam, Muon padding/ownership and global/local missing gradients.
Exercise CE, both Torch MTP alignments, ties, recurrence, unequal valid counts,
zero-target ranks, accumulation tails, source meta and accumulation bypass,
source loader order, scheduling/EMA cadence, evaluation totals, shard persistence,
rank errors/nonfinite stops/teardown, unsupported configs and default regressions.

Saved learning: freeze complete resolved plan before launch at a clean functional
revision. Authored ASCII byte-token corpus/splits from the existing diagnostic,
V256/T16/width32/depth2/heads4, model seed42 on every rank, one CPU thread per rank,
source packed stream with document shuffling and fixed live evaluation. Six epochs,
B2/rank, world2, global128 input tokens/update, accumulation2;18 nominal updates.
Match the serial reference to the same rank/microbatch sequence and normalization,
not a different packing or per-offset MTP boundary. Plain CE, fp32_reference
numerics, existing diagnostic LR/schedule values, no meta/other policies.
Per workflow180 seconds including spawn/setup/training/evaluation/checkpoint/audit;
process-group timeout30 seconds. Initial plan preparation and final publication
separately timed. Both executions must be finite, complete the full source epoch
termination rule, reduce clean training CE, preserve rank agreement and match
reference within frozen tolerance. Publish all CE/BPB/counts/times and hashes;
no speed/gain criterion and no report-based selection. No tolerance/grid changes
after results. Full existing offline regression suite also required.

## Eight-H100 gate remains required

Prepare a separate hardware protocol template covering one8xH100 node, NCCL,
source BF16 policy, source tiny_current spec, canonical100M FineWeb train/10M
validation split, total524288 tokens/update, full source horizon and schedules,
FA3/FP8 contracts, cold compilation/warmup, synchronized train/eval/total timing,
per-rank peak allocated/reserved memory, CE/BPB, gradient/parameter/state checks
and source differences. Hardware, cache identities, exact revisions, complete
resolved configs, seed list and authorized resource ceilings must be filled and
immutably published before any such run. No GPU resources are available locally;
this is not a frozen executable campaign and no GPU run is authorized here.
Keep #3's GPU criterion and issue state open; #18 remains blocked on that evidence.
