# Source-traced distributed training

`slowrun.distributed` is an explicit multi-process runner. The ordinary `Trainer`
still runs on one device and now rejects a live multi-rank process group to avoid
silently training independent copies. Importing the package starts no processes.

The reference is [Q Labs Slowrun tiny/train.py at ee82218](https://github.com/qlabs-eng/slowrun/blob/ee822184ef48d5dc7390f717fe61ae4df32f0526/tiny/train.py),
preserved and hashed in `scripts/current/` and `scripts/manifest.json`. That commit
was also upstream main when checked on 2026-12-02. This runner ports its optimizer
and training rules into the composable model API. It does not reproduce its
published score or establish its eight-H100 runtime.

## What matches the source

This uses the source's **optimizer-owned synchronization**, with no DDP wrapper:

1. Each rank computes its local accumulated gradients through ordinary model
   methods. CE calls forward; MTP calls forward_features and the shared readout.
2. Small/nondivisible Adam parameters use all-reduce. Large divisible parameters
   reduce-scatter first-axis gradient shards; ranks store local moments/counters.
3. Muon stacks same-shaped matrices, pads their count to a rank multiple and
   reduce-scatters whole matrices. Each rank stores momentum/variance for its chunk.
4. Ranks update their owned weights, then all-gather updated weights. Reductions
   are queued before update/gather work, as in the source. Gradients are not also
   reduced by DDP.

Source mode preserves the original kernels' operation order, BF16 polar iterations
and scalar conversions, state dtypes, five coefficients, aggregate variance,
norm scaling, aspect-ratio LR and cautious decay. Adam preserves its original
epsilon, bias correction and decoupled decay. Readout gradients and optimizer
coordinate views are transposed to match the original `[width, vocab]` source
layout, while the public model keeps `[vocab, width]` weights. Shards record both
shapes; original source checkpoint files are not automatically interchangeable.

The source packed stream preserves cumulative document/sequence permutations,
rank slicing, dropped global sequence tails and accumulation across epoch
boundaries. The schedule horizon is rounded from consumed global positions,
epochs and global input-token batch, as upstream; actual epoch termination can
consume a final accumulation group beyond that estimate. It uses source rounded
warmup/warmdown/WD boundaries, momentum ramp and late cosine cycles.

Source meta-gradient steps use local half-batches only when accumulation is one.
Half-weighted support gradients choose a normalized local plastic direction;
half-weighted query gradients are accumulated at the adapted point. Restore
parameters before the one sharded outer update. Constant/LR-scaled distance is
explicit. With accumulation greater than one, meta bypasses as in the source.

EMA updates at zero-based step0 and every configured interval, using same-dtype
buffers. Correction uses the actual update count. Late epoch snapshots are
averaged with increasing recency weights. Final selection remains fixed live
unless a separately validated study specifies another evaluator.

## Explicit differences and supported scope

| Area | Source | This runner |
| --- | --- | --- |
| CPU transport | NCCL AVG on CUDA | Gloo SUM/divide for CPU references; NCCL retains AVG on CUDA |
| Numerics | BF16 polar even with FP32 matrices | `source` preserves this; CPU-only `fp32_reference` is a named diagnostic alternative |
| Parameter layout | Packed scalar vectors; transposed readout | Separate composable scalars with elementwise-equivalent Adam updates; readout optimizer-coordinate adapter; collective launch grouping can differ |
| Model initialization | Source model on meta, materialized/initialized on GPU | Existing composable builder initialization; initial values/RNG consumption are not certified source-identical. Rank-zero parameters, buffers and post-initialization RNG streams are synchronized, without reseeding after construction |
| CUDA dtype | BF16 embedding, FP32 other parameters, BF16 autocast | Same role policy; tied CUDA embedding/readout rejects pending validation |
| Mean loss | Average local microbatch means, then ranks | Default `source_rank_mean`; explicit `global_valid_tokens` is a different normalization |
| Training log | Last local microbatch loss | Aggregated update-objective mean and global work counts; clean evaluation remains separate |
| Activity/failures | Assumes matching active gradients; no coordinated finite guard | Agree global presence; missing local gradients contribute zero, globally unused weights/state remain unchanged; coordinated phase/finite checks and bounded teardown |
| Meta restoration | Arithmetic undo on owner matrices; others overwritten by gather | Restore every plastic snapshot exactly before update, also on errors |
| EMA correction | Infers final update count with floor division | Uses actual cadence count, including a possible step0 update outside that floor estimate |
| Compilation | Compiled source model and fused update kernels, prewarmed recurrence shapes | CUDA option compiles model forward, custom feature method and update kernels explicitly; no prewarming. Cold compilation is included in measured work; graph boundaries/throughput require hardware validation |
| Evaluation | Clean next-token CE/BPB over source rank partitions | Aggregate loss/target/nats/byte totals over ranks; never average rank CE means |
| Checkpoints | Source model/checkpoint conventions | Rank-zero mixed-dtype model plus every optimizer shard, layout identities and complete-file hash manifest |

The initial runner supports CE, Torch MTP (both alignments), source-style local
meta, recurrence, CPU ties, same-dtype EMA/recency averages, and the first-wave
input-corruption policy where its own contract permits. Existing optional FA3/
Hopper FP8 MTP and CUDA compilation have explicit entry points, but CPU tests do
not validate those hardware paths. Unsupported precision/policies reject:
FP16 scaling, sparse weights, row equilibration, custom optimizers, soup, document
transforms, MIR, distillation, entropy dropout, sharpness and attention schedules.

`source_rank_mean` requires valid targets in every microbatch. It weights a rank
with fewer valid targets equally to another rank, matching source rank averaging.
`global_valid_tokens` instead weights gradients by valid targets across all ranks
and microbatches, supports zero-target ranks and rejects global zero targets.
That extension must be named in the frozen plan; it is not silently substituted.
Finite epoch iterables use another explicit extension: divide accumulation tails
by actual count, and require the same optimizer-step horizon across ranks.

## Running and recording

Prepare all resolved settings, source/code/data/byte identities and numerical/
timing rules before training. The default is a small authored-text CPU diagnostic:

```sh
python -m slowrun.distributed prepare --output runs/distributed_plan
python -m torch.distributed.run --standalone --nproc-per-node=2 -m slowrun.distributed run --plan runs/distributed_plan/plan.json
```

For a local CPU/Gloo launcher using a file rendezvous, including on Windows:

```sh
python examples/distributed_study.py --output runs/distributed_dry
python examples/distributed_study.py --output runs/distributed_diagnostic --run
```

Each output directory is new; existing completed outputs reject overwrite. The
example's 180-second budget includes worker spawn/join and setup/training/
evaluation/checkpoints. Rank timers also record each optimizer step. Initial
plan preparation and final serialization are separate. Limits are checked at
phase boundaries; individual Torch calls are not preempted. These very short
CPU runs are correctness/learning diagnostics, not throughput benchmarks.

`prepare --request request.json` accepts a fully resolved request with existing
cache files, per-split provenance, shared tokenizer provenance and byte counts.
It rejects exact duplicate data and overlapping declared source ranges. Use the
diagnostic plan's `request` schema as a starting point. The optional calibration
split is independent of the report split, and each run scores the split declared
in its plan. CUDA plans must be frozen on the actual node with explicit hardware,
cache identities and authorized ceilings. See the
[H100 protocol template](validation/runtime/distributed_runner/h100_template.json);
it is deliberately incomplete and cannot be used as an executed/frozen campaign.

### Prepare without GPUs

```sh
python -m slowrun.distributed rehearse --output runs/offline_rehearsal
python -m slowrun.distributed rehearse --output runs/offline_rehearsal --run
python -m slowrun.distributed inspect-fineweb --cache /path/to/cache --tokenizer-assets /path/to/gpt2 --output runs/fineweb_inputs --epochs EPOCHS
```

The rehearsal freezes authored-text baseline, IHA and stochastic-depth cells on
two CPU/Gloo ranks. It runs a four-update screen, records a calibration choice,
and scores the chosen variant and its matched baseline with a separate seed on
the report split. Every attempt has a fresh directory with a launcher ledger and
rank logs. Running the same command again reuses completed cells and retries
failed or interrupted cells in fresh directories. The Tiny campaign requires
its own target-hardware protocol and paired seeds.

The FineWeb command reads the existing cache's `manifest.json`, `train.pt` and
`val.pt`, plus local GPT-2 `vocab.bpe` and `encoder.json`. Replace `EPOCHS` with
the chosen source configuration's epoch count. It verifies the pinned revision,
canonical 100M/10M sizes, file hashes, token boundaries and GPT-2 assets, then
writes the byte table, input identities and packed update counts. The nominal
schedule horizon uses rounding. Expected executed updates count a final
accumulation group when required. Use these data fields in a request frozen on
the actual CUDA node.

Use the [H100 preparation guide](validation/runtime/h100_preparation/README.md)
for the pinned-source preflight, the staged FineWeb inputs, and the two-stage
campaign commands.

Library users enter `distributed_session` explicitly, construct an identical model
and `DistributedTrainer` per rank, then call step/fit/evaluate/save_checkpoint on
every rank in the same order. Same seed before model construction is the source
policy. Group owners tear down in finally; borrowed groups outlive nested contexts.
Cooperative local errors are agreed at phase boundaries; a dead process instead
relies on connection failure or the process-group timeout. Failed trainers cannot
continue. Partial optimizer writes are not atomically rolled back.

### Resume a CPU source stream

After `trainer.fit(stream, max_steps=n)` returns at an update boundary, call
`trainer.save_checkpoint(path, stream=stream)` on every rank. In a fresh CPU/Gloo
group with the same world size, construct the same trainer and a fresh
`SourcePackedStream`. Call `trainer.load_checkpoint(path, stream=stream)` and then
`trainer.fit(stream, resume=True)` on every rank. A resumed call's `max_steps`
limits additional updates while schedules continue from the saved global step.
The returned history covers the current call.

The resumable format stores each rank's Torch RNG, source cursor, update horizon,
EMA accumulator, recency snapshots and optimizer shard. It validates the source
token content, packing policy, training configuration and CPU runtime settings.
Use the same CPU environment. The default checkpoint API continues to save and
restore weights and optimizer shards, including CUDA mixed dtypes, and accepts
the existing version-one format. Exact resume is available for CPU source
streams at successful update boundaries. Arbitrary iterators, failed mid-update
attempts and CUDA continuation remain outside that guarantee.

The [versioned validation contracts](validation/runtime/distributed_runner/protocol.md)
and [source-layout addendum](validation/runtime/distributed_runner/protocol_v2.md)
define source-extracted and independent numerical tests and the saved CPU study.
At the user's request on 2026-12-02, [#3](https://github.com/ThePyProgrammer/slowrun/issues/3)
covers implementation and portable reference validation. The original eight-H100
protocol and full-baseline requirement now belongs to the separate open issue
[#37](https://github.com/ThePyProgrammer/slowrun/issues/37). The
[pre-transfer record](https://github.com/ThePyProgrammer/slowrun/issues/3#issuecomment-7356020010)
preserves the original criteria. Campaign #18 depends on both implementation and
hardware evidence; completing #3 does not satisfy #37 or establish GPU validation.
