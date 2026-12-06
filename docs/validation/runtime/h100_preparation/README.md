# H100 run preparation

This work prepares [the eight-H100 baseline in #37](https://github.com/ThePyProgrammer/slowrun/issues/37)
and [candidate comparisons in #18](https://github.com/ThePyProgrammer/slowrun/issues/18).
The measured work here uses CPU and data preparation. The
[hardware protocol template](../distributed_runner/h100_template.json) still needs
the actual node, CUDA software and backend versions, authorized resource
ceilings, GPU tolerances and timing boundaries before any live measurement.

## Pinned-source preflight

```sh
python -m slowrun.distributed prepare-preflight --output runs/source_preflight
python -m slowrun.distributed run-preflight --plan runs/source_preflight/preflight.json
```

The frozen plan binds the original source hash, code revision, runtime, tensor
shapes, seed, schedule position, step ceiling and tolerances. It extracts only
the pinned source definitions and never imports the archived training entry
point. A seeded shifted-token stream feeds both source and composable models.
The comparison checks a first-row prediction slice, full-batch loss, every
mapped gradient, updated weights, optimizer moments and counters. It checks
final model replicas using a raw tensor digest. Evaluation of the optimizer
uses the same independently checked source gradients for both update routines,
so the result isolates optimizer arithmetic from rounding in the separate
backward passes. CPU uses a synchronous Gloo SUM/divide adapter for the
source optimizer and the real sharded Gloo path for the composable optimizer.

For a preregistered CUDA check, freeze the plan on the actual node using
`--device cuda`, `--world-size`, explicit `--rtol` and `--atol`, and the
authorized batch, update and wall ceilings. Use `--full-size` for source
dimensions and select FA3, FP8 MTP and compilation explicitly. Run the plan
via `python -m torch.distributed.run` with the world size frozen in the plan.
Begin with the separately budgeted backend checks before combining paths.
The source uses a transposed readout and packed scalar parameters. The
preflight aligns coordinates and the library's dtypes, including its FP32
readout, and disables dropout. When FP8 is selected both paths use the pinned
kernel. A passing preflight establishes the tested interface and optimizer
parity at those settings. Original dtype, initialization, grouping, meta
adaptation, full-schedule performance and end-to-end trajectory remain distinct
questions. The first step's wall time includes any lazy compilation.

The initial CPU debugging attempts exposed two differences. The first mapping
treated indexed skip-weight views as optimizer parameters. The second run
compared independent optimizer trajectories and recorded a maximum weight
delta of 0.020607948 in the first block's MLP gate. The harness now maps the
whole skip vector and compares independently checked gradients before supplying
identical values to the two optimizers. The full CPU suite passed 224 tests
in 171.570 seconds before the follow-up ceiling check was added. Its log is
local-only at `runs/h100-preparation-full-suite.log`.

## FineWeb inputs staged locally

The public [FineWeb dataset revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc)
is `9bb295ddab0e05d785b879661af7260fed5140fc`. The CPU preparation traversed
sample-10BT in source order, reserved the 10M validation prefix, and collected
100M training tokens. Both GPT-2 assets passed their pinned digest checks.
The cache verifier checked the file identities, document BOS markers and range
of token IDs. At batch 32 per rank, context 2048, eight ranks and accumulation
one, there are 190 complete training microbatches per epoch and 19 evaluation
microbatches. The 15-epoch source recipe yields 2,850 scheduled updates.

| Local artifact | SHA-256 |
| --- | --- |
| Portable train cache | `6eb61a6a5d5991cec63ee6ff08aef5165402a65eefe25a7559956884dd2a4d87` |
| Portable report cache | `6a5c9aa4c511c7e60cfa4f520689747f642037da00e491ed9c215a272f712925` |
| GPT-2 byte lookup tensor file | `3acf9da3a0552223d8a77a135448d9436c8367664c213dc6ee3e940ec4c9e186` |

`runs/h100_inputs_v1/verified/fineweb_inputs.json` holds the cache, tensor and
tokenizer identities. The source-format export's file hashes differ from the
[archived preparer's published hashes](https://github.com/qlabs-eng/slowrun/blob/ee822184ef48d5dc7390f717fe61ae4df32f0526/prepare_data.py).
The observed and expected hashes are retained locally in
`runs/h100_inputs_v1/source_hash_comparison.json`. The cause of the difference
is unresolved. For the paired runner check in #37, freeze the portable cache
identities and pass the same train and report files to both programs. The
pinned source takes them through `--input_bin` and `--input_val_bin`. Matching
these inputs establishes a fair runner comparison. Reproducing the historical
input archive remains a separate claim.

A CPU spot check used the source loader and `SourcePackedStream` on those same
files at rank zero of eight, with batch 32 and context 2048. The token and
target tensor digests matched for the first and last microbatch of each split,
across streams of 190 training and 19 evaluation microbatches. The check took
8.721 seconds and ran no model updates. Its results are local-only at
`runs/h100_inputs_v1/paired_loader_comparison.json`.

The candidate screening proposal holds out the last 5M training tokens at a
document boundary. The resulting train and calibration sizes are 94,999,663 and
5,000,337 tokens. Confirmation uses the full 100M training cache and the same
untouched 10M report cache. The proposal uses only the original corpus and
changes the screening training split explicitly. The staged inputs are
local-only at `runs/h100_inputs_v1/screening_v1/campaign_inputs.json`. Transfer
the files by digest and regenerate path-bearing records on the target node.
The local `runs/h100_inputs_v1/campaign_request.draft.json` combines both
requests with the source-sized recipe. Its unresolved seeds, screening update
count, step reserve and wall budgets still require registration.

## Transfer the inputs and prepare the baseline request

```sh
python -m slowrun.distributed stage-h100-inputs \
    --inputs VERIFIED/fineweb_inputs.json --tokenizer-assets GPT2_ASSETS \
    --screening-inputs SCREENING/campaign_inputs.json --output runs/h100-transfer
python -m slowrun.distributed verify-h100-inputs \
    --bundle runs/h100-transfer --sha256 BUNDLE_SHA256 --request-output runs/baseline.draft.json
```

Staging prints the digest to retain outside the bundle. Transfer the directory
and pass that digest to `verify-h100-inputs` at its new location. The files use
relative paths in `bundle.json`. Verification checks each file and resolves
paths for the receiving host. The optional screening data can be resolved
with `--screening-output`. On the pinned source entry point, set
`TIKTOKEN_CACHE_DIR` to the bundle's `tiktoken_cache` directory. It contains the
pinned GPT-2 assets in the format expected by tiktoken. The same transferred
`fineweb/train.pt` and `fineweb/report.pt` can be passed to the pinned source.

The baseline draft uses one eight-rank node, batch 32 per rank, context 2048,
15 epochs, and fixed live weights for evaluation on the report split. The
observed packing yields 2,850 updates. The draft leaves the process wall
ceiling and collective timeout unset. Resolve them and confirm the seed,
backend, precision, and compile settings in the published hardware protocol.
Record the node and allocation, driver, CUDA, NCCL, Torch, Triton and FA3
identities there before freezing a plan. Retain the scheduler job record and
the environment specification used on the assigned node.

## Supervise the #37 attempts

```sh
python -m slowrun.distributed prepare --request runs/baseline.request.json --output runs/baseline
python -m slowrun.distributed launch --plan runs/baseline/plan.json --attempt runs/baseline/attempts/01
```

For a frozen preflight, pass its `preflight.json` to the same `launch` command
with `--preflight` and a fresh attempt directory. `launch` checks the frozen
code and runtime identities, rehashes the baseline inputs and prints the
exact argument vector and rank variables for each worker. Once the protocol
and resource ceilings are approved, add `--start` on the assigned node. The
supervisor starts one child per rank with a fresh file rendezvous on the node
and enforces the process deadline from before spawn. CUDA workers still use
NCCL for the collectives. The supervisor retains `workerN.log` from startup
and a `launcher.json` receipt with per-rank exit codes and artifact checksums.
On Linux a timeout or a scheduler `SIGTERM` stops each remaining worker's
process group. A handled `SIGTERM` leaves an interrupted receipt. Keep
the scheduler's allocation time limit as well to cover the launcher itself,
cleanup, artifact verification and jobs interrupted before a receipt is saved.
Use a new attempt directory after a failure and retain the earlier directory.

## Campaign entry points

1. Provide `prepare-campaign --request REQUEST.json --output CAMPAIGN.json` the
   `screen_request` and `report_request` resolved distributed requests. They use
   the same model, training and runtime choices, with the staged data fields for
   each role. Declare `screen_seed`, three distinct `report_seeds`,
   `screen_updates`, `report_updates`, `protected_token_ids` and
   `training_budget` with `seconds` and `step_reserve_seconds`. An executable
   target configuration also declares the authorized total campaign seconds and
   the separate per-run `max_wall_seconds` in the distributed requests. CUDA
   campaign plans use eight ranks and a 900-second training-only cap.
2. Run only the listed screening cells first. For each cell, use
   `prepare-campaign-cell --campaign CAMPAIGN.json --cell CELL --output RESULTS/CELL`
   on the actual node. Dispatch its plan with
   `launch-campaign-cell --campaign CAMPAIGN.json --cell CELL --results RESULTS --attempt ATTEMPT --scheduler-wall WALL.json`.
   This previews the launch and budget by default. Add `--start` after approval
   to create `RESULTS/CELL/attempts/ATTEMPT`. Use the same `RESULTS` root for
   screening and reporting. The aggregator accepts exactly one complete attempt
   per cell and retains incomplete attempts.
   CUDA cells require eight H100 devices. Selection and reporting check the
   frozen hardware fingerprints, including device UUIDs when Torch exposes them.
   Preparing and dispatching confirmation cells rechecks the frozen scores and
   artifact inventories. Selection and final reporting verify the full
   checkpoint payloads.
3. Use `select-campaign --campaign CAMPAIGN.json --results RESULTS --output SELECTION.json`.
   Selection requires the full screening grid and compares each candidate with
   its matched CE or MTP control. It selects the lowest negative calibration CE
   delta per family, with the variant name breaking a tie.
4. Prepare the selected report cells with `--selection SELECTION.json` and
   `--screening-results RESULTS`. Report uses the held-out report tokens,
   three paired seeds, and both equal-update and training-time modes. Use
   `report-campaign` with the frozen campaign and selection plus the screening
   and report result roots. It aggregates individual results, attempt wall time
   available from rank logs, and the empirical paired 95% t intervals. Promotion
   requires the upper endpoint below zero in both comparison modes.

The training-clock mode includes lazy compilation, source packing during
training and synchronized update work. Setup, final evaluation and checkpoint
writing retain separate timers and consume the whole-process budget. When any
rank has less than the frozen step reserve, all ranks stop before the next
update. A run with zero updates or an actual cap overrun is a failed attempt.
Freeze the timer policy, reserve, schedule and authorized campaign ceiling
before the live comparison. The campaign launcher reads a snapshot derived
from scheduler job or step records. Give every previous attempt a wall charge,
including failed jobs that never wrote rank JSON. Use `other_wall_seconds`
for separately charged setup, idle allocation time, and verification. Keep
the raw scheduler records alongside the snapshot and avoid double-counting
time already charged to an attempt. Round up to the scheduler's time unit.

```json
{
    "campaign_sha256": "DIGEST_FROM_CAMPAIGN_JSON",
    "attempt_wall_seconds": {"screen-12-base-ce/01": 84},
    "other_wall_seconds": 18
}
```

Start with an empty `attempt_wall_seconds` object. The launcher rejects a
snapshot that omits a prior attempt, drops below already recorded wall time,
or leaves too little authorization for the next frozen process ceiling.
It serializes dispatch in the shared
results directory and records the scheduler snapshot digest in each launch
receipt. If the controller dies while holding `.launch-lock`,
confirm its scheduler step has stopped and reconcile that attempt's charge
before removing the empty lock directory. The scheduler still owns the final
hard ceiling across the allocation.

## Offline launch and transfer evidence

The local transfer contains 844,333,939 bytes across eight files, including
`bundle.json`. Verification matched digest
`fd11fa1c2a007bdb9084422f7fa1dd472cfcbc3c78541054371e37dd4c825bdb`
and produced the baseline and screening request files. GPT-2 loaded from the
bundled cache with file fetching disabled and reported vocabulary size 50,257
and end-of-text ID 50,256. The bundle and generated requests are local-only at
`runs/h100-transfer-v1`, `runs/h100-transfer-v1-baseline.draft.json`, and
`runs/h100-transfer-v1-screening.json`.

The first supervisor attempt used `torchrun` and hit the Windows build's
unavailable libuv rendezvous. The supervisor now launches the ranks directly
using the runner's file rendezvous. The full offline suite passed 230 tests
in 183.852 seconds before the final interruption-handling refinement. All
nine focused tests passed in 33.140 seconds with the final implementation
commit `16d0429`. They cover real two-rank CPU baseline and preflight launches,
timeout and retry, changed bundle bytes, missing scheduler charges, budget
rejection and truncated rank records. Logs are local-only at
`runs/h100-launch-full-suite.log` and `runs/h100-launch-final-focused.log`.
Linux process-group cleanup and the H100 execution paths still require
validation on Linux. No GPU job ran during this work.
