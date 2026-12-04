# Reproducible portable studies

`slowrun.studies` freezes the inputs and decisions for a finite single-device
experiment, then delegates all learning to the existing `Trainer`. It records
what actually ran, keeps candidate selection separate from report data, and
retains partial evidence when execution fails. This implements the portable
recording scope of [issue #2](https://github.com/ThePyProgrammer/slowrun/issues/2).

## Run the offline example

From a Git checkout with `slowrun` installed in editable mode:

```sh
python -m slowrun.studies --output runs/baseline_plan
```

This writes a frozen `protocol.json` without allocating a model, training,
downloading data, or contacting a service. The checked-in example uses authored
ASCII sentences and a fixed 256-entry byte tokenizer. Its model is a small CPU
GPT; its purpose is to demonstrate learning and recording, not FineWeb quality.

To explicitly run the short CPU diagnostic, use a fresh output directory:

```sh
python -m slowrun.studies --output runs/baseline_diagnostic --run
python -m slowrun.studies --output runs/calibrated_diagnostic --run --select-on-calibration
```

`python examples/study_baseline.py` exposes the same options. Existing protocol
files and run directories are never overwritten. The example freezes its plan
before constructing the model and checks a 60-second wall budget by default.

The default candidate is fixed to final live weights. The second command chooses
among final live, EMA and recency-weighted parameters using the independent
calibration split. Only the selected candidate is then scored on the report
split. Repeatedly choosing protocols based on report results would still be
selection on that data; the API cannot prevent decisions made outside the run.

## Define another study

The public objects are `StudyData`, `StudyProtocol`, and `run_study`:

```python
from slowrun.studies import StudyData, StudyProtocol, run_study

# Existing tensors/cache files and normal library specs are supplied explicitly.
train = StudyData(
    train_cache,
    corpus_id="corpus-and-revision",
    dataset_revision=dataset_revision,
    tokenizer_sha256=tokenizer_sha256,
    start_token=train_offset,
)
report = StudyData(
    report_cache,
    corpus_id="corpus-and-revision",
    dataset_revision=dataset_revision,
    tokenizer_sha256=tokenizer_sha256,
    start_token=report_offset,
)
datasets = {"train": train, "report": report}
protocol = StudyProtocol.create(
    model=model_spec,
    training=training_spec,
    data=data_spec,
    runtime=runtime_spec,
    datasets=datasets,
    byte_counts=byte_counts,
    repository=repository,
    source_commit=recipe.source["commit"],
    seed=42,
    claim="portable_study",
    max_wall_seconds=600,
    candidates=("live", ),
    fixed_candidate="live",
    decision_rule="Report the fixed baseline; no claim of improvement.",
)
frozen_path = protocol.freeze("runs/my_plan/protocol.json")
result = run_study(
    frozen_path,
    datasets,
    byte_counts,
    "runs/my_plan/run",
    repository=repository,
)
```

The variables in this example are supplied by the caller; it is an API outline,
not an automatic FineWeb preparation script. `data_spec.train_tokens` and
`data_spec.val_tokens` must equal the train/report cache lengths. Dataset payloads
use the existing document format: flat integer `tokens`, increasing `doc_starts`
beginning at zero, and optional loader metadata. Loaders are recreated per run
and preserve their existing deterministic epoch/shuffle behavior.

`start_token` identifies the beginning of the contiguous range in the named
versioned corpus, including when a split was saved in its own file. Train,
calibration and report ranges cannot overlap. Exact identical token streams are
also rejected. These checks rely on truthful provenance and cannot detect all
near-duplicates or semantic overlap between different documents.

For calibrated selection, supply a third `calibration` dataset and set
`selection="calibration_min_ce"`. Calibration comes from training resources;
reserve it before optimization, record its source range, and account for the
reduced optimization corpus. No automatic split is taken from final report data.

## Frozen protocol contract

The version 1 schema is validated by
[`StudyProtocol.validate`](../src/slowrun/studies/protocol.py). It includes:

| Field group | Recorded decisions |
| --- | --- |
| Provenance | Full package/source Git commits and a hash of tracked changes and nonignored untracked files |
| Data | Corpus/revision, tokenizer hash, contiguous source range, actual token/document/cache hashes, and original file hash when supplied |
| Model and training | Complete built-in architecture, optimizer, objective, schedule, accumulation, recurrence and average specs |
| Runtime | Explicit device/precision, attention backend, Python/PyTorch/platform, CPU thread count, parameter dtype and world size |
| Evaluation | Standard clean next-token evaluator, tokenizer byte-table identity, candidate set and fixed/calibration selection |
| Budget and decisions | Wall limit, optional update cap, stop rules, reference tolerances and a written decision rule |

The imported package must resolve to this checkout's `src/slowrun` directory;
recording the Git revision of an unrelated checkout is rejected. This runner
therefore requires an editable checkout rather than a separately installed wheel.

Canonical JSON yields the protocol SHA-256. Loading verifies the frozen envelope;
execution additionally compares actual source, hardware, datasets and byte-table
identities. Mutating a dictionary returned by `to_dict()` does not change the
frozen object. A changed experiment needs a new protocol file. Store protocols
and outputs in ignored `runs/` or outside the checkout so writing artifacts does
not itself change the source identity.

This version accepts built-in model specs, finite document loaders and the
existing CE/MTP objectives. It does not infer hyperparameters, accept unresolved
`auto` devices/precision, or certify Tiny Track/distributed claims. A multi-rank
environment is rejected. GPU/backend execution still needs hardware validation.

## Accounting and artifacts

The existing training loop is reused. An optional observational
`Trainer(batch_observer=...)` hook runs before each actual objective invocation,
including meta-gradient support/query parts. It does not change gradients or
updates when unused; observers must not mutate supplied tensors.
With input corruption enabled, the observer sees prepared noisy inputs and the
original clean targets/metadata. Each original microbatch is transformed once
before support/query slicing. The frozen training config records the policy and
base seed; per-update rows record rank/epoch/step/stream seeds and counts of
eligible, selected and actually changed inputs. `result.json` sums those counts.
Selection can replace a token by itself, so selected and changed counts differ.
Corruption's CPU generation and device transfers are included in update timing.
Validation and initial/final/report next-token scoring remain clean.

With enabled `DataSpec.r2l`, the result also includes
`training_data_accounting`: raw unique source tokens, per-epoch planned global
packing/tail counts and actual per-rank yielded natural/control/padding inputs
and valid natural targets. Yielded batches may include work from an unsuccessful
update; this ledger does not certify optimizer completion. Study checkpoints
retain the direction mapping/data spec in metadata. Evaluation stays unmarked
and forward. The [R2L example](../examples/r2l_study.py) freezes baseline and
enabled CE/document-MTP protocols before any opt-in readiness run; changed
packing/markers/update horizons preclude a causal efficacy comparison by itself.

Independent `DataSpec.fim` uses the same frozen policy, checkpoint mapping and
loader-accounting interfaces. It packs complete document-local fragments so a
middle prediction retains its prefix/suffix context. Roles count natural,
inserted-control and padding presentations separately. The
[standalone FIM example](../examples/fim_study.py) freezes off/pure-PSM/pure-SPM/
mixed-FIM50 CE protocols before any selected readiness run. No combined R2L/FIM
policy is enabled implicitly, and ordinary forward evaluation remains unchanged.

Optional `ObjectiveSpec.mir` records both clean and masked training branches.
Original loader input presentations and valid targets are counted once; actual
forward/recurrent/backprop visits include both passes. The MIR summary names
clean and masked target predictions separately; the older
`auxiliary_target_predictions` field continues to count MTP offset terms.
Per-update MIR records include both raw losses, the unnormalized composed loss,
sampled per-row rates, seeds, realized masking and synchronized forward+loss
durations. These timers exclude backward; whole-step/fit timers include it.

`StudyProtocol.create(curve_every_epochs=1, ...)` freezes an opt-in curve schedule.
The runner saves initial and per-epoch live clean-training/calibration CE in
`learning_curves.json` and the result, never repeatedly scoring report data.
Calibration is required, all curve work is timed inside the wall budget, and
per-epoch curve time is included in fit time. `Trainer.fit(epoch_observer=...)`
provides the optional callback; observers must preserve model/loader state.
Checkpoint selection remains the predeclared policy. Curves describe measured
learning/overfitting trends, not a guarantee that overfitting or gains occur.

| Artifact | Contents |
| --- | --- |
| `config.json` | Frozen protocol and hash |
| `history.jsonl` | Completed update records written as execution proceeds |
| `history.json` | The same completed records as an array |
| `result.json` | Completion/failure status, counts, timings, separate training/report metrics, selection and checkpoint identities |
| Named `.pt` files | Candidate parameters or individual probability-mixture members |
| `artifacts.json` | Hashes of saved files and measured final serialization/hashing duration |

Counts distinguish cache token positions from repeated input presentations,
valid next-token targets, supplied microbatches, actual objective calls, recurrent
forward/backprop token visits, and valid auxiliary MTP target predictions.
Ignored/document-transition targets and partial accumulation groups remain
visible. These counts describe the supported execution, not an analytical FLOP
or throughput estimate. A failed in-flight operation may consume work not present
in the completed-update ledger; the failure record states that limitation.

Training objective loss remains in update history. Initial/final training
diagnostics and report metrics always use next-token CE in **nats/token**, with
**BPB** separately labeled. A parameter average is saved as an average of weights;
a frozen soup candidate is saved as a probability mixture with all member files
and coefficients. Their operations are explicitly different in `result.json`.

The wall timer includes preflight verification, setup, initial diagnostic,
training, candidate selection, scoring and checkpoint saving. It excludes data
preparation supplied before this API and final record serialization/hashing;
these exclusions are explicit. Data-preparation duration is unknown rather than
invented as zero. Teacher/entropy-scoring costs are zero because those methods
are unsupported in this runner. End-to-end comparisons must add preparation and
other external work separately.

Timing uses GPU synchronization when relevant, but only CPU execution has been
validated here. With compilation enabled, lazy compilation is included in the
first update; a separately isolated compilation duration is not claimed. GPU
memory fields use bytes and are `null` for CPU.

## Completion and failure states

`complete` requires the full planned schedule and every optimizer update to be
applied, followed by successful selection and scoring within the checked budget.
An update cap that ends early is `incomplete`; it does not redefine warmdown or
recurrence schedules and does not consume report data. Skipped optimizer updates
also prevent a complete claim.

An exception or nonfinite objective/evaluation leaves `failed` evidence;
interruption leaves `interrupted`; an exceeded wall budget leaves
`budget_exceeded`. Exceptions are re-raised after available records are saved.
Preflight identity rejection happens before model construction and does not
create a successful run directory.

Budget checks occur at work boundaries. An individual Torch operation or
evaluation batch sequence cannot be interrupted by this mechanism, so the wall
limit is not a certified hard execution bound. Exceeding it is recorded as a
failure to meet the budget, even if some training completed. Neither a CPU
learning diagnostic nor a successful artifact write establishes a Tiny Track
result. See the [testing guide](tiny_track_testing.md) for source reproduction
and GPU requirements.
