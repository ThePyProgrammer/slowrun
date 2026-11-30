# Study protocol implementation validation

Validated implementation revision:
`4924319b1cdec9c85125acd42410c1248858d8da`.
The working tree was clean for the saved diagnostic and replay. These notes and
the [machine-readable summary](study_protocols_summary.json) are documentation
added after those measurements; they do not change the measured implementation.

## Explain it to me like I'm 10 before and after

The notebook could already train a model and save results. The new API writes
down the recipe before training, checks that the ingredients have not changed,
and records whether the whole experiment finished. The model still predicts the
next text token, which is a word piece or, in this example, an ASCII byte.

| Event | Before | After |
| --- | --- | --- |
| 1 Prepare an experiment | Notebook creates an ordinary configuration dictionary | **Freeze and verify a versioned protocol hash** before constructing a model |
| 2 Train | Generic Trainer runs; notebook subclass adds timing | Same Trainer loop with **an optional read-only accounting hook** for actual objective calls |
| 3 Select final weights | Notebook chooses minimum CE on reported validation | **Fix the candidate in advance or select on independent calibration data**, then score report data |
| 4 Stop | A caller must interpret `max_steps` against the planned horizon | **Explicit complete, incomplete, failed, interrupted and budget-exceeded states** |
| 5 Preserve evidence | Notebook saves separate config/history/result/checkpoints | Reusable **records, checkpoint hashes, mixture operation metadata and an artifact manifest** |

These are observed implementation behaviors and tests. They do not predict which
future architecture change will improve language modeling.

## Code changes

- `src/slowrun/studies/protocol.py` implements the canonical version 1 schema,
  immutable snapshots, exclusive freeze files, overlap checks, code/data/runtime
  identities, imported-checkout provenance binding, and candidate/budget/metric validation.
- `src/slowrun/studies/data.py` binds declared source ranges to actual document
  cache tensors and optional original cache-file hashes.
- `src/slowrun/studies/runner.py` delegates learning to `Trainer.fit`, records
  actual objective/update work and failures, evaluates only the selected final
  candidate on report data, and preserves parameter-average versus probability-
  mixture provenance.
- `Trainer.__init__` and its inner `backward` helper accept an optional
  `batch_observer`. The no-observer path keeps its existing computation. The
  observer sees actual support/query partitions instead of estimating them from
  the original batch.
- `python -m slowrun.studies` and `examples/study_baseline.py` expose the offline
  dry run and opt-in authored-text learning diagnostic. The
  [usage guide](../reproducible_studies.md) describes the public contracts.

## Validation and completion evidence

The complete offline suite passed **73 tests in 29.760 seconds**:

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

This includes the existing source-architecture parity, optimizer, batching,
evaluation, adapter, checkpoint and mixture tests. Initial sandboxed attempts
failed with Windows temporary-directory `PermissionError`s; the successful full
suite ran outside that sandbox. No production code was changed to bypass those
environment permissions.

| Issue criterion | Supporting evidence |
| --- | --- |
| Review current behavior and specify the new policy | Usage guide, schema validation, explicit timer/selection contracts and the before/after table |
| Check in a schema and offline dry-run example; lossless round-trip | `ProtocolTests.test_round_trip_and_immutable_snapshot`; CLI dry run created a frozen protocol and no run directory |
| Reject altered identities, bad global batch, unfrozen execution, budget violations and false complete status | Protocol rejection tests, wall-budget/failure-record tests and `test_early_stop_cannot_be_reported_as_full_schedule` |
| Exact accounting across masking, repeated epochs and an accumulation tail | Independent three-row fixture: 15 cached positions, 24 input presentations, 20 valid targets, six microbatches and four updates over two epochs; recurrent forward/backprop visits are 48/24 |
| Separate CE reporting from MTP and preserve candidate provenance | Five auxiliary target terms counted in the MTP fixture; report CE matches direct independent cross-entropy; calibration scores report data once; parameter-average and probability-mixture tests preserve distinct operations |
| Demonstrate and save a text-learning diagnostic | Complete clean-revision baseline and numerical replay described below; configs, histories, metrics and checkpoint/artifact hashes retained locally |
| Run meaningful regression tests and preserve defaults | All 73 tests; observer/no-observer accumulated meta-gradient updates match exactly |
| Record completion on GitHub | Issue #2 contains the criterion mapping, required completion field notes, saved checklist and review/merge state |

## Saved baseline and replay

The no-training example was executed first:

```text
.venv/Scripts/python.exe -m slowrun.studies --output runs/issue_002_dry_run_4924319
```

Two separate processes then used the same fixed protocol and seed:

```text
.venv/Scripts/python.exe -m slowrun.studies --output runs/issue_002_baseline_4924319 --run
.venv/Scripts/python.exe -m slowrun.studies --output runs/issue_002_replay_4924319 --run
```

| Measurement | Baseline | Replay |
| --- | --- | --- |
| Completion | Complete | Complete |
| Planned/applied updates | 36/36 | 36/36 |
| Input token presentations | 2304 | 2304 |
| Valid training targets | 2210 | 2210 |
| Initial training CE, nats/token | 5.546032334407816 | 5.546032334407816 |
| Final training CE, nats/token | 0.30433508244956414 | 0.30433508244956414 |
| Report CE, nats/token | 0.5017127758119164 | 0.5017127758119164 |
| Report BPB | 0.7238185336144881 | 0.7238185336144881 |
| Scored report tokens/bytes | 123/123 | 123/123 |
| Wall through scoring, seconds | 2.44004729995504 | 1.81004019966349 |

The candidate was fixed to final live weights before report scoring. The
training diagnostic scored 369 targets; actual training target counts vary with
the declared document shuffle and packing. MTP was disabled for these saved
baselines; its accounting and CE separation were checked independently in tests.

Both runs used protocol SHA-256:

```text
a177f430c4e14be9df993d3498de8d8c87b53d95524a9919a1ae27cf76cbcd4f
```

Their live checkpoint bytes had the same SHA-256:

```text
4c71ac8948d6fccf7aeb0d8b9e3d6d1413f0bcff296cbd625fb33fe7ae629226
```

Every artifact-manifest entry was recomputed and verified after each run. The
summary retains the separate artifact-manifest hashes; timing differences make
the complete run records differ even though numerical results and checkpoint
bytes match.

The full records and `.pt` checkpoints are **local-only**, under the ignored
`runs/issue_002_baseline_4924319/run` and
`runs/issue_002_replay_4924319/run` directories. They are not public download URLs
and should be copied to durable storage before the workspace is discarded.

## Follow-ups and remaining limits

The larger [roadmap #1](https://github.com/ThePyProgrammer/slowrun/issues/1)
remains open. [Issue #3](https://github.com/ThePyProgrammer/slowrun/issues/3)
owns distributed execution and H100 baseline evidence;
[issue #18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns the bounded
paired Tiny campaign. Feature implementations remain in their existing issues.

No FineWeb preprocessing, GPU, FA3, fused FP8, distributed execution, hard timing
bound or leaderboard improvement was validated here. The saved text example is a
small learning diagnostic, and its training-loss decrease is not an independent
generalization result. The old notebook's exploratory selection behavior is
unchanged; the reusable recorded runner enforces its own stricter contract.

Data preparation precedes the runner and is not timed by it. Lazy compilation is
not separately isolated. Budget checks occur at work boundaries, and failed
in-flight work may not appear in completed-update counts. Source-range checks
cannot establish the truth of supplied provenance or exclude all semantic data
duplicates. The protocol guide makes these limits explicit.
