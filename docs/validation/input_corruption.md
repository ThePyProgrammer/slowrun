# Training-input corruption validation

Validated implementation: `00e6dd9277a440d0b283dc000dff98e21a318f6f`.
Saved diagnostics used a clean checkout at that revision. The subsequent evidence
commit changes documentation only. Parent #1 remains open; issue #6 tracks review
and merge separately from completed component checks.

## Explain it to me like I'm 10: before and after

During practice, the model can receive a slightly damaged sentence while still
being asked for the original next word. This is input corruption. The original
answers and document boundaries stay intact. Tests show the option does what
we specified, and two small text runs learned. They do not show that corruption
improves a NanoGPT benchmark or combines beneficially with multi-token prediction
(MTP, predicting several future offsets).

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure | Clean inputs only | Optional **immutable corruption spec**, default off; declare real vocabulary and protected IDs |
| 2. Prepare | Normalize and move the clean batch | **Clone only inputs; sample isolated noise** keyed by seed/rank/epoch/step/microbatch |
| 3. Protect | Existing labels and metadata | **Exclude special IDs, ignored targets, false loss-mask and negative document-ID positions**; labels/metadata unchanged |
| 4. Learn | CE/MTP uses clean inputs | CE/MTP receives **prepared noisy inputs and original labels**; existing annealing/reduction unchanged |
| 5. Split/replay | Meta support/query split; recurrent passes | **Prepare once before splitting**; slices/recurrent passes reuse those inputs |
| 6. Evaluate/record | Clean next-token evaluation and training counters | Same clean evaluator; **record stream identities and eligible/selected/changed counts** |

## Code changes (TL;DR)

- [`CorruptionSpec`](../../src/slowrun/training/config.py) and optional
  `TrainingSpec.corruption`: validate real contiguous vocabulary, rates, special
  IDs, mask availability, seed and Torch-only objective support before training.
- [`InputCorruption`](../../src/slowrun/training/corruption.py): uniform random
  replacement from non-protected IDs or a declared existing mask token. CPU
  generators use a versioned SHA-256-derived 63-bit seed; global model RNG is
  untouched. Replacements may equal original tokens, so selection and actual
  changes are counted separately. No new mask token or padded head ID is used.
- [`Trainer`](../../src/slowrun/training/trainer.py): transform each original
  microbatch before support/query splitting, expose explicit rank/epoch identity,
  preserve clean labels/metadata and record corruption counts/stream seeds.
- [Protocol codec](../../src/slowrun/studies/protocol.py) and
  [runner](../../src/slowrun/studies/runner.py): round-trip nested config, validate
  vocabulary agreement before allocation, preserve legacy missing-field configs,
  and aggregate noise counts. Model checkpoint format/architecture is unchanged.
- [Example](../../examples/corruption_study.py) freezes six protocols and an
  exclusive hash-bound manifest before optionally running one selected cell.
  [Tests](../../tests/test_corruption.py) and [usage](../building_gpts.md) cover
  independent reference and integration behavior.

Representative actual-code excerpt, abridged with context omitted:

```python
output = dict(batch, tokens=tokens.clone())
generator = torch.Generator(device="cpu").manual_seed(seed)
selected = (torch.rand(tokens.shape, generator=generator, device="cpu", dtype=torch.float32)
            < self.spec.rate) & eligible_cpu
```

The research reference is
[Chen et al., arXiv:2606.16246v1, section 2.1](https://arxiv.org/html/2606.16246v1).
This is an original implementation of the noise primitives, with a deliberately
conservative eligibility rule that protects ignored positions. No paper/repo
code was copied. The paper's offset-conditioned task differs from this library's
existing shared-head MTP; its reported gains are not evidence for this component.

## Validation and completion evidence

The [version-1 contract](input_corruption_protocol.md) and source review were
posted on issue #6 before implementation. No acceptance thresholds changed.
All **95 offline CPU tests passed in 40.755 seconds**, including 7 new methods:

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

| Original criterion | Evidence |
| --- | --- |
| Source/reference investigation before implementation | Version-1 contract and prior issue comment freeze input-only transformation, eligibility, real vocabulary, stateless stream identity, backend policy and diagnostic limits |
| Unchanged labels/metadata; protected/delimiter/padding positions | Hand-built batches in both modes, shared input/target storage, exact eligibility, source inputs untouched and original metadata tensor identities retained |
| Repeatable masks, independent streams, zero-rate parity | Repeat after real clean evaluation/global RNG draws; different rank/epoch/step/stream on large inputs; zero path creates no generator; exact loss, parameter update, gradient and global RNG parity with dropout enabled |
| No padded IDs, invalid declarations, realized rates | Special-ID exclusion, real-vocab agreement, invalid rate/seed/mask/type/backend/batch checks before updates; 100,000-token binomial checks below; one-content-ID pool proves selection can change nothing |
| Independent CE/MTP alignment | Scalar FP64 log-softmax enumeration of labels, flattened/row offsets, ignored targets, loss masks and document boundaries; losses/logit gradients agree at rtol=1e-10, atol=1e-12 |
| Complete 3x2 manifest frozen before live runs | Six original protocol envelopes/hashes in public matrix; only CE/5% and MTP/5% readiness diagnostics executed after all six freezes |
| Existing regressions, defaults and attribution | Full 95-test suite includes previous source-parity, IHA, stochastic-depth and recorded-study tests; recipe defaults remain off; research attribution and existing notices preserved |
| GitHub completion field notes before resolution | This criterion map, validated revision, actual results/artifacts/exclusions are posted on issue #6; review/merge status remains separate |

Integration tests cover accumulation and meta splits both between microbatches
and inside a single microbatch, proving no noise redraw on support/query slicing.
Config round trips include legacy missing-field handling. No unresolved test
failures remain. Filesystem tests ran outside the sandbox because of the known
Windows temporary-directory ACL restriction.

### Sampling checks

Seed 20261129; 100,000 eligible tokens per case; non-special vocabulary size 10.
Tolerance is `6*sqrt(N*p*(1-p))+1` **counts**, separately for selection and actual
changes. Replacement change probability is `rate*(1-1/10)`; mask change
probability is `rate`. These are finite sampling checks, not certified bounds.

| Rate | Expected selected | Observed selected | Expected replacement changes | Observed replacement changes | Observed mask changes |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0.05 | 5,000 | 4,932 | 4,500 | 4,443 | 4,932 |
| 0.15 | 15,000 | 14,904 | 13,500 | 13,410 | 14,904 |
| 1 | 100,000 | 100,000 | 90,000 | 89,942 | 100,000 |

All counts meet the frozen rule. Seed/identity resets make selection masks
paired across rates/modes; these are not independent campaign replicates.

## Frozen matrix and saved readiness diagnostics

The public [matrix and six full protocol envelopes](input_corruption_matrix.json)
preserve the original manifest and per-cell hashes. Original manifest SHA-256:
`b025381e8903abaadb9adf6c2a1c7089f4b00d4bbc00cfc2b4bd929b40bddbce`.
Every protocol existed and validated before either saved diagnostic began, and
their file hashes were unchanged afterward. The matrix is implementation
readiness for #18, not that issue's target-hardware campaign.

| Replacement rate | CE | Current shared-head MTP |
| --- | --- | --- |
| 0 | `ce_r00`: frozen, unexecuted | `mtp_r00`: frozen, unexecuted |
| 0.05 | `ce_r05`: readiness run completed | `mtp_r05`: readiness run completed |
| 0.15 | `ce_r15`: frozen, unexecuted | `mtp_r15`: frozen, unexecuted |

Shared configuration: authored ASCII text with 256 real token IDs and no special
IDs; width32/depth2/context16, batch2/accumulation2, six epochs, CPU FP32 Torch/SDPA,
one thread, seed42, complete existing optimizer/schedule, clean standard evaluator
and fixed live checkpoint selection. MTP retains predict=3, existing weights,
anneal_fraction=0.66 and upstream_flat alignment. That alignment can cross rows
or documents for auxiliary offsets as before; document-aligned behavior is
separately tested and not substituted in these protocols.

Each run applied 36/36 updates and presented 2,304 input tokens, with 2,210 valid
training targets from 438 raw unique training tokens. Each selected and actually
changed 110 inputs (4.9774% of eligible positions); the streams/counts are paired
across the objectives. CE predicted no auxiliary targets; MTP counted 2,023 valid
auxiliary predictions under its existing annealing/reduction. Initial training
metrics match exactly. Final reporting scores 123 targets/bytes.

| Measurement | CE + replacement 0.05 | MTP + replacement 0.05 |
| --- | --- | --- |
| Initial clean training CE, nats/token | 5.5460323344 | 5.5460323344 |
| Final clean training CE, nats/token | 0.3622421210 | 0.3439818850 |
| Clean reporting CE, nats/token | 0.5973856313 | 0.5073852539 |
| Clean reporting BPB, bits/byte | 0.8618452878 | 0.7320021896 |
| Wall through scoring, seconds | 1.7558591999 | 0.7427918003 |

Both runs satisfy the frozen learning criterion. This is not the six-cell
comparison: zero/15% controls are unexecuted, only one seed and tiny text were
used, and no held-out advantage or runtime benefit is established. Auxiliary
MTP training loss is not substituted for clean next-token CE. The CE diagnostic
ran first, so cold setup costs also differ. Durations are empirical runner
preflight-through-scoring/checkpoint times; process startup and final artifact
serialization/hashing are separate. Each run stayed within its 60-second
boundary-checked budget, which is not a certified hard deadline.

Reproduce at the validated revision using fresh output directories:

```text
.venv/Scripts/python.exe examples/corruption_study.py --output runs/corruption_ce_repeat --run ce_r05
.venv/Scripts/python.exe examples/corruption_study.py --output runs/corruption_mtp_repeat --run mtp_r05
```

Each command freezes all six cells before running its selected cell. The original
two saved runs share `runs/issue_006_00e6dd9/matrix/`. Full histories/checkpoints
and test logs there and under `runs/issue_planning/` are **local-only**. The public
[measured summary](input_corruption_summary.json) records all stage timings,
counts and protocol/checkpoint/artifact hashes. Every saved artifact-manifest
entry was recomputed successfully. No public checkpoint URL is claimed.

## Follow-ups and remaining limits

- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns paired-seed
  target-hardware comparisons and the actual six-cell comparative evidence.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns H100/distributed
  baseline validation. GPU, compiled and FP8 execution are unverified; non-Torch
  objective backends are explicitly rejected with configured corruption.
- The caller must declare all special IDs accurately and an existing mask token.
  Contiguous logical vocabulary is required; tokenizer holes/new tokens are not
  supported. CPU noise generation/transfers can add overhead. Validation remains
  clean, so inference on corrupted validation text is not provided.
- [#9](https://github.com/ThePyProgrammer/slowrun/issues/9) owns MIR/two-pass
  composition and depends on this primitive. [#7](https://github.com/ThePyProgrammer/slowrun/issues/7)
  and [#8](https://github.com/ThePyProgrammer/slowrun/issues/8) own reversal and
  FIM, including their separate control-token/label contracts. Teacher
  perturbations remain separate roadmap work. Model checkpoints do not restore
  stream counters or loader state.
- Parent [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) remains open.
  Evidence is specific to the validated implementation; later functional changes
  need new checks. Documentation-only publication requires no expensive rerun.
