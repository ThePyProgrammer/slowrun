# Stochastic-depth implementation validation

Validated implementation: `c7e9474b8b9fba7315c9d6c20e8f4a79bbcdf994`.
Saved diagnostics used a clean checkout at that revision. The later evidence
commit changes documentation only. Parent issue #1 remains open; issue #5's
implementation evidence is complete, with review/merge tracked on GitHub.

## Explain it to me like I'm 10: before and after

A block is one stage in the model. This option sometimes ignores the change
that a stage suggests during practice, while preserving its incoming information.
Every stage is used when evaluating predictions. The option worked in CPU tests
and learned on a small authored text. It has not shown a useful Tiny-track gain.

| Ordered event | Before | After |
| --- | --- | --- |
| 1. Configure | Every block update is used | Optional **linear depth-dependent drop rates**, disabled by default |
| 2. Receive information | Add incoming U-Net skips and mix the embedding anchor | Same operations, **outside the dropped update** |
| 3. Compute | Add attention, then MLP | **Draw one scalar mask first**, compute both updates, then mask their combined change without survival rescaling |
| 4. Save/replay | Store skips and replay blocks, detaching early passes | Store the resulting activation; **fresh masks per invocation**, including no-gradient passes |
| 5. Evaluate/restore | Every block active; checkpoint stores architecture/weights | Every block still active; **policy round-trips and resolved rates are recorded** |

These are executed component behaviors. Better generalization is a hypothesis,
not an observed benchmark result. Computing then masking still pays for the block.

## Code changes (TL;DR)

- [`StochasticDepth` and `Block.stochastic_depth`](../../../../src/slowrun/specs.py):
  immutable default-off policy, built-in JSON codec, no new parameters/buffers.
- [`validate_spec`](../../../../src/slowrun/models/validation.py): reject invalid spec
  types, bool/string/nonfinite rates, and rates outside [0, 1) before allocation.
- [`DecoderBlock`](../../../../src/slowrun/nn/transformer.py):
  p(i) = max_rate * i / max(depth-1, 1). Sample one device-RNG scalar before
  attention/MLP only when training with p > 0. The identity follows embedding
  mixing, matching the source's external mixing boundary. Kept updates are not
  divided by survival probability. A one-block stack always has p=0.
- [`GPT.describe`](../../../../src/slowrun/models/gpt.py) reports rates, scalar mask
  scope, no rescaling, and device RNG policy. The
  [study runner](../../../../src/slowrun/studies/runner.py) saves this description in
  `result.json`; its frozen protocol already records the seed and full spec.
- [Tests](../../../../tests/test_stochastic_depth.py),
  [isolated study example](../../../../examples/stochastic_depth_study.py),
  [usage](../../../building_gpts.md), and
  [Q Labs attribution](../../../../src/slowrun/THIRD_PARTY_NOTICES).

Representative actual-code excerpt, abridged with context omitted (the identity
is taken after embedding mixing):

```python
keep = (torch.rand((), device=x.device) >= self.drop_prob).to(x.dtype)
x = x + self.attention(self.attention_norm(x), anchor, positions, document_ids)
x = x + self.mlp(self.mlp_norm(x))
return identity + keep * (x - identity) if keep is not None else x
```

The masking policy comes from the
[pinned upstream Block](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py).
Recurrence resampling is explicitly defined for this library; its execution plan
and pass-detachment logic did not change. Heterogeneous block specs use each
block's maximum with the same global layer index.

## Validation and completion evidence

The [version-1 contract](protocol.md) and source choices were
saved on issue #5 before implementation. No tolerances were changed after testing.
All **88 offline CPU tests passed in 38.823 seconds**, including 6 new test methods:

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

| Original completion criterion | Evidence |
| --- | --- |
| Source/reference review before implementation | Version-1 contract, issue design comment, pinned upstream code and MIT attribution; scalar mask, no rescaling, identity boundary and recurrence decisions explicit |
| Zero-rate baseline parity; deterministic all-active evaluation | Exact initialization/state keys/output/gradient/RNG comparisons, nonzero output projections; enabled eval equals baseline and consumes no mask RNG |
| Injected masks, identity boundary, gradient suppression, scaling, topology | FP64 source-formula output/input/anchor/parameter gradients at rtol=1e-10, atol=1e-12; dropped attention/MLP gradients zero, embedding mixing gradients retained; independent affine oracle for four-block recurrent U-Net with dropped saved skips, two detached passes and one gradient pass |
| Validation, serialization, checkpoints and recipes | Invalid-type/rate checks, JSON and recurrent U-Net checkpoint round trips, legacy missing-field load, all recipe defaults disabled, one-block and heterogeneous schedules, resolved rate inspection |
| Fixed-seed mask statistics and learning diagnostic | Frequencies below at preregistered tolerance; enabled text run completed 36 updates and reduced training CE |
| Existing regressions, defaults and attribution | Full 88-test suite including previous source-parity/study/IHA coverage; existing recipes unchanged; source/MIT notice retained |
| GitHub completion notes before resolution | Criterion mapping, code revision, commands, local artifact identities and exclusions copied into issue #5; review/merge status verified separately |

An initial FP64 test assertion used exact decimal 1.1/0.2 instead of the actual
FP32-initialized scale parameters after conversion to FP64. Correcting that oracle
assumption resolved the discrepancy; the implementation and declared tolerances
were unchanged. The system Python lacked Torch; commands above use the repository
virtual environment. Windows temporary-file ACLs required running the suite
outside the sandbox. No unresolved functional test failures remain.

Mask statistics: seed 20261129 reset per case, 10,000 calls per layer for each
maximum 0.025/0.05/0.1 in a three-block stack. Every first layer had zero drops
and consumed no mask randomness. Reused rates produce identical counts because
the seeds reset; these are not independent campaign seeds.

| Expected drop probability | Dropped calls / 10,000 | Observed probability | Absolute error |
| --- | --- | --- | --- |
| 0.0125 | 115 | 0.0115 | 0.0010 |
| 0.0250 | 244 | 0.0244 | 0.0006 |
| 0.0500 | 482 | 0.0482 | 0.0018 |
| 0.1000 | 984 | 0.0984 | 0.0016 |

All errors are below the frozen absolute tolerance 0.015. This is a finite
statistical regression check, not a certified probability bound.

## Saved authored-text diagnostic

The disabled and max_rate=0.05 runs each froze their complete protocol before
model allocation: CPU FP32 Torch/SDPA, one thread, seed 42, 60-second wall budget,
width 32, depth 2, context 16, batch 2, accumulation 2, six epochs, fixed live
checkpoint selection. Data identities, disjoint splits, complete schedule,
initialization and evaluator are identical; only the block policy differs.
Both initial training metrics are exactly equal. Three other dry runs froze
candidate protocols for 0.025/0.05/0.1 without launching training.

Both training runs applied 36/36 updates, presenting 2,304 input tokens with
2,210 valid training targets from 438 raw unique training tokens. Repeated
presentations are not additional unique data. Final report scoring covers 123
targets/bytes. Training CE is a separate evaluation of the selected live weights.

| Measurement | Disabled | Stochastic depth 0.05 |
| --- | --- | --- |
| Initial training CE, nats/token | 5.5460323344 | 5.5460323344 |
| Final training CE, nats/token | 0.3043350824 | 0.2958400786 |
| Held-out reporting CE, nats/token | 0.5017127758 | 0.5176011295 |
| Held-out BPB, bits/byte | 0.7238185336 | 0.7467405827 |
| Wall through scoring, seconds | 2.4583445997 | 2.1406211001 |

The candidate meets the frozen learning criterion but has **worse held-out CE**
in this single small diagnostic. These measurements establish neither an
improvement nor a speedup. Timings are empirical runner measurements: preflight,
setup, evaluation, fitting, checkpoint selection/scoring are included; process
startup and final artifact serialization/hashing are separate. The runner checks
time at work boundaries; it does not certify a hard deadline.

Reproduction commands at the validated code revision:

```text
.venv/Scripts/python.exe -m slowrun.studies --output runs/issue_005_c7e9474/baseline --run
.venv/Scripts/python.exe examples/stochastic_depth_study.py --output runs/issue_005_c7e9474/depth --max-rate 0.05 --run
```

Use fresh output paths when repeating; protocol/artifact directories are exclusive.
All artifact-manifest hashes were recomputed successfully. Public
[measured summary](summary.json) contains protocol/checkpoint/
manifest hashes, counts, resolved model descriptions, durations and every mask
case. Full protocols, histories, checkpoints and test logs are local-only under
`runs/issue_005_c7e9474/` and `runs/issue_planning/depth_tests.log`; there are no
public checkpoint URLs.

## Follow-ups and remaining limits

- [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns paired Tiny
  timing/CE comparisons for isolated maxima 0.025, 0.05, 0.1, with other
  regularization fixed. The CPU diagnostic does not execute that campaign.
- [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) owns target H100 and
  distributed baseline validation. GPU/FA3/FP8/compiled execution is unverified.
- True compute skipping, inverse-survival rescaling, per-example masks, exact RNG
  resume and numerical failure recovery are excluded. Zero times NaN can remain
  nonfinite even for a dropped update.
- [#1](https://github.com/ThePyProgrammer/slowrun/issues/1) remains open. Evidence
  applies to the validated implementation revision; later functional changes
  require new checks. Documentation-only publication needs no expensive rerun.
