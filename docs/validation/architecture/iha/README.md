# Lightweight IHA implementation validation

Validated implementation: `31103e2ff03271663380cfbf8530a124a99dbee1`.
The saved diagnostics used a clean checkout of that revision. Later documentation
commits add these measurements without changing the implementation.

## Explain it to me like I'm 10 before and after

Attention heads are groups that look for different patterns in text. This option
lets their input projections mix using small learned tables. The tables begin as
the identity, meaning every head initially keeps its own projection. The model
starts with the same predictions and can learn different mixtures during
training. This is the lightweight Slowrun variant, not the full pseudo-head
architecture from the IHA paper.

| Ordered event | Before | After |
| --- | --- | --- |
| 1 Build a model | Attention has Q/K/V projections | Optional **identity-initialized head-mixing matrices**, with no new state when disabled |
| 2 Project inputs | Each head uses its own projection | **Mix Q/K/(optional V) projection weights** before projecting |
| 3 Apply modifiers | Value injection, RoPE, normalization, shifts, attention, XSA/gates | Same order, **after the optional projection mixing** |
| 4 Optimize | Existing role-based Muon/AdamW grouping | **Dedicated AdamW head-mix group with zero decay and its own LR** |
| 5 Inspect and restore | Existing descriptions and checkpoints | **Spec, description and checkpoint record the mixing choice** |

## Implementation and source choices

The implementation adapts `CausalSelfAttention._fuse_mix`, identity initialization
and the small-matrix optimizer policy in the
[accepted source](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py).
The source commit and Q Labs MIT attribution are recorded in
[`THIRD_PARTY_NOTICES`](../../../../src/slowrun/THIRD_PARTY_NOTICES).

`S.HeadMixing(mix_values=True)` on `Attention.head_mixing` enables query/key/value
mixing. Query matrices are `H x H`; key/value matrices are `K x K` for `K` KV
heads. Q/K mixing is always paired; value mixing can be disabled. Fusion is into
the projection weights, before value residuals and positional operations.

The new `head_mix` role uses AdamW, betas `(0.8, 0.95)`, zero decay, and
`OptimizerSpec.head_mix_lr=0.02`. As in the source, the dedicated LR is independent
of `lr_multiplier`; the normal training schedule applies afterward. Each mixing
parameter enters exactly one optimizer group. Existing frozen recipes remain
disabled and retain their initialization RNG stream and parameter/state keys.

The fused path supports ordinary bias-free linear projections. It rejects
overridden forwards, projection-local hooks and adapters on mixed Q/K/V
projections, so their extra computation cannot be silently ignored. This does
not claim complete compatibility with every custom instrumentation mechanism.

## Validation and completion evidence

The complete offline CPU suite passed **82 tests in 33.217 seconds**:

```text
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The test process ran outside the Windows sandbox because its temporary-directory
permissions prevent these filesystem tests inside the sandbox. No GPU was used.

| Issue #4 criterion | Evidence |
| --- | --- |
| Record source and chosen semantics | Preimplementation issue comment, source notice, component spec and optimizer policy above |
| Identity logits/projection gradients at FP32 `rtol=1e-5, atol=1e-6` | Nondegenerate model with nonzero output projections/readout; MHA and GQA with 4, 2 and 1 KV heads; exact initialization/RNG checks |
| Nonidentity outputs and gradients against an independent reference | Explicit activation-head summation versus fused projection weights, with and without V mixing; input, projection and mixing gradients checked |
| Role uniqueness, initialization, persistence, composition and disabled state | Dedicated AdamW/zero-decay/LR tests, reset-to-identity, old spec loading, recurrent U-Net checkpoint round-trip and disabled recipe checks |
| Value residual/XSA composition | Independent full attention ordering includes value injection, RoPE, Q/K RMS normalization, boundary-aware key shifts, learned XSA, head gates and document masks |
| Learn on fixed text and record GPU exclusions | Complete frozen IHA diagnostic below; H100/FA3/FP8/compiled execution and Tiny gains remain pending under issues #3/#18 |
| Existing regressions and completion notes | All 82 tests pass, including source-architecture parity and the study suite; issue #4 records the criterion mapping and review/merge state |

The FP32 projection-gradient reference uses a mean scalar probe, matching the
training loss scale. An initial unnormalized FP32 sum probe had reduction-order
differences of roughly 2–3 micro-units in a few mixing gradients. The declared
FP32 tolerances were retained; a separate unnormalized FP64 probe verifies the
projection algebra and gradients at `rtol=1e-10, atol=1e-12`. There are no unresolved
test failures at the validated revision.

## Saved isolated learning diagnostic

The example freezes a no-training plan by default. `--run` explicitly opts into
the small authored-ASCII-text CPU diagnostic:

```text
.venv/Scripts/python.exe examples/iha_study.py --output runs/issue_004_31103e2/dry_run
.venv/Scripts/python.exe -m slowrun.studies --output runs/issue_004_31103e2/baseline --run
.venv/Scripts/python.exe examples/iha_study.py --output runs/issue_004_31103e2/iha --run
```

Both runs use the same seed, data identities, training settings, fixed live
candidate, complete schedule and clean code revision. Only the architecture's
head-mixing option changes. The independent frozen protocols were written before
model construction. No run directory was created by the dry-run command.

| Measurement | Disabled baseline | IHA enabled |
| --- | --- | --- |
| Planned/applied updates | 36/36 | 36/36 |
| Initial training CE, nats/token | 5.546032334407816 | 5.546032334407816 |
| Final training CE, nats/token | 0.30433508244956414 | 0.28601220629725677 |
| Report CE, nats/token | 0.5017127758119164 | 0.49224029323919033 |
| Report BPB | 0.7238185336144881 | 0.710152629981909 |
| Input presentations / valid training targets | 2304 / 2210 | 2304 / 2210 |
| Wall through scoring, seconds | 2.0601863996125758 | 1.8053370998241007 |

The learned first-layer query mixing matrix has Frobenius distance
`0.6953335404396057` from identity, confirming the parameters actually changed.
These are two small learning diagnostics, not evidence of a Tiny Track gain,
statistically established improvement, or acceleration. Timing differences at
this scale are not a throughput conclusion.

The [measured summary](summary.json) includes protocol, checkpoint and
artifact-manifest hashes. Every manifest entry was independently rehashed after
execution. Full configs, histories and checkpoints are **local-only** in
`runs/issue_004_31103e2/baseline/run` and `runs/issue_004_31103e2/iha/run`.
They are not public download URLs and should be preserved outside the workspace
before it is discarded.

## Follow-ups and remaining limits

The [parent roadmap #1](https://github.com/ThePyProgrammer/slowrun/issues/1)
remains open. [Issue #3](https://github.com/ThePyProgrammer/slowrun/issues/3)
owns distributed/H100 baseline evidence and
[issue #18](https://github.com/ThePyProgrammer/slowrun/issues/18) owns the actual
paired Tiny campaign. The opt-in `examples/iha_study.py` registers an isolated
candidate and does not change a frozen recipe or final evaluation policy.

GPU/backend numerical behavior, compiled execution, projection-adapter support,
full pseudo-head IHA and inference acceleration are not established by this
validation. Functional evidence is tied to the validated implementation commit;
later changes require their own relevant checks.
