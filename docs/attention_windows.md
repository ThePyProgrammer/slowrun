# Training attention-window schedules

`TrainingSpec.attention_windows` optionally changes how far attention looks back
during training. It keeps sequence length, batch size, document policy, positions,
optimizer horizon and evaluation windows fixed. The default is `None`.

```python
from dataclasses import replace
from slowrun import build_gpt, specs as S
from slowrun.training import AttentionWindowSchedule, WindowStage, Trainer

spec = S.GPT(
    vocab_size=256,
    width=32,
    depth=2,
    context_length=16,
    block=S.Block(
        attention=S.
        Attention(heads=4, windows=S.WindowPattern('SSSL', short_fraction=1, last_full=True))
    )
)
model = build_gpt(spec)
schedule = AttentionWindowSchedule(
    (
        WindowStage(start_update=0, short_window=4, long_window=8),
        WindowStage(start_update=18, short_window=16, long_window=16),
    ),
    last_full=True
)
trainer = Trainer(model, replace(training, attention_windows=schedule))
```

Here `training` is your existing `TrainingSpec`. Its batch source and epochs must
plan at least19 optimizer updates. Stage starts are **zero-based attempted update
indices**: updates1–18 use the first stage and update19 starts the second. A
`max_steps` early stop does not compress or reinterpret those boundaries. Stages
must start at0, increase strictly, and remain within the original planned horizon;
positive short/long bounds satisfy short<=long<=configured context.

Each layer retains the short/long class from its immutable architecture
`WindowPattern`. With no pattern, all layers are long. `last_full=True` additionally
pins the final physical layer to the full configured context during every stage;
with False it uses its usual short/long class. No architecture modifiers are
recreated or reclassified. In this example the training windows are[4,16] then
[16,16], and static evaluation stays[16,16]. The fractional static pattern is1
so even layers classified short evaluate over the full context.

A window bound W counts **previous keys**, so attention can use up to W+1 keys
including the current token. A bound at least as large as the actual input length
uses the existing full-causal backend sentinel; otherwise it uses(W,0).
Document boundaries and padding masks still restrict attention. Self-only window0
is excluded from this schedule API.

Trainer applies a transient override to every physical attention layer for the
whole objective/backward/update scope. Accumulation, shared recurrent passes,
U-Net execution and supported Torch objective branches see the same active stage.
Every prior override is restored on success or exception. Attention ignores the
override in eval mode, so evaluation inside a training scope still uses fixed
architecture windows. For handwritten loops, `resolve_attention_windows` and
`temporary_attention_windows` expose the same mechanism; keep the scope active
through backward, including any recomputation.

History records schedule SHA-256, stage/original horizon, per-layer configured
bounds, resolved backend bounds for supplied input lengths, optimizer-applied flag
and restoration state. Bounds are configuration, not per-forward call counters.
Preparation seconds are Python configuration time; the recorded
study's complete synchronized update time includes application/restoration.
Model specs remain immutable. Save checkpoints after leaving override scopes;
`save_model` rejects active scopes. The study runner includes training config and
last stage state in checkpoint metadata, and partial/failure results preserve
attempted state. Loading restores fixed architecture windows; the metadata does
not implement complete deterministic training resume.

Torch eager objectives are supported. A window schedule with `runtime.compile=True`
or fused-FP8 objectives fails before that path is launched. GPU kernel/stage
compilation costs remain unvalidated; enabling smaller dense SDPA masks does not
establish less kernel work or better throughput. RoPE/YaRN scaling is unchanged.
The allocation protocol adapter currently rejects scheduled-window studies rather
than silently modeling their runtime with its simpler training proxy.

Freeze three matching authored-text CPU protocols without training:

```powershell
python examples/window_study.py --output runs/window_plan
```

Choose a fresh directory and add `--run all` to run the static, constant-full and
short-to-full controls, each under its own60-second work-boundary budget. Training
requires this explicit opt-in. Fixed live candidates/reporting and all three
protocols freeze before any cell runs. See the
[preregistered contract](validation/runtime/attention_windows/protocol.md).
The source motivation is the pinned
[two-hour Slowrun schedule](https://github.com/qlabs-eng/slowrun/blob/a51d5e0e90d53bc6c8988d24a7bc9971ffa710f3/two_hour/train.py);
its epoch/YaRN and long-window conventions are not reproduced literally here.
