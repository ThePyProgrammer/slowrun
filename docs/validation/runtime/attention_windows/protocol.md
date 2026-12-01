# Training attention-window schedule contract (version 1)

Recorded for issue #12 before implementation/saved training diagnostics.
Baseline main: `4fddda4260f62d52302c6c7f707e70b54d5a3d48`.

## Source and proposed semantics

Reviewed the pinned [two-hour Slowrun source](https://github.com/qlabs-eng/slowrun/blob/a51d5e0e90d53bc6c8988d24a7bc9971ffa710f3/two_hour/train.py):
it selects short/long windows by epoch stages and applies source-specific YaRN
changes when expanding long windows. This portable implementation uses planned
optimizer-update stages and preserves existing RoPE, sequence length, batches,
document masking and fixed evaluation. It does not copy source-specific YaRN,
softmax scaling or throughput claims.

Add default-off TrainingSpec.attention_windows with immutable WindowStage entries
(start_update, short_window, long_window) and last_full=True. Stages start at0,
increase strictly, and use positive integer key-distance bounds satisfying
short<=long<=configured context. The first stage includes update index0; the last
stage holds through total_steps-1. Every boundary must be below the original
planned optimizer horizon. An early max_steps stop must not compress the schedule.
Steps count attempted optimizer updates, consistent with existing LR/recurrence
schedules; skipped updates are reported and never counted as completed training.

Derive each layer's short/long class from its immutable architecture WindowPattern,
including its existing last_full classification; absent patterns mean long.
Schedule last_full=True additionally pins the final layer to the full configured
context at every training stage. If False it uses its normal short/long class.
Architecture modifiers selected using static layer classes remain unchanged.
Do not mutate model specs or the static Attention.window used for evaluation.

Each attention module has a transient training-only override. Trainer applies all
stage overrides before objective forwards and retains them through backward,
accumulation, support/query adaptation, MIR and shared recurrence; restore every
prior override in a finally block on success or failure. Sequential, U-Net and
recurrent execution use the same resolved window per shared physical layer.
Attention.forward ignores overrides in eval mode, even inside an active training
scope. Nested scopes restore exactly. Saving a model inside an active override
scope fails; save after restoration and include the training/state metadata.

Preserve backend convention: window W allows keys with0<=query_index-key_index<=W,
so at most W+1 keys including self. A bound>=actual sequence length dispatches
the unchanged full causal sentinel(-1,-1); otherwise dispatch(W,0). Apply the
same document/padding restrictions and GQA mapping. Window0/self-only and
variable-sequence-length policies are outside this initial schedule API.

Reject schedule+runtime.compile before compilation rather than assuming free
stage recompilation. Torch eager objectives supported; fused-FP8 combinations
fail clearly. Record eager preparation and enclosing complete update time;
GPU/compiled stage costs stay explicitly pending until measured. No GPU campaign.

Serialize schedule identity/config, original planned horizon, attempted stage,
resolved per-layer windows, actual input lengths/backend bounds, applied-update
flag and restoration state in history/results/checkpoint metadata. Partial or
failed runs keep failure notes/state. Checkpoints load static evaluation windows;
metadata is provenance, not complete training-resume machinery. Decode historical
training records that omit the new field as disabled, without rewriting them.

## Frozen acceptance and bounded diagnostic

- Boundary tests: first/last update, exact transitions, short horizons, invalid
  bounds/types, early max_steps, shared recurrence and U-Net. Disabled behavior
  and a constant schedule matching static windows must preserve outputs, losses,
  gradients/updates and RNG at FP32 rtol0/atol0 where operations are identical.
- Independent dense causal/local/document attention reference, including multiple
  windows, padding and GQA; compare outputs/selected gradients at FP32
  rtol1e-5/atol1e-6. Explicitly test the previous-key off-by-one boundary.
- Evaluate inside an active short training scope and after early-stop/forward/
  backward errors: fixed declared evaluation windows, exact override restoration,
  unchanged immutable specs and positions. Save/load plus exception tests ensure
  no training window leaks into checkpoint inference.
- Same loader input/token/update counts for baseline and scheduled training;
  recurrence and auxiliary forwards counted separately. Validate schedule config
  in protocol and checkpoint records and flag GPU compilation cost pending.
  All existing offline tests, including source/frozen soup regressions, must pass.
- Freeze three complete authored-text protocols before training: disabled static
  control, constant-full schedule, and short-to-full schedule. Common width32,
  depth2, heads4/context16/vocabulary256; architecture WindowPattern('SSSL',
  short_fraction=1,last_full=True) makes static evaluation full for every layer.
  Six epochs, batch2/accumulation2,36 optimizer updates, seed42, existing optimizer
  and schedule, fixed live candidate, CPU FP32 SDPA, one thread,60-second cap each.
- Constant stages: (0,16,16). Short-to-full: (0,4,8), (18,16,16), last_full=True;
  resolved training windows [4,16] for updates1–18 and[16,16] for updates19–36.
  All evaluation remains[16,16]. No report-driven stage or candidate selection.
- Require complete finite clean metrics, valid hashes, exact counts and constant
  control parity (loss trajectories/checkpoint tensors at rtol0/atol0), plus final
  clean training CE below initial CE in the static/scheduled diagnostic. Compare
  report CE/BPB without requiring scheduled improvement. Record measured setup,
  stage preparation, complete training/update/evaluation/checkpoint costs and
  exclusions. No gain-per-minute/FineWeb/Tiny inference from CPU masking times.
- Budget checks occur at work boundaries and cannot preempt one Torch call;
  interrupted/over-budget attempts remain incomplete. No threshold/budget/grid
  changes after observing results; changes require a new protocol version.

Runtime stage changes do not alter batch dimensions, positions, LR/decay/recurrence
schedules or the evaluator. Dense SDPA masking may not reduce kernel work at all;
shorter windows alone establish neither speed nor improved learning. #3/#18 retain
distributed/target-hardware campaign ownership. Variable context, YaRN, compiled
schedules, long-context extrapolation and exact trainer resume are excluded.
