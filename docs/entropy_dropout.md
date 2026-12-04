# Cached entropy-guided input dropout

Issue [#15](https://github.com/ThePyProgrammer/slowrun/issues/15) adds an optional
input regularizer. It replaces selected input embeddings with a static mean
embedding while retaining every original target and loss mask. Clean evaluation
is unchanged. This is separate from dropping target losses.

[Wang et al., section 3 and appendix A.4](https://aclanthology.org/2026.emnlp-main.902.pdf)
motivate predictive-entropy targeting, static mean replacement and a sigmoid
curriculum. Our explicit adaptations use a same-corpus scorer, a fixed global
training-score quantile and a random control with identical realized per-row mask
counts. This does not reproduce pretrained domain adaptation or its gains.

```python
from slowrun.training import EntropyDropoutSpec, TrainingSpec, build_entropy_cache

# scorer is a verified TeacherArtifact from a completed plain-CE fixed-live study.
cache = build_entropy_cache(scorer, train_dataset, data_spec, byte_counts, cache_dir)
training = TrainingSpec(
    entropy_dropout=EntropyDropoutSpec(
        cache=cache,
        mode='targeted',
        max_rate=0.5,
        fraction=0.5,
        midpoint=0.5,
        sharpness=12,
        seed=1729,
        protected_ids=(),
    )
)
# Standalone Trainer callers explicitly request training source metadata:
loader = train_dataset.batches(model.spec, data_spec, training=True, include_source_indices=True)
```

`mode='random'` uses the same targeted draws to determine each row's count, then
places exactly that many masks uniformly among eligible inputs. Both positive
modes therefore require and charge the cache. Default `entropy_dropout=None`
preserves ordinary training; `max_rate=0` skips cache loading, mean construction
and random draws, and uses the original objective path.

The cache scorer must be a completed plain-CE fixed-live CPU FP32 SDPA study on
the exact permitted source, tokenizer and byte table. Distilled or entropy-trained
scorers are rejected. No report/calibration data participates in scoring. Entropy
is `-sum(p log p)` over the real vocabulary in nats, rather than gold-token CE.

Each document is scored using consecutive, nonoverlapping input chunks of at most
the context length. A prediction at input position t supplies the score for token
t+1. Document-first tokens lack a declared BOS/prefix and receive -1 (ineligible).
Source-document context resets at chunk boundaries; it differs from the later
shuffled training-row context. Cache metadata fixes this policy, packing/data
spec, source/checkpoint/tokenizer/context identities, generation revision, counts,
times and file/tensor hashes. Changed identities fail verification.

Training-only `source_indices` track original flat source positions through both
document and row shuffling; default/evaluation loader outputs are unchanged. Each
active batch checks its indices, tokens and document IDs against the cache.
Recorded studies also verify the complete data/packing contract. Custom handwritten
batches must preserve that contract; indices alone cannot certify how a caller
assembled surrounding context. Transforms and non-document-aware packing reject.

Eligibility ignores labels/loss masks: positions must have a score, a nonprotected
original token and a valid document. The gate compares entropy with a frozen
training-cache quantile (linear interpolation). Ties all pass `<=`, so fraction
0.5 does not guarantee exactly half eligible. Fraction 0 bypasses masking. A global
fixed threshold avoids ranking a position using the current row's future scores.

For attempted update j in the original N-update horizon, f=j/(N-1) (or 0 for N=1):
`upper = max_rate * sigmoid(sharpness * (f-midpoint))`.
One rate is sampled uniformly below this upper bound per microbatch, then targeted
Bernoulli trials apply within the gate. Isolated CPU generators use SHA256(seed,
rank, original update, microbatch, substream); global model RNG is untouched.
`max_steps` stops early without compressing the horizon. Warm-start schedule
parameters are frozen in advance; no report-driven fitting of the midpoint.

Replacement uses the student's initial logical-vocabulary mean before input norm,
including real protected IDs but excluding padded table rows. It is detached and
remains static. Unmasked embedding gradients stay connected; masked positions do
not update their input embedding through replacement. Tied readouts or repeated
tokens may still produce gradients for the same parameter rows elsewhere.

Initial scope is eager CPU FP32 SDPA/Torch CE. MTP, MIR, meta-gradient,
distillation, corruption, window schedules, transforms, distribution, GPU,
AMP and compile combinations are excluded. Exact training resume is unsupported:
model checkpoint metadata records the policy, but does not restore its frozen
initial mean, loader or RNG session. No extra parameters or model-state mutations
are introduced by the policy.

The example freezes the scorer and all four complete student templates before
training, binds only actual scorer/cache descriptors, then freezes all four full
student protocols before any student runs:

```powershell
.venv/Scripts/python.exe examples/entropy_dropout_study.py --output runs/entropy_plan
.venv/Scripts/python.exe examples/entropy_dropout_study.py --output runs/entropy_run --run
```

The first command only prepares a plan. `--run` opts into five short authored-text
CPU runs: scorer, clean, zero-strength, targeted and count-matched random. All use
36 updates and 60-second training ceilings, with a shared 360-second execution
budget including scoring/cache work. Initial preparation and final serialization
are timed separately. Each standalone positive method additionally charges
original scorer training and full cache generation, already charged once jointly.
Cache verification/setup, mask preparation and student operations are inside child
wall time and must not be added twice. Checks occur at work boundaries; these are
empirical durations rather than preemptive limits or iso-wall efficiency evidence.

See the [frozen validation contract](validation/objectives/entropy_dropout/protocol.md)
for acceptance rules, tolerances and exclusions. Artifact completion, decreasing
training loss and demonstrated generalization benefits remain distinct claims.
