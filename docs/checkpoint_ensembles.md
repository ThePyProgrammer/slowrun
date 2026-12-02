# Calibrate independent checkpoint ensembles

An ensemble combines several models' next-token probabilities. A calibration
split chooses the weights; a separate report split measures them after selection.
The new API is independent of `TrajectorySoup`, which reconstructs fixed
parameter averages from one training trajectory. Neither path changes the
default evaluator.

Use [the standalone example](../examples/checkpoint_ensemble_study.py) to freeze
two complete authored-text CPU training protocols without allocating a model:

```powershell
python examples/checkpoint_ensemble_study.py --output runs/ensemble_plan
```

Choose a fresh output directory and add `--run` to explicitly train both members,
freeze their actual checkpoint hashes, cache calibration predictions, fit/save
weights, and finally generate report caches. Each training run and the ensemble
pipeline have separate 60-second budgets checked at work boundaries. This is a
small execution diagnostic, not a FineWeb or Tiny Track benchmark.

For existing checkpoints, the ordered workflow is:

```python
from slowrun.evaluation import (
    CheckpointMember,
    EnsembleContract,
    FitSpec,
    cache_checkpoint,
    fit_ensemble,
    evaluate_ensemble,
)

# datasets: disjoint StudyData splits; data: DataSpec; bytes_per_token: integer tensor.
contract = EnsembleContract.create(
    context_length=16,
    batch_size=data.batch_size,
    document_attention=data.document_attention,
    tokenizer_sha256=datasets['calibration'].tokenizer_sha256,
    byte_counts=bytes_per_token,
)
members = [
    CheckpointMember.from_path(path, member_id=str(i), tokenizer_sha256=contract.tokenizer_sha256)
    for i, path in enumerate(paths)
]
# Freeze the actual candidate hashes, datasets, contract and FitSpec before scoring.
calibration = [
    cache_checkpoint(
        m, datasets['calibration'], data, bytes_per_token, contract, role='calibration'
    ) for m in members
]
selected = fit_ensemble(calibration, FitSpec())
selected.save('selected_weights.json')  # Exclusive creation; freeze before report inference.
report = [
    cache_checkpoint(m, datasets['report'], data, bytes_per_token, contract, role='report')
    for m in members
]
metrics = evaluate_ensemble(selected, report)
```

Use `FitSpec(method='uniform')` for equal weights. Default EM repeatedly assigns
each calibration target's probability to members and updates their nonnegative
weights to sum to one. It starts uniformly and stops at the recorded tolerance
or iteration limit; inspect `converged` and the loss history. `seed` is provenance:
this deterministic fitter draws no random numbers. No report arrays are accepted
by its API, and report-role caches are rejected before reading tensors.

Correct-target log probabilities are cached in FP64 after CPU FP32 SDPA inference.
Stable logsumexp mixes probabilities, rather than averaging logits or weights.
CE uses all valid targets, in nats/token; BPB omits zero-byte targets' loss and
counts their bytes as zero, matching `LossMetrics`. Uniform or fitted weights
need not beat the best member on new data.

Models may have different widths/depths or come from compatible snapshots, but
must agree on logical vocabulary, tokenizer declaration, context and full attention
windows. Cache alignment checks ordered input/target/document/position/mask hashes,
split identities and byte table. Cache and selection persistence verify integrity;
checkpoint inference loads private models and restores caller Torch RNG even on
failure. Provenance declarations detect accidents, not dishonest source claims
or semantic duplicates. CPU-only caches are finite and held in memory; distributed
streaming, GPU/AMP/FP8, adapters and allocation policies remain outside this API.

Cache metadata records member load/inference time, calls, token visits and tensor
storage. The example records file storage, serialization, fitting and reporting
costs separately, plus both original member training costs. Reusing caches does
not make their generation free. Timing estimates are empirical and operations
are not preempted mid-call. See the
[frozen acceptance contract](validation/evaluation/checkpoint_ensembles/protocol.md)
and [research source, appendix B.5](https://arxiv.org/html/2610.37842v1).
