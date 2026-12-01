# Bounded compute allocation studies

An allocation chooses model size, epochs (repeats over the same source text), and
ensemble members under a common time ceiling. A proposed allocation predicts what
to run; a completed execution measures what happened. The
[`studies.allocation`](../src/slowrun/studies/allocation.py) module keeps those
states and costs separate. It does not change training defaults.

Freeze the complete forty-cell authored-text CPU plan without training:

```powershell
python examples/allocation_study.py --output runs/allocation_plan
```

Add `--run` with a fresh output directory to execute the conditional diagnostic.
The plan contains all width/epoch/LR/decay/seed combinations, though only required
cells run: sixteen fitting grid cells, four independent replicas of their selected
pairs, four held-out grid cells and one prescribed held-out replica. A missing
final chosen member may also run from an already frozen protocol. Unneeded cells
remain explicitly pruned. Every cell has a10-second budget; the whole execution
has180 seconds and must reserve a cell's cap before starting it. The suggested
production allocation has a separate30-second ceiling that charges original
training/cache costs even when artifacts are reused. Budget checks operate at
work boundaries and cannot preempt one Torch operation; overruns are failures.

The example freezes40 `StudyProtocol` files and a hash-checked plan. Dry-run
parameter counts use metadata tensors without parameter storage or RNG changes.
Initial runtime numbers are explicitly unmeasured proposals. Fitting uses:

- A complete joint LR-multiplier/weight-decay grid at every fitting size/epoch
  rung. Minima use calibration CE, with deterministic ties.
- Local affine predictions of log(LR multiplier) and log1p(decay/0.1) versus
  log(total parameters) and log(epochs). Zero decay is supported. Prescriptions
  snap to the declared joint grid and refuse extrapolation.
- A nonnegative two-coefficient runtime model fitted to measured complete study
  seconds and a dense-FLOP proxy. The maximum observed residual is an empirical
  reserve, not a certified bound. Explicit inference, selection, serialization,
  communication and teacher costs are additional.
- A local affine calibration-loss surrogate versus log(parameters), log(epochs)
  and1-1/member_count. Slopes may be signed: more epochs or ensemble members need
  not help. Residual errors describe the fit; they are not confidence intervals.

Runtime and transfer fits reject incompatible hardware/recipe/source contracts,
insufficient coverage/rank, incorrect units and invalid physical values.
`AllocationCell.from_protocol` validates exact model counts and derives actual
input presentations from the finite loader. It currently supports CPU FP32 Torch
CE with sequential execution, without transforms, noise, meta-gradients or
auxiliary objectives. `dense_work` accepts explicit recurrence/auxiliary/teacher
work for other planners; such declarations do not validate a hardware path.
The dense proxy includes all stored unique parameters, including embeddings and
padded vocabulary rows, unlike the research paper's parameter convention.

For custom studies, use `CalibrationObservation.from_cache` with #10 calibration
caches, then `fit_transfer`, `fit_runtime` and `fit_loss`. Fit APIs reject report
and held-out roles before reading values. `predict_hyperparameters`,
`predict_runtime` and `predict_loss` work only inside the measured grid's range.
`suggest_allocation` enumerates the finite cell/member grid with explicit
`CostComponents` for every row; its versioned `AllocationRecord` has a ledger,
fit hashes, empirical errors, predicted costs and `measured=None` fields. Save
and reload records to verify persistence; files are created exclusively.

The example saves transfer/runtime/loss fits and held-out predictions before
training the width24/epoch3 transfer rung. Held-out CE/runtime errors are checked
against [preregistered thresholds](validation/studies/compute_allocation/protocol.md).
Those outcomes never refit the models or extra-cost estimates. If promotion
fails, a predetermined baseline is scored and transfer conclusions stay pending.
A failure to identify required models stops the attempt and preserves its failure
record; it cannot become a successful transfer by switching to a different fit.

The existing study runner reports each predeclared live checkpoint individually;
those scores are never passed into allocation observations or used for choices.
After the final allocation is frozen, calibration-only ensemble weights are
saved before final report-cache inference. The example's report CE/BPB measures
only that declared choice. Comparing all alternatives on report data to choose
another winner would require a new study.

This is a local orchestration diagnostic. Broad transfer validity and equal-budget
FineWeb/Tiny gains require separately frozen studies and target hardware (#3/#18).
The source motivation is [Baron et al.](https://arxiv.org/html/2610.37842v1) and the
[author implementation](https://github.com/qlabs-eng/data-constrained-scaling);
their coefficients, effective-LR convention and optimizer schedules are not copied.
