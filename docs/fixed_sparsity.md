# Fixed parameter sparsity

`specs.FixedSparsity` fixes selected projection weights at zero throughout
training. A mask is a boolean table saying which coordinates may learn. The
parameter tensors and matrix multiplications keep their full dense shapes;
this implementation offers a capacity experiment, not sparse-kernel speedups.

```python
from dataclasses import replace
from slowrun import build_gpt, specs as S

base = S.GPT()  # Or an existing recipe's model spec.
spec = replace(base, sparsity=S.FixedSparsity(rate=0.5, seed=1729))
model = build_gpt(spec)  # Initial supported execution: CPU FP32 SDPA.
print(model.describe()['fixed_sparsity'])
```

The default roles are `projection`, `value_projection`, and
`output_projection`. Embeddings/readout (including tied weights), biases,
scalars, gates and head mixing stay dense. Each selected matrix independently
disables `floor(rate * numel)` coordinates without replacement. An isolated CPU
generator is seeded from SHA256 of the user seed, canonical name and shape.
Masks are installed after ordinary initialization: enabled values match a
same-seed dense model, without rescaling or advancing the caller's RNG.
`sparsity=None` and `rate=0` use the exact dense path, without mask tensor keys.

Masks persist as module buffers; parameter objects and optimizer roles retain
their original ownership. Forward projection masks its weight, making inactive
weight gradients zero. Repeated use of one block shares its mask. Separately
owned modules sharing a selected parameter are rejected. Reset preserves the
mask. Meta-device inspection reports counts without real mask allocation or
random draws. Structural active counts include enabled values that happen to
be zero; numeric nonzeros, full allocated parameters and mask bytes are reported
separately. Dense compute estimates continue to use full shapes.

## The optimizer rule

The named adaptation is `post_polar_mask_v1`. Before each Muon update, inactive
weights, gradients and coordinate momentum are zeroed. Existing momentum,
Nesterov mixing, optional row equilibration and dense polar iterations run.
The resulting direction is masked **before** reduced variance statistics and
norm-preserving scaling. Those statistics average over the complete original
axis, including zero coordinates; their existing 0.95/0.05 EMA is retained.
The original full-shape aspect-ratio learning rate and cautious weight decay
apply, followed by another mask enforcement. Reduced variance is an aggregate
statistic, not a coordinate mask.

Native `MuonAdamW` also supports explicitly supplied masks for AdamW groups:
coordinate moments, gradients and weights remain zero, with the existing
per-parameter counters and decoupled decay. State loading projects coordinate
moments onto the mask. Unused parameters receive no update or decay. Mask
enforcement runs on optimizer errors; active updates are not atomically rolled
back if a later operation fails.

`save_model` records the spec and mask buffers. Loading checks canonical mask
hashes, boolean dtype, shape and zero inactive weights before writing values.
Corrupted topology or hidden inactive weights reject. `assign=True` loading is
unsupported. Same-mask EMA/recency parameter averages preserve zeros; incompatible
parameter-only loads reject. These checks do not establish complete training
resume, which also needs loader, RNG, schedule and average accumulator state.

## Scope and evidence

Training currently supports eager single-device CPU FP32 SDPA/plain Torch CE
with native MuonAdamW, accumulation, built-in recurrence and same-mask parameter
averages. AMP, CUDA, compilation, distributed execution, custom optimizers,
other training objectives/policies, transformed batches and checkpoint soups
reject. Plain-CE teacher/scorer and allocation convenience adapters also reject
positive sparsity pending their own provenance and cost validation. Building a
model alone does not validate a different training path.

The source is [Wu et al., section 3.1 and appendices C/F](https://arxiv.org/html/2606.01155v1)
and its [pinned official implementation](https://github.com/boqian333/sparse-dc-scaling/tree/94414a83665d80bf15d3e081bbdf02c1a64118c1).
That work uses Adam with pruning/regrowth. Fixed topology and masked Muon here
are deliberate adaptations, not a reproduction of its dynamic method or
scaling-law results. There is no regrowth or sparsity-aware kernel.

The [frozen validation contract](validation/architecture/fixed_sparsity/protocol.md)
defines independent forward/gradient and optimizer references, exact zero-rate
parity, persistence checks and six bounded authored-text CPU cells. To prepare
all six protocols without training, or explicitly run the comparison:

```sh
python examples/fixed_sparsity_study.py --output runs/fixed_sparsity_plan
python examples/fixed_sparsity_study.py --output runs/fixed_sparsity_diagnostic --run
```

The cells include same-shape dense/zero/sparse models and smaller dense models
whose allocated parameter counts exactly match sparse structural active counts.
Equal counts do not imply equal functions, compute, memory or training quality.
The shared limit is 420 seconds, with 60 seconds per cell; initial plan preparation
and final serialization are separately timed. Publish every fixed result rather
than selecting the best sparse setting on the reporting split.
