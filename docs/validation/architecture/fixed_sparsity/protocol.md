# Fixed parameter sparsity contract (version 1)

Recorded 2026-12-02 for issue #17 before implementation/saved diagnostics.
Baseline main: `a5546691aaf763c291e53408c2ff37e626a12a51`. Dependency #2 complete.

Source: [Wu et al., section3.1/appendixC/F](https://arxiv.org/html/2606.01155v1).
Official code: [sparse-dc-scaling at94414a83665d80bf15d3e081bbdf02c1a64118c1](https://github.com/boqian333/sparse-dc-scaling/tree/94414a83665d80bf15d3e081bbdf02c1a64118c1),
especially sparselearning/core.py mask initialization/apply_mask and optimizer_new.py.
Their Adam/dynamic pruning-regrowth setup is not reproduced. This is an explicitly
named fixed-topology masked-Muon adaptation with dense kernels, not sparse FLOPs.
No dynamic masks/regrowth, MoE, sparse CUDA kernels, full scaling-law or gain claim.

## Model and topology

Add optional specs.FixedSparsity to GPT; defaultNone and sparsity0 are exact dense
bypasses (no masks/draws/new state-dict tensor keys). Restrict selectable roles to
projection/value_projection/output_projection; exclude embedding/readout/tied
embedding, scalars, biases, gates and head-mixing matrices. Built-in RoleLinear
weight matrices only. Reject manually shared selected parameters with conflicting
owners; built-in recurrence reuses one authoritative mask per unique parameter.
Tied embedding/readout stays dense. No hidden replacement/reparameterization of
parameter objects or optimizer-role names.

Unstructured, uniform fixed-count masks: drop floor(sparsity*numel) coordinates
per eligible matrix, using isolated CPU SHA256(seed,canonical name,shape) streams
and randperm without replacement. Seeds include neither parameter values nor data.
After ordinary initialization, set inactive raw weights exactly zero, with no
rescaling of active initialization. Store immutable boolean masks as persistent
module buffers. Forward uses masked_fill before dense linear; gradients at inactive
coordinates are zero even before the optimizer. Topology does not change on reset,
recurrence, train/eval, averaging or checkpoint reload. Shapes/counts on meta device
must allocate no actual mask/weight storage or RNG; concrete masks generated only
for real models. Zero means disabled coordinates, not fewer allocated parameters.

Structural active count means mask-enabled coordinates, including temporarily
zero-valued active weights. Report unique allocated total, structural active,
eligible/inactive counts, mask names/seeds/hashes and actual numeric nonzeros
separately. Keep dense shape/parameter cost; masks consume extra storage.

## Optimizer adaptation: post_polar_mask_v1

For each masked Muon matrix with fixed M:

```
weight[~M]=0; gradient[~M]=0; momentum[~M]=0
momentum <- beta*momentum + (1-beta)*gradient
nesterov <- (1-beta)*gradient + beta*momentum
optional existing row equilibration; existing dense polar iterations
direction <- masked polar result (inactive coordinates exactly zero)
existing reduced variance EMA/scaling/norm preservation on this masked direction
existing full-shape aspect-ratio LR and cautious decay; mask raw weights again
```

Variance is an aggregate row/column statistic, not a coordinate-shaped mask:
compute its mean over the complete original axis including zeros; retain the
existing0.95/0.05 EMA and normalization. Momentum is masked before and after.
If directly used with masked AdamW groups, mask full-shaped m/v/gradients/weights
and retain existing per-parameter step counters/decoupled decay; reduced Muon
variance has the distinct semantics above. Optimizer state loading projects
coordinate-shaped state onto the fixed mask. Unused parameters receive no update
or decay; masked coordinates still remain zero. Enforce masks in finally on step
errors; no atomic rollback promise for partially updated active coordinates.
Validate immutable masks, shapes, ownership and supported optimizer mappings.
Default/zero path keeps existing numerical operations and state unchanged.

Save/load retains spec and masks. Validate loaded mask dtype/shape/canonical hash
and inactive raw weights before writes; corrupted masks/hidden inactive weights
fail. Successful load preserves zeros and parameter ownership. Parameter-only
averages/snapshots must also preserve zeros; reject incompatible values. No exact
resume claim, although optimizer masks/state loading are checked independently.

Initial training scope: eager single-device CPU FP32 SDPA/Torch CE with native
MuonAdamW, accumulation, recurrence and same-mask EMA/recency parameter averages.
Reject AMP/GPU/compile/distributed, MTP/MIR/meta/distillation/entropy/sharpness/
corruption/window schedules/transforms/soup and unvalidated custom optimizer paths.
Plain-CE teacher/scorer and allocation convenience adapters reject sparse models
until their own provenance/cost paths are validated. Dense allocation counts must
never be replaced with active counts to claim sparse-kernel savings.

## Frozen validation and diagnostic

Independent scalar/NumPy masked-Muon reference on nondegenerate tall/wide matrices
checks active updates, momentum, reduced variance, row-equilibration and cautious
decay at CPU FP32 rtol1e-5/atol1e-6. Check masked AdamW reference/state load; fixed
mask forward/gradient reference; zero/disabled exact loss/gradient/update/dropout-
RNG/state parity (rtol0/atol0); exact active/total counts, meta no-storage/no-draw
path, invalid masks/ownership/checkpoints, recurrence/tied exclusions and same-mask
averages. Check zero weights/gradients/state after every step, reset and reload.
Run all existing offline/source-reference regressions and record exclusions.

Freeze six full protocols before any saved training: dense, zero, sparse25,
dense_match25, sparse50, dense_match50. Existing authored ASCII/byte-tokenizer,
vocab256/context16/width32/depth2/heads4, seed42, six epochs/36 updates,
batch2/accumulation2, CPU FP32 SDPA one thread, fixed live, existing optimizer/
schedule/EMA/recency policies. All projection roles; sparsity0.25/0.5, maskseed1729.
Dense matched controls change only SquaredReLU hidden_ratio to2.5 or1.0 respectively;
with these specs their unique allocated totals must exactly equal the corresponding
sparse model's structural active count, frozen/checked before any training.
They are different architectures, not identical functions or compute workloads.
Sparse/dense same-shape cells start from identical active initialized values.

60seconds per run, shared420seconds including mask/setup/verification, with initial
plan preparation and final serialization/hashing separately timed; checks at work
boundaries cannot preempt a Torch operation. Require all six finite/complete with
final clean train CE below initial; dense/zero exact histories/tensors/reports;
matched original presentations/targets/updates; exact inactive zeros/unchanged mask
hashes throughout and after checkpoints; exact matched capacity counts; all saved
artifact hashes valid. Publish every fixed report CE/BPB/duration, no report-based
selection or gain requirement. No post-result grid, budget or tolerance changes.
Dense kernels/costs/storage remain real; active capacity is not a speed metric.
Parent #1 and #3/#18 retain their remaining distributed/hardware/campaign scopes.
