# Training-input corruption contract (version 1)

Recorded before implementation and diagnostic execution for issue #6. Baseline:
`77aa14242842283e4c0604e404ca415709e8a5ef`. Full resolved protocols will bind the
clean implementation revision before diagnostic model allocation.

## Research and design choices

[Chen et al., arXiv:2606.16246v1, section 2.1](https://arxiv.org/html/2606.16246v1)
describes input-token masking or uniform replacement from non-special tokens,
with unchanged labels and protected control tokens. This implementation supplies
those single-pass noise primitives, not a reproduction of the paper's model,
offset-conditioning task or reported improvements. Existing shared-head MTP is
a different objective. The paper motivates testing interference rather than
assuming that noise and MTP combine well. No upstream code is copied.

An immutable `CorruptionSpec` on `TrainingSpec.corruption` defaults to None.
Explicitly declare the contiguous tokenizer `vocab_size` and `protected_ids`,
including every special, delimiter and padding ID. The vocabulary must equal the
model's logical vocabulary, not its padded head size. This first implementation
does not support tokenizer vocabularies with holes. The caller is responsible
for accurately declaring tokenizer IDs; a numeric range cannot certify their
meaning. Reject invalid declarations before training. Mask mode additionally
requires an existing mask_token_id within that vocabulary and in protected_ids;
do not create a new token or use a padded readout entry as a mask.

Select each eligible input independently at rate in [0,1]. Replacement draws
uniformly from non-protected tokenizer IDs, including the original content ID;
selected positions and actual changes are separate counts. Mask mode substitutes
the declared special ID. Protect input special IDs, positions whose target is -1,
false loss-mask positions and negative document-ID positions. This deliberately
conservative eligibility rule also protects ignored document-boundary targets.
Do not change document IDs, positions, labels, ignored targets or loss masks.
Clone input tokens; never derive labels by shifting corrupted inputs.

Use stateless CPU PyTorch generators with a versioned SHA-256-derived 63-bit seed
from (base seed, rank, epoch, global optimizer-attempt step, microbatch stream).
Draw selection and replacement tensors for the full input shape, then apply
eligibility. Copy noise to the input device. This favors reproducibility and
isolation over throughput; CPU generation/transfers are part of training costs.
Off/zero paths construct no per-call generator and consume no RNG. Exact repeats
need the same identity, input shape and eligibility. Validation calls and global
RNG draws cannot affect corruption; distinct identities give separate streams,
not a mathematical guarantee of different masks on tiny inputs.

Trainer corrupts each original microbatch once, before any support/query split;
meta-training slices that same prepared batch without redrawing. Recurrence uses
the same corrupted input for that objective call. Epoch defaults to global step
// steps_per_epoch + 1 for manual steps and is overridable explicitly. Rank is an
explicit Trainer argument (zero for this single-device study runner); this adds
no distributed trainer. Logs record identities and eligible/selected/changed
counts. Checkpoints alone do not resume loader/step state.

Evaluation remains clean. Reject any configured corruption with a non-Torch
objective backend before optimizer/model execution; no FP8 fallback or altered
normalization. MIR two-pass objectives, FIM, reversal and teacher noise are out of
scope. Preserve existing MTP annealing/alignment and all default recipes.

## Frozen acceptance rules

- Hand-built batches, including aliased input/target storage, must preserve
  labels/metadata byte-for-byte and leave source inputs untouched; verify exact
  eligibility and protected/delimiter/padding handling in both noise modes.
- Same identity yields identical masks/outputs despite evaluation and arbitrary
  global RNG draws; test separate rank, epoch, step and stream identities on
  sufficiently large batches. Off versus rate-zero training must have exact
  loss, parameter-update and global RNG parity. Corruption itself never changes
  the global PyTorch RNG state.
- Validate rates/types, vocabulary agreement, special/mask IDs, input IDs and
  unsupported backends before an optimizer update. No random token can be a
  protected ID or padded-vocabulary ID. JSON/config legacy round trips preserve
  explicit settings; old configs without corruption load as None.
- Sampling: seed 20261129, 100,000 eligible tokens per mode/rate, rates
  0, 0.05, 0.15, 1.0. Selected counts must be within
  6*sqrt(N*p*(1-p))+1 of N*p. Replacement changed counts use
  p_changed=p*(1-1/V_non_special) and the same six-sigma rule. Mask changes have
  p_changed=p. This is a finite regression tolerance, not a certified bound.
- Independent scalar CE/MTP reference: fixed FP64 logits, original labels,
  enumerated row/flattened offsets, ignored targets, loss masks and document
  boundaries; compare loss and logit gradients at rtol=1e-10, atol=1e-12. Do not
  change existing reduction/normalization. upstream_flat can cross rows and
  documents as before; document alignment has separate boundary restrictions.
- Trainer integration: observer sees transformed inputs/original labels;
  accumulation, meta support/query splitting and accounting remain correct.
  Run the full offline CPU suite plus the new invariant tests.
- Freeze all six authored-text configurations before any saved diagnostic:
  replacement rates 0, 0.05, 0.15 crossed with CE and current MTP (predict=3,
  existing weights/anneal_fraction=0.66, upstream_flat). Share data/splits, seed42,
  CPU FP32 Torch/SDPA, one thread, model/optimizer/schedule/clean evaluator and
  fixed live checkpoint choice. The exclusive manifest lists each protocol hash.
- Execute only CE/0.05 and MTP/0.05 as bounded CPU learning diagnostics (36 updates
  each, 60-second boundary-checked wall budget each). Require complete schedules,
  finite losses and lower final than initial **clean next-token training CE**;
  score clean reporting CE/BPB separately. No held-out advantage is required or
  claimed. Verify saved manifests/checkpoint hashes and corruption accounting.
  The six-cell comparative campaign belongs to #18 and is not executed here.

Any changed acceptance threshold or replacement diagnostic needs a new contract
version before execution. GPU/compiled/FP8/distributed validation, exact training
resume and benchmark gains are excluded. #3/#18 own target-hardware comparisons.
