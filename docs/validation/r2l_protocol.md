# Document-local R2L contract (version 1)

Recorded before implementation and saved diagnostics for issue #7. Baseline main:
`5efeaaff9e7b3ef1b3bc125276dccb2b4e84b155`. The study runner will freeze the
clean implementation revision, data identities, complete specs and environment
before allocating diagnostic models.

## Source and chosen semantics

[Chen et al., arXiv:2606.16246v1, section 2.2](https://arxiv.org/html/2606.16246v1)
uses direction-conditioned forward/reverse practice with labels matching the
transformed text. This component is an original implementation, adapted to
whole source documents and this library's packing. It does not reproduce the
paper's model, per-sample routing, offset-conditioning objective or results.

Add optional immutable `R2LSpec` to `DataSpec.r2l`, default None. Declare two
distinct existing logical-vocabulary IDs (forward/reverse), a separate padding
ID, protected natural delimiter IDs, probability in [0,1] and an explicit seed.
Validate IDs against model vocab_size, never padded head slots. The source cache
must contain neither direction ID. Tokenizer registration/vocabulary expansion
is the caller's responsibility; no trained checkpoint is silently resized.
The protocol and checkpoint metadata preserve the mapping. Direction/padding
IDs have zero byte counts in the diagnostic; added controls are not new natural
source tokens. Corruption, if combined later, must protect these IDs explicitly.

None or probability zero uses the existing loader byte-for-byte, with no added
markers or transform RNG. Evaluation always follows that same existing path,
with no direction markers/reversal and unchanged scoring. Configurations still
validate their declared IDs even at probability zero.

For enabled training, choose each document's direction once per epoch using a
versioned SHA-256-derived CPU generator keyed by (seed, epoch, original doc ID).
All ranks use the same global transformed stream before sharding. Global/model
RNG and evaluation cannot change choices. Probability one requires no draw.
Preserve every original token. Reverse each maximal non-protected span inside
the selected document; protected delimiters keep their indices and separate
spans. With boundary-only delimiters, this is the full content reversal. Empty
and one-token spans are defined and safe; existing caches still require strictly
increasing starts/nonempty documents. The standalone span helper accepts empty
inputs. This conservative protected-span rule is an explicit adaptation.

Prefix each transformed document with its direction ID. Concatenate those
documents, then pack payloads of L tokens for a context length L. Prefix every
row with the direction of its first payload document; internal document prefixes
signal subsequent document changes. The resulting L+1 row is shifted into L
inputs/targets. A row can have a redundant prefix when it starts at a document
prefix; record it rather than hide the overhead. Every continuation fragment
therefore has a direction marker in its context. Positions remain ordinary row
indices. Attention/document labels prevent crossing source-document boundaries.
Ignore targets that are direction IDs, padding or cross-document transitions;
original delimiters remain natural targets. No reverse-attention evaluator.

Pad a partial final row with the declared padding ID/document ID -1, and discard
an incomplete global batch of rows. Record all dropped natural/control tokens,
padding, and consumed prefixes. Document counts/row counts are length based and
constant across epochs, preserving the planned update horizon. Existing epoch
document/row shuffling rules remain explicit, with isolated CPU generators.

Enabled packing intentionally differs from the unmarked baseline; an efficacy
comparison also needs a matched packing/marker control under #18. This issue
does not attribute any score difference solely to reversal. FIM is separate.
Only portable Torch objectives are supported for enabled R2L. Expose loader
accounting in recorded results, clearly counting yielded batches rather than
certifying successful optimization. Checkpoints alone do not resume epoch/order.

## Frozen acceptance rules

- Hand-enumerated documents show exact reversed content, fixed protected-token
  positions, unchanged original multiset, correct forward/reverse prefixes and
  no cross-document reversal. Cover empty helper input, one-token/all-protected
  documents, long documents/continuation rows and invalid cache/control IDs.
- Independently enumerate packed L+1 rows, shifted targets, document IDs, ignored
  controls/padding/cross-document edges, positions, partial-row padding and
  incomplete-global-batch truncation. Compare exact tensors and token ledgers.
- Same seed/epoch/doc ID gives the same choice despite global RNG/evaluation;
  epochs have independent streams and ranks shard one coherent global stream.
  None versus probability zero must have exact data/order/RNG parity in training
  and evaluation. Enabled evaluation must equal the original unmarked loader.
- Verify CE and document-aligned MTP losses/logit gradients against scalar FP64
  enumeration with rtol=1e-10, atol=1e-12. For enabled R2L, use document MTP so
  auxiliary offsets do not cross source docs or predict direction IDs. Preserve
  upstream_flat elsewhere; its cross-document policy is not changed globally.
- JSON/DataSpec/legacy round trips, checkpoint vocabulary/weights/mapping metadata
  round trip, invalid IDs/rates/backends and corruption protection checks pass.
  All existing recipes/defaults stay unmodified; run the complete offline suite.
- Record natural raw unique tokens separately from original tokens retained or
  dropped by packing, natural input presentations, control input presentations,
  padding presentations, valid natural targets and auxiliary predictions.
  Input roles must partition every input position exactly. Ledger totals must
  agree with actual yielded batches and saved run counts; stop early counts only
  yielded batches and states that limitation.
- Freeze four authored-text protocols (unmarked probability-zero baseline and
  50% R2L, each with CE/document MTP) plus a hash-bound manifest before saved
  runs. Extend the common ASCII vocabulary consistently to 259 IDs: forward256,
  reverse257, padding258; protect natural newline10. Model/data/splits/seed42,
  optimizer/schedule/evaluator/checkpoint choice otherwise fixed. Use CPU FP32
  Torch/SDPA, one thread, six epochs, batch2/accumulation2, context16, width32,
  depth2. Packing yields a different recorded update horizon between policies;
  do not claim a matched-update or matched-compute effectiveness comparison.
- Run only enabled CE/50% and enabled MTP/50% as bounded readiness diagnostics,
  each within a 60-second boundary-checked wall budget and its complete schedule.
  Require finite results and final **clean forward next-token training CE** below
  initial clean forward training CE. Never use reverse/auxiliary objective loss
  as evidence of better forward prediction. No held-out advantage is required.
  Verify every protocol/checkpoint/artifact hash and the role-count identities.

Any replacement diagnostic or changed tolerance needs a new version before
execution. #3/#18 own GPU/distributed/compiled/FP8 validation and benchmark
effectiveness; no costly campaign is authorized here.
