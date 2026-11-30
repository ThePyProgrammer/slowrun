# Document-local FIM contract (version 1)

Recorded before implementation or saved diagnostics for issue #8. Baseline main:
`e9941fa92eced0c90800a9d8cd646c087f0ad11b`. The complete study protocols will bind
the clean implementation revision before diagnostic model allocation.

## Source review and chosen semantics

References: [Chen et al., arXiv:2606.16246v1, section 2.2](https://arxiv.org/html/2606.16246v1)
and the authors' [apply_fim_augmentation in model.py at ff8dafcc](https://github.com/michaelchen-lab/data-augmentations-for-pretraining/blob/ff8dafcc5602d155aa62d199486769c683cc6665/src/model.py).
The pinned implementation uses PSM `[fp,P,fs,S,fm,M]` and SPM
`[fp,S,fs,P,fm,M]`. In particular SPM still starts with fp; do not silently swap
to another FIM convention. Automatic pivots are two distinct uniform indices in
`[0,n)` sorted into a<b: prefix may be empty, middle/suffix are nonempty.
These conventions are source-traced; the implementation here is original code.

Add independent immutable `FIMSpec` on `DataSpec.fim`, default None. Fields:
prefix/suffix/middle/forward/padding logical-vocabulary IDs (five distinct IDs),
psm_rate/spm_rate with sum <=1, protected natural IDs and seed. The forward ID is
an explicit library adaptation for unchanged short/ordinary fragments; it is not
the paper's forward format. Register all IDs in the tokenizer/model beforehand,
never use padded head slots or silently resize a checkpoint. Source caches must
contain none of the four inserted marker IDs. Recorded studies require zero byte
counts for all five controls. Checkpoint metadata preserves the mapping.

Both rates zero or None dispatches to the exact original loaders. Evaluation
always follows the original unmarked forward path. FIM and R2L cannot both be
enabled: no combined method is implicit. Reuse the DataSpec/build_batches,
accounting and recorded-study interfaces from #7, not reversal's packing rules.

For enabled training, split each source document into consecutive fragments of
at most context_length-3 natural tokens, before augmentation. Require context>=5.
Each transformed fragment fits in one context row, so the middle sees its prefix
and suffix rather than losing them at a row boundary. Do not cross source docs.
Strip protected leading/trailing delimiters when choosing the content body, then
reattach them unchanged around the permuted body. Fragments with an internal
protected token or fewer than two body tokens fall back to forward format.
Manual permutation helper permits 0<=a<=b<=n for defined empty segments, including
empty input; stochastic routing uses only the distinct source pivot distribution.

Use a stateless versioned SHA-256-derived 63-bit CPU generator keyed by seed,
epoch, original document ID and fragment index. One draw selects PSM/SPM/forward;
only selected eligible fragments draw pivots. All ranks use the same choices
before sharding; model/global RNG and evaluation cannot change them. Defaults:
psm_rate=0.25, spm_rate=0.25. These are probabilities among eligible fragments,
not a quota or guarantee of a useful middle-generation exercise.

PSM/SPM rows insert three markers. Forward/fallback rows insert the separate
forward marker. Retain every original fragment token exactly once before the
declared global-batch tail drop. Pad rows to context_length+1, shift labels after
transformation, retain row positions/document IDs, and ignore control/padding
targets. Original natural delimiters remain natural targets where causally
scorable; an initial delimiter without a preceding marker is an input only.
This differs from the author's training of control targets and truncation of
packed content. Track source preservation separately from valid target counts.

Keep complete global batches of rows and audit dropped fragments' natural/control
tokens. Row counts/update horizon are determined by source lengths, independent
of random routing. Document/row shuffle uses isolated epoch generators. Record
planned global layout separately from actual per-rank yielded natural/control/
padding inputs and targets; yielded data is not certified optimizer completion.

Require Torch objectives and document-aligned MTP for enabled transforms. Combined
corruption must explicitly protect all marker/padding/natural protected IDs;
no combined campaign is run or promoted here. Default evaluator/recipes and MTP
elsewhere remain unchanged. Positive FIM changes packing, vocabulary and overhead;
#18 needs matched controls before attributing effects to FIM.

## Frozen acceptance and diagnostic rules

- Hand-selected PSM/SPM pivots match literal sequences and shifted labels, with
  unchanged original content multiset, no document crossing or source mutation.
  Cover empty prefix/middle/suffix, empty helper input, singleton/short fragments,
  boundary delimiters, internal-protected fallback and invalid marker/split IDs.
- Independently enumerate rows, labels, doc IDs, positions, control/padding masks
  and incomplete-global-batch truncation. Input roles partition every position;
  raw original tokens partition retained/dropped rows before causal label masking.
- Same identity repeats choices despite unrelated RNG/evaluation; epochs differ,
  rank shards reconstruct the unsharded global sequence, and zero/None have exact
  training/order/RNG/evaluation parity. Enabled evaluation stays unmarked.
- Scalar FP64 CE/document-MTP loss/logit-gradient reference agrees at rtol=1e-10,
  atol=1e-12, including empty segments, controls, padding and original delimiters.
- JSON/legacy DataSpec, checkpoint shape/weights/mapping and protocol provenance
  round-trip. Invalid rates/IDs/context/backends/combined transform declarations
  fail explicitly. Run the complete offline CPU regression suite.
- Freeze four standalone CE protocols before any saved run: off, pure PSM, pure
  SPM and mixed FIM50 (0.25 PSM + 0.25 SPM). No reversal, corruption or MTP study
  is bundled. Common authored ASCII data/splits, explicit vocabulary261 with
  fp256/fs257/fm258/forward259/pad260, zero-byte controls, protected newline10,
  width32/depth2/context16, batch2/accumulation2, six epochs, seed42, common
  optimizer/schedule, CPU FP32 Torch/SDPA, one thread, fixed live checkpoint.
- Execute only FIM50 as one readiness diagnostic, with its complete finite
  schedule and 60-second boundary-checked wall budget. Require finite completion
  and final **clean unmarked forward next-token training CE** below initial clean
  training CE; report clean held-out CE/BPB separately. No held-out gain is
  required or claimed; transformed training loss is not forward evaluation.
- Recompute every protocol/checkpoint/artifact hash, verify actual checkpoint
  mapping, yielded role counts and runner counts. Publish all four full protocol
  envelopes plus actual results; distinguish unexecuted cells honestly.

Any changed acceptance tolerance or replacement diagnostic needs a new version
before execution. GPU/distributed/compiled/FP8 and Tiny effectiveness remain
#3/#18 work. Matched packing/marker controls and combined-augmentation experiments
are excluded from this implementation's effectiveness claims.
