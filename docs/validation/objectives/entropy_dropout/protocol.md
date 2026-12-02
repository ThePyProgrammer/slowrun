# Cached entropy-guided dropout contract (version 1)

Recorded 2026-12-01 before implementation/saved training for issue #15.
Baseline main: `93ffaf53e35e5a9ac8742338595cb7cd233ee521`.
Dependencies #2/#6 are complete; #14 supplies the embedding API.

Source: [Wang et al., EMNLP2026, section3/equations1–4 and appendixA.4](https://aclanthology.org/2026.emnlp-main.902.pdf).
Retain predictive distribution entropy, frozen mean-vocabulary replacement and
sigmoid curriculum. Adaptations: same-corpus scorer rather than pretrained base,
fixed corpus-level quantile rather than per-sequence percentile, and an exactly
count-matched random-mask control rather than unmatched Bernoulli masks. No claim
of reproducing domain adaptation, replay, paper gains or from-scratch transfer.

## Scoring, alignment and cache

Use a completed plain-CE fixed-live eager CPU FP32 SDPA TeacherArtifact as the
same-corpus scorer descriptor, without teacher distillation during student runs.
Verify completed protocol/result/checkpoint/manifest and actual train/tokenizer/
byte-table identities. Reject entropy-regularized scorers/teacher chains.
Score training documents only, preserving original flat source positions.
For each document, process consecutive nonoverlapping input chunks of at most
context_length tokens, excluding the last token as an input when unnecessary.
Output at chunk position t supplies H(p(next | chunk prefix through t)) to the
following original token's source position. Document-first tokens have no prefix
and score -1 (ineligible); no invented BOS. Context resets at chunk boundaries;
this source-document scoring context differs from later shuffled packed rows.
Cache this exact policy/version, vocabulary/context, full DataSpec/packing,
scorer artifact, full training split and byte-table identities, tokens/boundaries,
entropy tensor and file/manifest hashes. Any changed source/checkpoint/tokenizer/
packing/context/split/transform fails validation. Transforms and non-document-aware
packing are excluded. Training-only opt-in source_indices follow the existing
document and row shuffles without changing labels, counts or the default loader.

Entropy uses all real-vocabulary probabilities, H=-sum(p log p), in nats. Never
substitute gold-token CE. Source indices, tokens and document IDs must agree with
the cache at each active batch; loss_mask/labels never decide input eligibility.

## Dropout and supported runtime

Add defaultNone TrainingSpec.entropy_dropout. Positive max_rate requires a verified
cache; zero strength bypasses cache loading, mean computation and all random draws.
Fixed replacement is the detached initial student's logical-vocabulary embedding
mean, including real protected IDs but excluding padded rows, before input norm.
It remains static throughout training, outside parameters/state mutation.
Eligibility: scored source position, nonprotected original token, document ID>=0.
Target gate: entropy <= torch.quantile(eligible cached train entropies, fraction),
linear interpolation; tied scores all pass, so realized gate size may exceed the
fraction. Fraction0 bypasses all masks; no per-row future-score ranking.

For original attempted update j in [0,N), f=j/(N-1), or0 if N=1;
upper=max_rate*sigmoid(sharpness*(f-midpoint)). Defaults fraction0.5,
midpoint0.5,sharpness12. Sample one rate per microbatch uniformly in [0,upper),
then independent Bernoulli trials on eligible low-entropy inputs. Random mode uses
exactly the same per-row realized mask counts, placing those masks uniformly over
all eligible inputs with a separate stream. Isolated CPU SHA256(seed,rank,update,
microbatch,substream) generators; no global RNG draws or label-based seeding.
max_steps does not shorten the original horizon. Clean evaluation bypasses policy.
CE targets/loss masks stay original; no target dropping or extra student forward.
Record upper/rate/gate/eligibility/selected counts, seeds/mask hashes, mean hash,
source/label hashes, preparation costs, source artifact and scorer/cache costs.
Initial scope: eager CPU FP32 SDPA/Torch CE only; no MTP/MIR/meta/distillation/
corruption/window schedules/data transforms/distribution/GPU/AMP/compile/resume.

## Frozen tests and diagnostic

Independent categorical entropy and ordering references; prefix/first-token/cache
alignment; mismatch/tampering rejection; fixed-mask mean replacement and gradient
reference; unchanged labels/metadata; exact zero-strength loss/gradient/update/RNG
parity (rtol0/atol0); schedule endpoints/center/early stop; deterministic matching
of targeted/random per-row counts; clean eval/scorer state preserved after errors.
General FP32 references use rtol1e-5/atol1e-6. Run the existing offline suite.

Freeze fresh scorer protocol plus all four complete student templates before any
training: clean CE, zero strength, targeted and matched random. Only actual scorer/
cache descriptor fields may be bound afterward; freeze all four full student
protocols before any student run. Use the existing authored ASCII diagnostic,
teacher/scorer width48/depth3/seed43; students width32/depth2/seed42;
vocab256/context16/heads4, six epochs, batch2/accumulation2,36 updates,
existing optimizer/schedule, fixed live, CPU FP32 SDPA one thread. Positive cells:
max_rate0.5/fraction0.5/midpoint0.5/sharpness12/seed1729/protected IDs empty.
60seconds per training run, shared360seconds covering scorer/cache and students;
budget checks at work boundaries, not preemption. Initial preparation and final
serialization/hashing separately timed; charge original scorer training plus full
cache generation to each standalone positive method and once jointly. Random
control also uses the cache for exact count matching. No post-result tuning.

Require all five cells complete36 finite applied updates with final clean training
CE below initial; identical original presentations/target counts; exact clean/zero
histories/weights/reports; per-row targeted/random counts equal and targeted masks
within their gate; unchanged scorer/checkpoint; all recorded hashes valid. Publish
all clean report CE/BPB and actual times with no winner selection or gain criterion.
Equal update horizon/time ceilings do not imply iso-wall production comparison.
Negative results may complete this portable scope. Parent #1 and campaigns #3/#18
remain open; no GPU campaign, full paper reproduction or positive gain is implied.
