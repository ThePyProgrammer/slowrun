# NanoGPT Slowrun literature review and research opportunities

Reviewed on 29 November 2026 against local commit `93174577c98a1ca66611522c5e7334b8a2082400`.

Implementation work is organized in the [execution plan](research_execution_plan.md) and [parent roadmap issue](https://github.com/ThePyProgrammer/slowrun/issues/1).

There are useful gaps beyond the techniques already collected here. For Tiny Track, the strongest first experiments are the lightweight head mixing used by Slowrun's IHA submission, stochastic depth, and inexpensive input corruption. For a longer compute budget, masked-input regularization and joint tuning of model size, epochs, regularization, and ensemble size have the strongest direct relevance. Distillation on perturbed inputs is an interesting November result, but transferring it to a teacher trained exclusively on the permitted corpus remains an open experiment.

This review prioritizes 2025–2026 papers, including October and November 2026 work, and compares their mechanisms against the library, archived scripts, and notebooks. “Missing locally” describes executable functionality in this checkout. It does not establish that an idea is globally novel or has never been attempted by another Slowrun participant. Priorities below are judgments about experimental value, not predicted leaderboard gains.

## Task scope and existing coverage

Slowrun fixes training data at 100M FineWeb tokens. Tiny allows one 8×H100 node for 15 minutes; the other tracks provide one hour, two hours, or an unlimited-compute setting with a stated practical upper bound. The budget changes which methods are worth trying. [Official task and track definitions](https://github.com/qlabs-eng/slowrun#nanogpt-slowrun).

The repository already covers the main Tiny Track mechanisms. These should be controls or building blocks, rather than proposed as new additions:

| Mechanism | Local evidence | Status relevant to this review |
| --- | --- | --- |
| SwiGLU, weighted U-Net skips, value projections, head gates, partial RoPE, key shifts, learned XSA | [specs](../src/slowrun/specs.py), [attention and blocks](../src/slowrun/nn/transformer.py), [topology](../src/slowrun/models/topology.py) | Implemented |
| Shared-weight recurrence and a transition to additional passes | [topology](../src/slowrun/models/topology.py), [Trainer](../src/slowrun/training/trainer.py) | Implemented; does not cover every possible sharing pattern |
| Shared-head MTP with annealing and optional FP8 execution | [objectives](../src/slowrun/training/objectives.py), [FP8 backend](../src/slowrun/backends/fp8.py) | Implemented; portable and fused paths have different contracts |
| Muon/AdamW and row equilibration before orthogonalization | [optimizer](../src/slowrun/training/optim.py), [optimizer config](../src/slowrun/training/config.py) | MuonEq-R's row-normalization mechanism is already available through `row_equilibrate=True` |
| Weight-decay schedules, EMA, late weighted parameter averages | [Trainer](../src/slowrun/training/trainer.py), [averaging](../src/slowrun/training/averaging.py) | Implemented |
| First-order support/query meta-gradient training | [Trainer](../src/slowrun/training/trainer.py), [temporary adaptation](../src/slowrun/training/meta.py) | Implemented |
| Document shuffling and boundary-aware batches | [loaders](../src/slowrun/data/loaders.py), [document batches](../src/slowrun/data/document_batches.py) | Implemented |
| Strided document evaluation and temporary LoRA TTT | [document evaluator](../src/slowrun/evaluation/documents.py), [adapters](../src/slowrun/training/adapters.py) | Implemented; changes evaluation behavior |
| Probability mixtures of trajectory averages | [soup tracking](../src/slowrun/training/soup.py), [mixture evaluation](../src/slowrun/evaluation/mixtures.py), [frozen profiles](../src/slowrun/recipes/) | Implemented; general ensemble search and compute allocation remain separate gaps |
| Nonzero output-projection initialization | [initialization spec](../src/slowrun/specs.py), [model initialization](../src/slowrun/models/gpt.py) | Already expressible with `zero_outputs=False` |

MuonEq-R is therefore not a missing optimizer idea. Its paper describes normalization before finite-step orthogonalization, which is precisely where the local switch acts. Exact numerical equivalence to an upstream distributed implementation is a separate question. [MuonEq, 30 March 2026](https://arxiv.org/abs/2603.28254).

The older [current notebook](../notebooks/tiny_track_current.ipynb) already mentions several methods from other tracks, including IHA and distillation. Those descriptions do not implement the methods. Conversely, its MuonEq-R experiment does have executable support.

## Research shortlist

The ordering separates inexpensive Tiny experiments from ideas whose extra computation is easier to justify in longer tracks.

| Direction | Local implementation gap | Best initial setting | Evidence and priority |
| --- | --- | --- | --- |
| Slowrun IHA variant | Head mixing in the Q/K/V projections | Tiny | High priority; successful in other Slowrun tracks |
| Stochastic depth | Randomly suppress complete block updates | Tiny | High priority; successful in the one-hour track |
| Random replacement and sequence transformations | Training-time corruption and direction/FIM policies | Tiny pilot, then longer | High research value; interaction with MTP needs testing |
| Masked-input regularization | Additional CE pass on corrupted context | Longer tracks | Highest-priority new objective family |
| Hyperparameter transfer and compute allocation | Fit and select size/epoch/ensemble configurations | All budgets | Highly relevant recent work on the same corpus budget |
| Attention-window scheduling | Change active windows during training | Tiny and two-hour | Moderate implementation cost; existing Slowrun precedent |
| Same-corpus distillation and perturbed teachers | Teacher training, KL objective, perturbations | Longer tracks | Promising; teacher provenance and total cost are decisive |
| Entropy-guided input dropout | Token scores and scheduled targeted corruption | Longer pilot | Interesting October result; transfer from continued pretraining is uncertain |
| Functional-SAM | Functional curvature objective and perturbation update | Longer pilot | Relevant generalization research, with substantial integration cost |
| Sparse training | Parameter masks, sparse updates, optimizer handling | Separate research branch | Relevant repeated-data evidence; larger engineering commitment |

### Lightweight head mixing from the Slowrun IHA submission

The February IHA paper introduces cross-head interaction through pseudo-heads. The practical first port should follow Slowrun's much simpler accepted implementation: learned head-mixing matrices are fused into Q/K/V projection weights. This is a specific parameterization, not a literal implementation of every mechanism in the paper. [IHA paper](https://arxiv.org/abs/2602.21371), [accepted Slowrun implementation](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py).

The historical one-hour entry moved from 3.222 to 3.214, and the two-hour entry from 3.203 to 3.197. These are cumulative submission results, not guaranteed isolated effects on this library. [Official histories](https://github.com/qlabs-eng/slowrun#world-record-history).

Locally, attention projects Q/K/V independently and then applies RoPE, normalization, key shifts, attention, XSA, and gates. It has no learned head-mixing matrices. A port needs an explicit choice about where mixing occurs and how its parameters are optimized. It must also preserve GQA dimensions and the value-residual path.

**Proposed first experiment:** introduce the upstream lightweight parameterization with identity initialization, preserve the current recipe, and compare paired seeds. Because unrestricted projection matrices already exist, treat gains as a possible optimization/parameterization benefit; do not assume the small port adds the full expressive power claimed for pseudo-head IHA. Check its overhead on the actual GPU path.

### Stochastic depth

The local decoder always executes and adds both residual branches. Attention dropout is present, but random suppression of an entire block update is absent.

The upstream implementation uses a drop probability that increases with layer depth. Its compile-friendly path computes the block and then blends its update with the identity, so it does not automatically save attention or MLP computation. The one-hour history lists a move from 3.230 to 3.227 after adding stochastic depth. [Source implementation](https://github.com/qlabs-eng/slowrun/blob/bd719090f61d88659bc21e9d7b2e69f781231e75/train.py), [record history](https://github.com/qlabs-eng/slowrun#limited-compute-track-1-hour).

**Proposed first experiment:** sweep a small maximum drop rate, such as 0.025, 0.05, and 0.1, with all blocks active at evaluation. Specify whether masks are resampled across recurrent passes. U-Net activation storage and residual/anchor mixing make a precise definition of the dropped update important. Begin with the source behavior before exploring other conventions.

### Input corruption and sequence transformations

Chen et al. study random token replacement, masking, reversed prediction, FIM, and target offsets under repeated-data training. Their setup uses roughly 150M parameters, 75M unique tokens, AdamW, and weight decay 0.033. Random replacement is the strongest individual method in their experiments. These conditions differ materially from the current strongly regularized Muon recipe. [Data Augmentations for Data-Constrained Language Model Pretraining, 15 June 2026](https://arxiv.org/html/2606.16246v1).

An especially useful result is that token noise combined with target offsets can interfere, whereas reversed prediction and offsets can work well together. Their offset task is conditioned on a control token and differs from this library's simultaneous shared-head MTP. This motivates testing the interaction, rather than assuming it transfers directly. [Combination experiments](https://arxiv.org/html/2606.16246v1#S4.SS5).

The loaders currently shuffle and pack documents; they do not provide training corruption, reversed prediction, or FIM. **Proposed first experiment:** compare 0%, 5%, and 15% random replacement with clean labels, both with and without MTP. Keep document delimiters intact. Use a single corrupted training pass for the cheap pilot; retain the clean baseline as its own control. Reverse/FIM experiments require consistent target shifting and control-token semantics, followed by ordinary left-to-right evaluation.

### Masked-input regularization

Xu et al. add a second causal next-token loss on masked context:

```text
loss = CE(clean inputs, clean targets)
     + lambda * CE(masked inputs, clean targets)
```

Their June paper tests the method on top of strong regularization across 72M–1.4B parameters. At 257M parameters on 100M DCLM tokens, validation loss moves from 3.422107 to 3.404833. Selected settings sample the masking rate from 0 to 0.5 with `lambda=0.4`. It requires an additional training pass; this result does not imply a gain under Tiny's fixed time. [Paper, revised 9 June 2026, sections 3.2 and A.7–A.8](https://arxiv.org/html/2606.06888v2).

Only CE and MTP are built-in objective families here. **Proposed experiment:** add an independently controlled corruption branch with unchanged targets and the same causal/document masks. Start with CE before combining it with MTP or meta-gradients. Compare at matched updates and matched wall time. Keep the paper's sum-of-losses convention explicit because renormalizing it changes the effective optimization scale.

### Hyperparameter transfer and compute allocation

Baron et al.'s 27 October paper is unusually relevant: Muon training on 100M FineWeb tokens, with joint choices over parameters, repetitions, and ensembles. Its recipe improves loss by over 0.15 nats relative to prior scaling prescriptions; that is not a claimed improvement over this repository's `tiny_current` result. It fits transfer rules for learning rate and weight decay and combines independent runs with snapshot ensembles. [Improving Data-Constrained Scaling with Hyperparameter Transfer and Ensembling](https://arxiv.org/html/2610.37842v1).

Existing specs expose many of the individual knobs, and probability mixtures already exist. The missing capability is systematic allocation and calibration: selecting how much budget to spend on one model, additional epochs, or independent trajectories. The paper's coefficients depend on its optimizer parameterization, schedules, and batch accounting. [Author implementation](https://github.com/qlabs-eng/data-constrained-scaling).

**Proposed experiment:** construct a modest ladder of model sizes and epoch counts, tune LR and decay together, then compare one larger model with several smaller independent models under the same measured budget. Fit local trends before copying coefficients. For recurrent models, account for actual passes, attention, meta-gradient work, and teacher costs instead of relying only on a dense `6 × parameters × tokens` estimate. Compare independent trajectories with the existing single-trajectory mixtures.

### Attention-window scheduling

`WindowPattern` chooses static windows at model construction. Recurrence scheduling changes pass count, not attended context. There is no built-in training policy that progressively changes attention windows.

Slowrun's two-hour history includes context-window scheduling, with a reported move from 3.150 to 3.144. Its source exposes active short/long windows and a positional-scaling path. [Two-hour source](https://github.com/qlabs-eng/slowrun/blob/a51d5e0e90d53bc6c8988d24a7bc9971ffa710f3/two_hour/train.py), [history](https://github.com/qlabs-eng/slowrun#two-hour-track).

**Proposed experiment:** begin with a short-to-full attention-window schedule while preserving packed sequence length, global tokens per update, and the final evaluator. Changing sequence length as well would alter batch and schedule accounting. Measure whether any throughput gain compensates for reduced early context; do not assume window changes are free of compilation overhead.

### Same-corpus distillation and perturbed teachers

Sequential teacher/student training is absent from the library's objectives. EMA weights and probability mixtures do not train a student to match a teacher. Same-corpus chain distillation already has an accepted precedent in Slowrun's unlimited track. [Upstream distillation trainer](https://github.com/qlabs-eng/slowrun/blob/4eb2cce258b9edb97862f65349e130507d7c433c/unlimited/train.py).

The newer opportunity comes from Cai et al., submitted 8 November: perturb inputs early in distillation, then finish with ordinary distillation. On a tuned repeated-data baseline, the paper reports gains of 0.023 and 0.020 nats in two seeds. Teacher-side perturbation contributes substantially more than corrupting only student inputs. However, its teachers are pretrained SmolLM2/Qwen models; even its repeated-data experiment therefore does not establish learning exclusively from Slowrun's 100M tokens. [Perturbing Inputs Improves Pretraining Distillation, sections 3, 5, and 6](https://arxiv.org/html/2611.11598v1).

**Proposed experiment:** first train a teacher exclusively on the prescribed training corpus, then compare clean distillation with early noisy-teacher distillation. Keep teacher training and inference in the compute ledger. Using that restricted teacher is an adaptation of the paper whose benefit needs testing. Embedding perturbations also require a supported path into the model beyond integer token IDs.

Distillation is not guaranteed to improve the eventual loss floor. A July author report finds a trade-off between lower gradient variance and teacher bias, and recommends annealing distillation when seeking data-efficiency gains. This is a useful counterpoint to treating teacher targets as universally better supervision. [Han et al., July 2026 research report](https://seungjuhan.me/logit-distillation-pretraining/).

### Entropy-guided input dropout

EntroDrop, published at EMNLP in October 2026, targets predictable tokens and increases corruption strength over training. It suppresses selected input embeddings using a vocabulary-mean embedding; it is not merely loss masking. Its experiments concern continued training of pretrained 0.6B–8B models on scarce domain data, with general-domain replay. [Entropy-Guided Token Dropout, sections 3 and 4](https://aclanthology.org/2026.emnlp-main.902.pdf).

The library has a generic loss mask but no input-corruption policy or entropy-score cache. **Proposed experiment:** compare targeted corruption with random corruption at the same realized masking rate. Generate scores from an early model trained only on the permitted corpus and charge that scoring pass to the budget. This departs from the paper's pretrained-base setup, so assess it as a transfer hypothesis. Preserve uncertainty about from-scratch FineWeb performance rather than importing its domain-adaptation gains.

### Functional sharpness regularization

Singh et al. find that ordinary SAM can hurt language modeling even with additional compute. Their Functional-SAM and preconditioned variants aim to avoid improvements in apparent sharpness that come mainly from manipulating logits. [Avoiding spurious sharpness minimization broadens applicability of SAM, February 2025](https://arxiv.org/html/2502.02407v1).

The existing meta-gradient path takes a temporary descent step on support data before computing query gradients. That is a different update from adversarial sharpness perturbation or Functional-SAM. **Proposed experiment:** test a faithful Functional-SAM variant on a longer-budget baseline, initially without meta-gradients. Compare equal compute, not only equal steps, and check interactions with softcapped logits and Muon.

A May 2026 SAM paper focuses on retaining capabilities through later fine-tuning and quantization. That evidence is useful for robustness but does not directly establish lower Slowrun validation CE. [Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting](https://arxiv.org/abs/2605.02105).

### Sparse training under repeated data

Wu et al. explicitly study parameter sparsity under limited unique data and repeated training. Their ICML 2026 work reports delayed saturation from repetitions and distinguishes loss-optimal sparsity from compute-optimal sparsity. [When Data Is Scarce: Scaling Sparse Language Models with Repeated Training](https://proceedings.mlr.press/v306/wu26bl.html).

There is no built-in sparse parameter/update policy here. Recurrence shares weights; it does not enforce parameter sparsity. **Proposed experiment:** test a small set of fixed sparsity levels on a separate branch before considering dynamic masks. Define how Muon's dense orthogonalized updates interact with masks and whether sparsity is preserved after each update. Masked dense matrix multiplication should not be credited with sparse-kernel speedups. This is a substantial project, below the earlier candidates for near-term Tiny work.

## Directions to keep below the first experiments

| Direction | Reason to defer |
| --- | --- |
| Hybrid GatedDeltaNet/Kimi Delta Attention | Missing locally, but already explored in [upstream research](https://github.com/qlabs-eng/slowrun/tree/main/research/hybrid_attn). Treat as an architecture and kernel project, not an unexplored Slowrun idea. |
| Universal Transformer sharing across depth | Upstream has [a research implementation](https://github.com/qlabs-eng/slowrun/tree/main/research/universal_transformer). Local recurrence does not reproduce its separate shared encoder/decoder weights and per-depth state, but simple recurrence itself is already covered. |
| Neural cellular automata pre-pretraining | The [paper was revised 11 November](https://arxiv.org/abs/2603.10055), but [Slowrun PR #63](https://github.com/qlabs-eng/slowrun/pull/63) already explores it. The discussion questions whether its comparison isolates the NCA contribution; synthetic-data accounting also needs an explicit protocol. |
| JEPA latent prediction | Missing locally but already present in [exploratory PR #95](https://github.com/qlabs-eng/slowrun/pull/95), whose partial run does not demonstrate a record improvement. |
| Replacing the model with a diffusion LM | The June MIR paper motivates extracting useful corruption regularization into the existing causal model first. A full replacement also changes training and likelihood evaluation. |
| Replacing attention with a spiking model | [URCHIN, September 2026](https://arxiv.org/abs/2609.13899), is a BabyLM architecture result; it supplies much less direct evidence for this NanoGPT/FineWeb setting than the shortlist. |
| Generic second-order optimizer search | Local implementation is limited, but upstream already reports testing SOAP and MAGMA against Muon. Begin with a concrete newer hypothesis rather than assuming expensive updates improve generalization. [Original optimizer comparison](https://github.com/qlabs-eng/slowrun#initial-baseline-approach-022626). |

## Proposed experimental sequence

For a **Tiny Track campaign**, start with three separate additions: lightweight IHA mixing, stochastic depth, and random input replacement. Use the current model as a common baseline. Test the corruption/MTP interaction explicitly, then combine only changes that survive individual comparisons. Explore attention-window scheduling after GPU timing is reliable.

For **longer-budget research**, begin with a joint LR/decay/size/epoch baseline study and MIR. Follow with same-corpus distillation and its perturbed-teacher variant. EntroDrop and Functional-SAM are appropriate second-stage studies; sparse training is a separate engineering investment.

An initial corruption pilot can use this small factorial design:

| Axis | Proposed values |
| --- | --- |
| Corruption | None; 5% random replacement; 15% random replacement |
| Auxiliary objective | CE only; current MTP schedule |
| Repetition | Current complete schedule, including warmdown |
| Seeds | One paired seed for screening; repeat promising settings with at least three paired seeds |
| Evaluation | Identical clean next-token evaluator and final-candidate policy |

Use training-only calibration data when choosing hyperparameters or mixture members, and reserve untouched evaluation data for final reporting. Reducing the optimization corpus to create calibration data changes the experiment and should be recorded. Report all seed results and the difference from the paired baseline, not just the best checkpoint or seed. Maintain consistent provenance and scoring rules across the campaign.

The generic Trainer remains single-device, while the archived scripts provide their own GPU/distributed execution. The optional GPU paths exist but still need hardware validation; the distinction is documented in the [testing guide](tiny_track_testing.md). A new research component can be tested locally, but a credible 15-minute claim needs a measured eight-GPU runner and matching data, optimizer, precision, global batch, schedules, and evaluator.

For every result, retain unique training tokens, repeated token presentations, optimizer updates, wall time, recurrence passes, teacher costs where relevant, and checkpoint-selection policy. A gain at equal updates can disappear at equal time. Treat paper results and historical leaderboard deltas as motivation for these experiments, not as measured improvements in this checkout.
