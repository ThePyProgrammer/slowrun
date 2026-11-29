# Tiny Track source collection

Original model architecture and training scripts from the [Q Labs Slowrun Tiny Track](https://github.com/qlabs-eng/slowrun), collected as a reference for extracting reusable techniques into this project's library.

The 15 numbered directories cover every entry in the [Tiny Track leaderboard at commit `ee822184ef48d5dc7390f717fe61ae4df32f0526`](https://github.com/qlabs-eng/slowrun/blob/ee822184ef48d5dc7390f717fe61ae4df32f0526/README.md#tiny-track-15-minutes). Each contains the unmodified `tiny/train.py` from the commit linked by that entry, its original MIT license, and its matching `cuda_kernels.py` when imported. These are cumulative snapshots, including changes to training and optimization as well as architecture.

| Record | Script | Change listed upstream | Val loss | Date |
| --- | --- | --- | --- | --- |
| 1 | [Baseline](01_baseline/train.py) | 300M transformer, weight decay 0.8, dropout 0.1 | 3.428 | 2026-03-02 |
| 2 | [SwiGLU](02_swiglu/train.py) | SwiGLU activation | 3.410 | 2026-03-02 |
| 3 | [U-Net](03_unet/train.py) | U-Net architecture | 3.395 | 2026-03-03 |
| 4 | [Attention gating](04_attention_gating/train.py) | Gating per attention head | 3.385 | 2026-03-04 |
| 5 | [Warmdown](05_warmdown/train.py) | Updated warmdown ratio | 3.383 | 2026-03-06 |
| 6 | [Partial RoPE and key offset](06_partial_rope_key_offset/train.py) | Half truncated RoPE, partial key offset, residual lambdas to 1.1 | 3.374 | 2026-03-06 |
| 7 | [Weight decay schedule](07_weight_decay_schedule/train.py) | Weight decay schedule | 3.365 | 2026-03-15 |
| 8 | [EMA](08_ema/train.py) | EMA parameter averaging | 3.353 | 2026-03-18 |
| 9 | [SWA](09_swa/train.py) | Stochastic Weight Averaging | 3.345 | 2026-04-01 |
| 10 | [Document shuffling](10_document_shuffling/train.py) | Document-level shuffling | 3.332 | 2026-04-24 |
| 11 | [Learnable XSA](11_learnable_xsa/train.py) | Learnable exclusive self-attention | 3.329 | 2026-06-07 |
| 12 | [Recurrence](12_recurrence/train.py) | 2x recurrence | 3.324 | 2026-06-07 |
| 13 | [FP8 MTP and full XSA](13_fp8_mtp_full_xsa/train.py) | FP8 multi-token prediction and full-layer XSA | 3.315 | 2026-06-08 |
| 14 | [Merged recurrence](14_recurrence_merged/train.py) | Merge 2x recurrence with latest changes | 3.307 | 2026-06-14 |
| 15 | [Meta-gradient](15_meta_gradient/train.py) | First-order meta-gradient every step on the MLP matrices | 3.295 | 2026-09-05 |

[current/train.py](current/train.py) and its CUDA helper preserve upstream `tiny/` at the same pinned commit. This version includes an XSA numerical stability fix after record 15; it is a separate snapshot with no additional leaderboard score. Its license is [LICENSE](LICENSE).

Additional snapshots preserve the head commits of the three requested pull requests. All three were open and unmerged when collected; their results below are reported by the authors.

| PR | Scripts | Technique | Reported val loss |
| --- | --- | --- | --- |
| [#105](https://github.com/qlabs-eng/slowrun/pull/105) | [Training](pr_105_holdout_soup/train.py), [CUDA kernels](pr_105_holdout_soup/cuda_kernels.py), [soup configuration](pr_105_holdout_soup/soup.json) | Holdout-selected probability mixture of 19 trajectory averages | 3.2723 |
| [#102](https://github.com/qlabs-eng/slowrun/pull/102) | [Training](pr_102_posthoc_soup/train.py), [CUDA kernels](pr_102_posthoc_soup/cuda_kernels.py), [soup configuration](pr_102_posthoc_soup/soup.json) | Uniform probability mixture of six trajectory averages | 3.2843 |
| [#67](https://github.com/qlabs-eng/slowrun/pull/67) | [Training](pr_067_varlen_ttt/train.py), [evaluation](pr_067_varlen_ttt/eval.py), [data preparation](pr_067_varlen_ttt/prepare_varlen_data.py) | Document shuffling, variable-length attention, strided evaluation, and LoRA test-time training | 3.272587 with TTT |

PRs #105 and #102 have identical training and CUDA source files; their different `soup.json` files define the respective mixtures. Each configuration is kept beside its training script, as expected by the upstream loader. PR #67's evaluation script imports its sibling `train.py`; the root-level upstream `prepare_varlen_data.py` is also collected in that directory. Each PR directory includes its source commit's MIT license. PR #67 changes evaluation and performs additional test-time training, so its TTT result is not directly comparable to the leaderboard's standard evaluation.

[manifest.json](manifest.json) records the source commit, original URL, SHA-256 hash, contributors, and reported results for each snapshot. Its `pull_requests` entries also record the PR URL, head repository, base commit, and collection-time PR status. The directory numbers follow leaderboard order, so adjacent scripts can be compared to study how the implementations changed.

These are full upstream training programs with argument parsing and execution at module scope. Importing them can initialize CUDA or start training. They expect the upstream GPU environment, dependencies, prepared data, and distributed launch configuration (the track uses 8 H100 GPUs). Consult the upstream repository at each source commit for its setup instructions; the existing project dependencies alone do not supply the full training environment. The source files retain upstream paths in their usage examples. Training has not been run as part of this collection.
