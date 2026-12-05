# Validation evidence

Each topic keeps its measured notes in `README.md`, its preregistration in
`protocol.md` when present, and its recorded results/protocol envelopes in
`summary.json`/`matrix.json`. Plots live beside those records. Implementation
correctness, completed diagnostics and demonstrated benchmark gains are separate
claims; use each topic's limitations and linked GitHub issue for current status.

| Area | Topic / earlier record prefix | Evidence |
| --- | --- | --- |
| Foundation | `study_protocols` | [Reproducible study protocols](foundation/study_protocols/README.md) |
| Foundation | `code_readability` | [Maintained-code readability audit and regression evidence](foundation/code_readability/README.md) |
| Foundation | `offline_readiness` | [Draft roadmap capability and evidence matrix](foundation/offline_readiness/README.md) |
| Architecture | `iha` | [Lightweight head mixing](architecture/iha/README.md) |
| Regularization | `stochastic_depth` | [Block stochastic depth](regularization/stochastic_depth/README.md) |
| Data | `input_corruption` | [Protected input corruption](data/input_corruption/README.md) |
| Data | `r2l` | [Document-local right-to-left training](data/r2l/README.md) |
| Data | `fim` | [Fill-in-the-Middle training](data/fim/README.md) |
| Objectives | `mir` | [Masked-input regularization](objectives/mir/README.md) |
| Evaluation | `checkpoint_ensembles` | [Calibrated independent checkpoint ensembles](evaluation/checkpoint_ensembles/README.md) |
| Studies | `compute_allocation` | [Bounded allocation and local transfer](studies/compute_allocation/README.md) |
| Runtime | `attention_windows` | [Training attention-window schedules](runtime/attention_windows/README.md) |
| Objectives | `distillation` | [Same-corpus teacher/student distillation](objectives/distillation/README.md) |
| Objectives | `perturbed_teacher` | [Early perturbed-teacher controls](objectives/perturbed_teacher/README.md) |
| Objectives | `entropy_dropout` | [Cached entropy-guided input dropout](objectives/entropy_dropout/README.md) |
| Optimization | `functional_sam` | [Functional-SAM strategy and controls](optimization/functional_sam/README.md) |
| Architecture | `fixed_sparsity` | [Fixed projection sparsity and masked Muon](architecture/fixed_sparsity/README.md) |
| Runtime | `distributed_runner` | [Source-traced sharded runner: CPU evidence, H100 gate open](runtime/distributed_runner/README.md) |
| Runtime | `h100_preparation` | [Source preflight, FineWeb transfer, supervised launches and campaign budget guard](runtime/h100_preparation/README.md) |

Frozen JSON and image records were moved without changing their bytes. Embedded
paths describe the original validated layout: for example, the historical
`docs/validation/mir_protocol.md` now lives at
[`objectives/mir/protocol.md`](objectives/mir/protocol.md). The table maps earlier
filename prefixes to current folders. Do not rewrite frozen records or hashes
just to change navigation. GitHub links pinned to earlier revisions continue to
refer to the files at those revisions.

New evidence belongs under `<area>/<topic>/`, with a row added to this index.
See [the execution plan](../research_execution_plan.md) for dependencies and
[the testing guide](../tiny_track_testing.md) for benchmark requirements.
