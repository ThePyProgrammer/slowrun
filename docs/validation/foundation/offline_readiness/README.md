# Slowrun capability and evidence matrix

Draft closeout evidence for the [research roadmap #1](https://github.com/ThePyProgrammer/slowrun/issues/1).
Each linked record identifies its validated revision, test or diagnostic
configuration, limits and retained artifacts. The portable evidence uses
independent comparisons, invariant checks and short authored-text runs as
specified by each implementation issue.

| Issue | Implemented capability and portable evidence | Target hardware and live evidence |
| --- | --- | --- |
| [#2](https://github.com/ThePyProgrammer/slowrun/issues/2) | [Frozen protocols and study artifacts](../study_protocols/README.md) | Infrastructure used by #37 and #18 |
| [#3](https://github.com/ThePyProgrammer/slowrun/issues/3) | [Source-traced distributed runner, two-rank Gloo and independent CPU optimizer replay](../../runtime/distributed_runner/README.md) | Eight-H100 evidence pending in #37 |
| [#4](https://github.com/ThePyProgrammer/slowrun/issues/4) | [Opt-in IHA projections and optimizer roles](../../architecture/iha/README.md) | First-wave candidate pending in #18 |
| [#5](https://github.com/ThePyProgrammer/slowrun/issues/5) | [Stochastic-depth masking and recurrence/skip contracts](../../regularization/stochastic_depth/README.md) | First-wave candidate pending in #18 |
| [#6](https://github.com/ThePyProgrammer/slowrun/issues/6) | [Protected input corruption and CE/MTP controls](../../data/input_corruption/README.md) | First-wave candidate pending in #18 |
| [#7](https://github.com/ThePyProgrammer/slowrun/issues/7) | [Document-local reverse training and marker accounting](../../data/r2l/README.md) | Longer-budget effectiveness unmeasured |
| [#8](https://github.com/ThePyProgrammer/slowrun/issues/8) | [Document-local fill-in-the-middle and target accounting](../../data/fim/README.md) | Longer-budget effectiveness unmeasured |
| [#9](https://github.com/ThePyProgrammer/slowrun/issues/9) | [Two-pass masked-input regularization and clean CE curves](../../objectives/mir/README.md) | Longer-budget effectiveness unmeasured |
| [#10](https://github.com/ThePyProgrammer/slowrun/issues/10) | [Checkpoint ensembles with separate calibration and report scoring](../../evaluation/checkpoint_ensembles/README.md) | Longer-budget effectiveness unmeasured |
| [#11](https://github.com/ThePyProgrammer/slowrun/issues/11) | [Bounded allocation and local transfer diagnostic](../../studies/compute_allocation/README.md) | Transfer proposal missed the frozen CPU threshold; larger-scale effectiveness unmeasured |
| [#12](https://github.com/ThePyProgrammer/slowrun/issues/12) | [Training-window scheduling with fixed evaluation](../../runtime/attention_windows/README.md) | Longer-budget effectiveness unmeasured |
| [#13](https://github.com/ThePyProgrammer/slowrun/issues/13) | [Verified same-corpus distillation](../../objectives/distillation/README.md) | Longer-budget effectiveness unmeasured |
| [#14](https://github.com/ThePyProgrammer/slowrun/issues/14) | [Early teacher perturbation and matched controls](../../objectives/perturbed_teacher/README.md) | Longer-budget effectiveness unmeasured |
| [#15](https://github.com/ThePyProgrammer/slowrun/issues/15) | [Cached entropy dropout and matched random controls](../../objectives/entropy_dropout/README.md) | Longer-budget effectiveness unmeasured |
| [#16](https://github.com/ThePyProgrammer/slowrun/issues/16) | [Functional-SAM, ordinary-SAM and zero-radius controls](../../optimization/functional_sam/README.md) | Longer-budget effectiveness unmeasured |
| [#17](https://github.com/ThePyProgrammer/slowrun/issues/17) | [Fixed sparsity and active-capacity controls](../../architecture/fixed_sparsity/README.md) | Dense kernels and storage remain in use; sparse speed and live effectiveness unmeasured |
| [#37](https://github.com/ThePyProgrammer/slowrun/issues/37) | [CPU references and offline input preparation](../../../distributed_runner.md#prepare-without-gpus) | Immutable node protocol, actual-shape NCCL/FA3/FP8/compile checks and completed baseline pending |
| [#18](https://github.com/ThePyProgrammer/slowrun/issues/18) | [Two-rank CPU rehearsal for calibration selection, paired reporting and retry](../../../distributed_runner.md#prepare-without-gpus) | Frozen screening and paired confirmation pending #37 |

No H100 measurements or Tiny gains are recorded here. For final closeout, link
the actual hardware artifacts and paired results, including the code, data and
protocol identities, clean CE and BPB, timing, memory, failures and selection
cost. Keep the roadmap open while the hardware gate or campaign remains pending.
