# Tiny Track notebooks

Start with [tiny_track_composable.ipynb](tiny_track_composable.ipynb) for the
library workflow. It installs `slowrun` and its dependencies from the public
[`ThePyProgrammer/slowrun`](https://github.com/ThePyProgrammer/slowrun) repository,
then imports the builder, recipes, data preparation, Trainer, evaluation, and
checkpoint APIs. It verifies the imported package's Git revision and location.
Use a Python 3.12+ Jupyter or Colab kernel.

The installation pins published library commit
`d9e6262c39b0cc2f72a27e4bf9aa2c5018efb7f6`. This is separate from the archived
upstream model-source commit recorded in `recipes.tiny_current.source`. Update
the pin deliberately when adopting another published library version. Setup
preserves an existing PyTorch installation with a pip constraint; a conflict with
the package's declared requirements needs a compatible kernel, rather than
silently replacing the runtime's CUDA build or ignoring dependencies.
In a dedicated runtime, `PRESERVE_TORCH=False` instead lets pip resolve PyTorch
with the other dependencies; restart the kernel afterward.

Run cells in order. Defaults exercise a small CPU/GPU synthetic experiment,
including both recurrent probe stages, training, clean next-token evaluation,
EMA/late-average comparisons, and checkpoint loading. Synthetic metrics are
execution checks. FineWeb preparation, GPU study sizes, sampling, paired-seed
MuonEq-R runs, and artifact downloads have explicit controls. FineWeb preparation
reserves the complete canonical validation prefix before collecting training
tokens, even for a smaller study; GPT-2 tokenizer assets may download on first use.

Each run saves `config.json`, `history.json`, `result.json`, and separate final
candidate checkpoints under a new directory in `runs/tiny_current_study/`.
The config includes package/source revisions, resolved specs, data identity, and
runtime information. The reported selected candidate is chosen from final live,
EMA, and recency-weighted weights on the reported validation set; it is an
exploratory selection, not an independent holdout result. Epoch live metrics are
logged, but intermediate epoch checkpoints are not saved by this template.

The older [tiny_track_current.ipynb](tiny_track_current.ipynb) remains an independent,
self-contained study reference with a guarded upstream launch path. Its model
maps to the existing `tiny_current` recipe, so the new template adds no duplicate
catalog recipe. It retains the library recipe's BF16 RoPE cache and stabilized
XSA instead of the older notebook's FP32 cache and earlier XSA denominator. Its
smoke dimensions are smaller; the T4/L4/A100 candidate dimensions follow the older
notebook. Both the notebook and its run artifacts identify the portable study
protocol explicitly.

Before comparing results, read [building GPTs](../docs/building_gpts.md) and the
[Tiny Track testing guide](../docs/tiny_track_testing.md). The single-device
template does not establish the distributed runner's throughput or validate
Hopper FA3/FP8 execution. Keep `runs/` and token caches outside version control;
save artifacts elsewhere before a hosted session ends.

Validation: the pinned public package was installed into an isolated directory,
its declared runtime requirements were checked against the test environment,
and the notebook cells completed the default 24-update synthetic CPU run. Both
recurrence probe stages, all final candidate types, checkpoint loading, sampling,
a shortened paired MuonEq-R comparison, and disabled-training cells were checked.
Notebook schema, code-cell syntax, and local documentation links were also
validated. FineWeb preprocessing and the GPU study presets were not run as part
of this validation.
