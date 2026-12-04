# Readable tensor code

Use the pinned development tools in `pyproject.toml` and `uv.lock`. YAPF is the
single formatter; pycodestyle adds focused checks for operator/comma/keyword
spacing, semicolons and one-line suites. This choice supports spaces around
power operators, without running conflicting formatters. The initial rollout
uses YAPF 0.43.0 and pycodestyle 2.15.0, verified on 2026-12-02.

```sh
uv sync --group dev
uv run python tools/readability.py check
uv run python tools/readability.py format src/slowrun/nn/head_mixing.py
uv run python tools/readability.py ast --base <revision-before-your-comment-or-format-batch>
```

The check covers maintained Python in `src/slowrun/`, `examples/`, `tests/`, and
`tools/`, plus Python fences in the root README and current documentation guides.
CI installs only the two pinned tools; it does not install Torch or start training.

The [rollout evidence](validation/foundation/code_readability/README.md) contains
literal before/after diffs, the complete coverage audit and regression results.
The helper checks each formatter pass against the input AST and requires stable
output within five passes before writing; it rejects unstable or semantic changes.

## Spacing and function stages

- Use four-space indentation and a 100-column formatting target. Long literal
  strings, URLs and preserved source comments can exceed the target; do not alter
  their values merely to shorten a line.
- Put spaces around assignments and binary arithmetic, matrix multiplication,
  comparisons, bitwise operations and powers: `value = x ** 2 + mix @ weights`.
  Leave unary operators attached: `-1`, `~mask`. Keep keyword/default arguments
  compact (`dim=-1`); annotated defaults follow Python conventions (`size: int = 1`).
  Add spaces after commas. Slice colons follow the formatter's Python conventions.
- Use one executable statement per line. Expand semicolon statements and inline
  suites into normal indented blocks. Preserve import/operation/collective order.
- Separate meaningful stages with blank lines: validation, preparation, projection,
  layout conversion, computation, reduction, state update and reporting. A formatter
  cannot infer those boundaries. Review them manually; do not add decorative
  section comments to every assignment.
- Keep established mathematical names when explained, and preserve public APIs,
  parameter names, checkpoint keys and externally consumed fields. Use comments
  rather than gratuitous renames for a whitespace-only batch.

## Tensor comments

Define axes where a layout becomes non-obvious. `[batch, time, model_width]`
means passages, token positions and features. A reshape splits/merges axes;
a transpose reorders them; a contraction sums an axis; a reduction combines
values and may retain a length-one dimension for broadcasting.

```python
# query: [batch, time, model_width]
#     -> [batch, time, query_heads, head_width].
# key/value use kv_heads, which can differ from query_heads.
query = query.view(batch, time, query_heads, head_width)

# The attention backend expects [batch, heads, time, head_width].
query = query.transpose(1, 2)
```

Explain which axis is contracted in matmul/einsum, which mask dimensions broadcast,
how MTP target offsets cross or respect row/document boundaries, and which mean
is over tokens versus ranks. For Muon, distinguish row/column Gram matrices and
the reduced variance buffer. Distributed comments must distinguish matrix padding,
owner chunks, physical versus source readout coordinates, and all-gather layouts.
Mention dtype/device changes when they matter. Preserve the actual algorithm;
comments must describe all supported branches rather than an idealized formula.

Avoid comments that merely repeat `reshape` or `sum`. At an obvious same-shaped
copy/update, an existing nearby invariant can be sufficient.

## Protected material and verification

The unmodified CUDA/Triton mirror `backends/_tiny_fp8_kernels.py` is individually
exempt: changing its bytes would invalidate its upstream-source identity. Review
its adapter's shapes and preserve its license/hash. Maintained source-traced
`qlabs/` code is reviewed and formatted normally; third-party ancestry alone is
not an exemption. Archived `scripts/`, frozen validation artifacts/literal source
excerpts, notebook JSON and generated outputs are excluded with explicit reasons
in the audit manifest.

Before a formatting/comment batch, retain its Git revision. The formatting helper
refuses to write output with a different AST (abstract syntax tree); the `ast`
command compares current Python against the requested baseline without source
positions. Comments and whitespace leave ASTs unchanged; runtime docstrings are
part of the AST and should not be silently rewritten. Local renames or structural
changes need their own explicit rationale and independent behavioral coverage.

Run relevant existing references after tensor-heavy review batches and the full
offline suite after the final batch. Keep malformed-style rollout demonstrations
in validation notes, not new formatting unit tests. Record actual commands,
revisions, durations, failures and hardware exclusions. This work changes no
training protocol and authorizes no GPU campaign.

Tool settings: [YAPF](https://github.com/google/yapf#formatting-style) and
[pycodestyle](https://pycodestyle.pycqa.org/en/latest/intro.html).
