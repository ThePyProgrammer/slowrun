# Source-layout clarification, version 2

Recorded 2026-12-02 before saved learning and before new readout-shard tests.
All [version 1](protocol.md) budgets, seeds, dataset grid, acceptance criteria and
numerical tolerances remain unchanged. This addendum strengthens the source-layout
mapping discovered while comparing the source model with the composable builder.

The original CastedLinearT readout stores `[width, padded_vocab]`; the library
stores `[padded_vocab, width]`. Adam is elementwise, but first-axis sharding would
assign different coordinates without an adapter. The distributed optimizer will
transpose readout gradients/coordinate views for source-order reduce-scatter,
moments and all-gather, then copy the gathered values back to the library layout.
Record both physical and optimizer-coordinate shapes in each shard's layout.
Do not change parameter ownership, public model layout or FP8's head interface.
The optional tied CPU readout uses the embedding role and remains an explicit
extension; tied CUDA source dtype policy still rejects.

Add a nonsquare readout matrix to the independent source-kernel/shard oracle.
Compare its logical source-coordinate moment shards and full restored weights
across three warm updates with the already-frozen tolerances. The source's packed
scalar vectors remain separate composable parameters: they use the same elementwise
updates and replicated small-parameter reductions, with different collective
grouping. No claim of identical communication launch counts or throughput.

The first integration test failed because its independent document-MTP reference
omitted document attention masks. Correcting the reference made all six test methods
pass in15.515 seconds, including actual two-pass recurrence and source-style meta.
No library math, tolerance or experimental grid changed for that correction.
Direct source kernels match bitwise, including the source's BF16 scalar rounding.
Record that history in final evidence rather than silently discarding it.
