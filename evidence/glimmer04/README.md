# GLIMMER04 archived operator screening

December 22, 2026; 2019 Intel MacBook Pro 13-inch, Core i5-8257U,
8 GiB RAM, Intel Iris Plus Graphics 645, Intel macOS, Rust 1.96.1.
All three runs use the same official Muse Glimmer 1.5 30B INT4 Q4_K GGUF
and the same deterministic signed-byte input fixtures. GLIMMER04 runs
on CPU AVX2/F16C, not the GPU. Reports contain operator results only;
no tokens or language-quality predictions were measured.

- [Initial run](micro.oraAQZ.txt): the operator passed; macOS sandbox
  prevented the timing wrapper from querying kern.clockrate.
- [Second run](micro.SqbAAs.txt): timing wrapper replaced with time -p;
  successful exit.
- [User terminal repeat](micro.bf1BnE.txt): successful exit.

Each run verified 372,736 scores against four alternative schedules and
72 scalar reference scores. System swap-out deltas were zero. See
[GLIMMER04](../../docs/GLIMMER04.md) for the exact workload and caveats.
