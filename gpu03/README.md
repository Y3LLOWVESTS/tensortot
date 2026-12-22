# GPU03 — tiled color arithmetic and bounded output

Native Metal, Intel AVX2/FMA CPU control, pinned TinyStories 15M Q4_0. Independent experimental crate; CPU Flow, GPU01 and GPU02 are unchanged.

Run from repo root: `bash scripts/gpu03.sh micro` (8 starts, two passes), or `bash scripts/gpu03.sh full` (32 starts, two passes). Requires the existing TT40 and corrected GPU02 sources, Rust/Cargo, macOS Metal and the pinned model. First compile may need network for locked Cargo dependencies. No new Homebrew packages. No backend promotion.

## Changes

- GPU02-Q4: original packed decoder arithmetic, same prompt and submission scheme.
- Tile: one SIMD lane computes one output row; the 32 lanes read adjacent packed words and scales. Each row keeps four-bit values, uses vector dot products on nibbles and applies the scale once per 32 weights. RMS preparation is fused into QKV and gate/up groups, and gate/up hands its results to down without a separate round trip through the host. Five rather than seven dispatches per transformer layer; attention and full KV cache remain causal.
- TileBound: same body, but the output head seeds a lower bound from 256 calibration-selected rows. For each vocabulary row w = c*a + r, the score is at most c*(a dot x) + ||r||*||x||. Coefficients and outward-padded residual norms are precomputed with the actual stored anchor; a floating-point allowance is added on device. Every remaining possible winning row is scored using the original integer-dot head. Equal bounds are retained. Original token order resolves ties. The seed scores establish a floor; all rows are still screened. This is a sample-checked numerical bound, not a universal proof of floating-point equivalence.

Each request is independently autoregressive, batch one, full KV cache; no teacher continuations are injected. Calibration uses only training starts, and the timed prompts include reserved starts. Both passes mirror method and prompt order. The benchmark checks complete token lists (including stop), first mismatch, and finite KV values against Dense at all aligned positions in all six layers. Tile's exhaustive head is a control for TileBound. Same-run comparisons require agreement and KV tolerance of 1e-3; they do not establish bit-identical states. Device timestamps and split diagnostic timings are reported separately from wall throughput including prefill and readback. EOS is excluded from the rate numerator.

10x targets are reported separately: historical stock Metal (141.47 tok/s, different benchmark protocol), same-run GPU02-Q4, and same-run Flow. Only same-run paired wall ratios can establish a relative sample win. The target is not a prediction. The Iris 645's memory bandwidth, arithmetic, and dispatch overhead may prevent it. No GPU03 measurements exist before a local run.
