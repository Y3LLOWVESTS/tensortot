# Native integration

Start with the unchanged llama.cpp baseline described in section 7 of the build plan. Keep the checkout under `vendor/llama.cpp`, its binaries under `build/native/` and the tested revision in `runs/engine.commit`. Keep output and generated sidecars under `runs/`.

After the baseline, add `adapter.h` and `adapter.cpp` here for the pinned engine API. Use `verify.cpp` to compare serial and batched verification at matched prefix lengths for 4, 8 and 16 draft tokens. Include the bonus decision, rollback, and full logits. Require matching greedy IDs with all changes disabled.

The head trial belongs in `src/plan.rs` and `src/bin/compile_head.rs` with native multiplication. When adding another binary set Cargo’s default-run to tensortot so the existing scripts keep selecting the lab. Add `src/metrics.rs`, `src/draft.rs` and `src/kernels/mask.rs` when the measurements justify each step. The scaffold includes no engine build, verifier or trained proposer.
