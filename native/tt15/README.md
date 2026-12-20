# TensorTot TT15

This batch compares compressed activations, vector gate evaluation and compressed vocabulary search on the existing six-layer TinyStories adapter. The fixed-point K8DNZ observer stays unchanged. All floating-point inference is in the comparison adapter. Preserve the checkpoint and the four-thread batch-one measurement protocol.

## Reproduce

From the repository root, place the TT14 checkpoint at `models/stories15M-q4_0.gguf` or set `TINY_GGUF` to the matching file. Use x86-64 macOS with AVX2 and FMA, native Rust, Bash, Git and the standard macOS command-line tools. Use `bash scripts/tt15.sh screen` to check the 18 warm cases. Use `bash scripts/tt15.sh full` for the full 98-case test, the additional prompt screen and component profile. Follow the printed paths for numerical results and hashes. The full runner uses one model version for both input sets. Build and calibration are separate from steady-state decode. Preserve the cold prompt-inclusive results alongside the warm throughput.

The 98 starts are 18 warm, 16 cold, 16 novel and 48 extended. Score each independently generated complete sequence including its stopping decision. Repeated warm passes count as measurements of the same prompts. The separate holdout group includes eight more prompt-inclusive starts. Require agreement in every repetition. Use the same implementation and the same checkpoint across groups. Verify every correction, retry, cache update, candidate test and fallback was timed. Use the paired Dense result in each launch. No 10× claim can be made from screen mode.

## Budget and evidence

TT14 at 806.21 Dense tokens/s implies 124.04 microseconds per token at 10×. The strongest matching TT14 path was around 307 microseconds. TT12 body measurements alone already exceeded that budget. Six layers have 5,971,968 Q4 weights. Gate, up and down projections account for two thirds. Charging 18 bytes for every 32 weights gives 3,359,232 bytes per token before lookup reuse or extra packing. This is a nominal traffic calculation, not measured main-memory bandwidth. If the head gets 25 microseconds and attention plus other stages get 20, all projections must fit in about 79 microseconds. Simply dividing the draft speed by an error rate ignores verification and causality.

As a favorable thought experiment, assume a 53.342× draft, a 4.55× correction on each miss, perfect detection and free state maintenance. With 28.5% agreement, cost per step in Dense units is 1/53.342 + 0.715/4.55. That gives 5.69× and requires 63.03% agreement to reach 10× under those assumptions. This serial calculation does not bound block verification or a different algorithm.

The decoder must update each layer's rotated key and value after preceding layers have changed the current residual. An erroneous early update can change future attention even if the immediate output ID agrees. A late correction can fix a single choice while leaving an older persistent error. This explains the separate measurements of state motion, gate evaluation, matrix representation and final-head error.

In launch.1szWUl, Dense was 884.0 tokens/s, TeamDense 2,027.0 and Combined 3,680.7. Simd reached 4,167.2 tokens/s and 18/18. Swift reached 4,201.1 and 17/18. Byte reached 4,129.8 and 10/18. Sketch and Quick reached 4,306.7 and 4,726.7 with 0/18 each. The 10× target on that launch was 8,840 tokens/s. Treat the screen as pilot data. Full run launch.Rzr4Dp measured 820.8 Dense, 1,788 TeamDense, 3,264.5 Combined and 3,577.1 Simd tokens/s on warm starts. These four paths matched all 106 replies. See evidence/tt15. The 88× goal was missed.

See the individual experiments in `body/README.md`, `head/README.md` and `profile/README.md`. Old pilot paths such as Word and Bound are implementation controls. The second screen selects the variants listed above.
