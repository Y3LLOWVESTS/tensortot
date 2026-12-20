# TT19 · Carry

Use the [root setup](../../../README.md), then run `bash scripts/tt19.sh full` and `bash scripts/tt19-report.sh latest`. Compare Carry with Simd in each group. See `carry.rs` for the arithmetic and `../bench.rs` for dispatch.

Carry computes all six layers. It tests whether the paired low and high nibbles of a Q4 block can share one scale conversion for three activation digits. For centered integer dot products H, L and T, the combined integer is `(254 H + L) × 254 + T`. The checkpoint’s block scale and the activation scale divided by 64,516 restore the magnitude. Each multiplication by 254 is a shift by eight minus a shift by one. Centering occurs before recombination. No original weight or cached attention position is dropped.

A raw lane contains at most 16 unsigned nibbles times signed digits of magnitude at most 127. The maximum absolute sum is 30,480. Each centered block has magnitude at most 32 × 8 × 127. Applying all three place values gives a bound of 32 × 8 × 127 × (254² + 254 + 1), below the signed 32-bit limit. The identity is exact for the quantized digits. Converting the final integer once to floating point changes the rounding relative to three conversions.

Carry also uses the existing horizontal vector attention routine, so the end-to-end timing reflects both changes. It achieved 2,921.58 tokens/s warm and 3,448.54 pooled over the first pass, matching all 128 replies. The extra integer operations did not yield an overall advantage over Simd. The different warm and pooled results are a reason to inspect each group before drawing conclusions about the kernel.
