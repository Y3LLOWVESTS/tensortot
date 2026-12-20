# TT15 body experiments

Run `bash scripts/tt15.sh screen` from the TensorTot root for the warm pilot or `bash scripts/tt15.sh full` for agreement testing. Use the same stories15M-q4_0.gguf as TT14. Run once on an idle host, as the ratios depend on thermal throttling. Preserve the generated launch directory.

## Word and Swift

Each group of 32 inputs shares a scale and a signed 16-bit code per coordinate. Each four-bit weight still has its checkpoint value. Grouping output rows in eights allows reuse of the same activation pair across eight independent integer multiply-adds. Plan construction checks the packing against the checkpoint. The shifted nibble implementation moves shifts across the sum and compensates for the unsigned offset. With eight terms per plane the largest positive partial sum is bounded by 8 × 3840 × 32767 = 1,006,602,240. The scale is restored once per block. This integer identity applies to the quantized vector. Rounding the original input to that vector loses information.

The first layer's token-dependent lookup remains common. Feed and Late restrict substitutions to feed-forward projections. Swift also substitutes the vectorized activation. The critical failure test is the first changed greedy winner. Even without any immediate change of token, an earlier perturbation can remain in later keys or values.

## Simd and Byte

Simd keeps the three activation digits and changes gate evaluation. Range reduction separates a power of two from a small remainder, then eight lanes evaluate a polynomial for the exponential. Outlying inputs use the scalar path. Roundoff may differ from the reference. Byte is a deliberately lower precision comparison using one digit. Check the cost of the remaining projection, attention and synchronization before extrapolating a benefit from using fewer digits.

## Interpretation

A matching finite run is empirical evidence only. Use the per-phase profile to locate savings and the independent generation timer to report throughput. No model can inspect the reference answers while generating.
