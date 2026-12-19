# TT11 C · Combine the first output projection and the score matrix

Run `bash scripts/tt11.sh full` from the project root. Compare Fold with Rank in warm-rates.tsv and confirm-audit.tsv. Compare Select with Route for the cost of using each as a hint. A screen omits confirmation and the extended check.

Write e for the current embedding, a for the six causal attention heads, O for the original output projection, G for diagonal output normalization weights, W for the learned Rank matrix and b for its intercept. The ideal real-valued score vector is

    Wᵀ G (e + Oa) / rms(e + Oa) + b

Before generation, cache Wᵀ G e for the union of the two hot token lists. Precompute Wᵀ G O once. For an unseen token compute its embedding projection on demand. No prompt cache is shared across requests. The resulting draft needs one context-dependent score projection and a scalar normalization estimate.

Three differences can change a winner. Composition uses unpacked original weights in place of the three-digit runtime projection, the combined matrix uses signed bytes and the RMS estimate samples coordinates 1, 4, 7 and so forth through 286. This final configuration uses 96 coordinates. A development screen used 32 and serial attention. The final version distributes the heads across the worker group. No individual change is isolated by comparing those two versions.

The input range is ±127 and signed coefficient range is ±64. The largest adjacent pair of absolute products sums to 16,256, below the signed 16-bit saturation threshold. Accumulation across 288 terms fits i32. Those limits cover integer arithmetic only. Quantization, reordering and the RMS estimate remain approximate.

Select uses a 2.5 score gap to decide whether two positions are worth checking. It still executes the complete dense target before releasing an answer. The raw Fold rate always describes proposals.
