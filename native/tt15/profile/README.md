# TT15 structural audit

Run `bash scripts/tt15.sh full` from the repository root. The ordinary timed benchmark always runs separately. The full benchmark includes eight additional starts. Run `bash scripts/tt15-structure.sh` to perform a separate, single-thread diagnostic against the TT04 checkpoint adapter. No cache, generated token or profile information passes into a candidate.

`motion.tsv` covers up to 32 decisions on each of the first six added prompts. It compares newly written keys and values to the previous token within the same layer and request, and also compares the final normalized states. It counts exactly identical coordinates and complete 32-coordinate blocks. For adjacent vectors a and b, the best unconstrained scalar predictor of b along a explains (a·b)²/(a·a) of the squared norm. The last column is the root residual energy divided by root total energy. Even this predictor gets to see b. It is an optimistic diagnostic, not a causal predictor.

`rank.tsv` uses 64 evenly spaced rows per matrix from all 42 projections, expanded with the checkpoint's block scales. For a sampled matrix W form G = WWᵀ, then r = tr(G)² / tr(G²). Cauchy–Schwarz bounds the fraction of squared weight energy captured by any rank-k factorization of that sample by min(1, √(k/r)). This applies to the sampled rows only. Activation-weighted error and output agreement require separate measurement. No low-rank speedup is implied.

`profile.tsv` in the benchmark launch contains separate component timings. Per-stage clocks have overhead. Use the uninstrumented timing table for performance decisions.
