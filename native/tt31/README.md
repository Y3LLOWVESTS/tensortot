# TT31 — Reverse Verification Field

Five arms: Simd and Proof24 are exact verification controls; Gate24 is the
unchanged fast baseline from TT26/TT30. Reverse24 and Reverse24-G are unverified
autoregressive experiments. Both use only causal field coordinates at inference.

Fit on the first 48 streams of the pinned teacher cache, not evaluation
prompts. Extract seven output-normalized states from the same SIMD body used
by the verifier. Project candidate pairs using the checkpoint's quantized
output head. Reverse24 fits the final margin residual against the existing Gate
score. Reverse24-G fits separate anchor, initial-slope and weighted-curvature
components of that residual, with current, first and second temporal differences
of the existing eight field coordinates; combine their weights before inference.
Both use per-token regularized linear coefficients and the existing eligible
Gate candidate set. Training cannot fix omissions from this set.

Intermediate projections are diagnostic, not actual early-exit logits. Exact
final margins are measured from the quantized head, not an ideal unquantized
dot product. Training and diagnostic costs are outside timed generation; fit
time is reported separately. No learned correction is called a certificate.
Each raw generation is checked against a separate full greedy reference after
generation. The 400x target is relative to serial Dense, not TeamDense.

Run bash scripts/tt31.sh micro (3 starts, 2 generation passes); stress and full
are also available. summary.txt gives throughput and full reply matches.
margins.tsv gives reference-prefix hits and exact D0..D6, G1..G6, K2..K6,
eligible coverage and proof search metrics. replies.tsv gives independent
generation IDs and first mismatch. All files are checksummed.
