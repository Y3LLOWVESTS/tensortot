# TT27 mini field shift

This diagnostic compares TT26 micro against a deterministic shift of TT24 and TT25 field coordinates. The existing token-derived model wave shifts both phases in opposite directions and offsets one wave coordinate. The frustum geometry remains fixed. The shift is an untrained hypothesis, and may have no effect when a recipe does not use the affected field addresses. The same shift applies to all modes in the modified predictor, including the speculative Pair hint. Mix uses its own unchanged voting routine and is a control. Proof still verifies the complete transformer output. No accuracy or speed result is guaranteed.

Run bash scripts/tt26.sh micro followed by bash scripts/tt27.sh micro from the repository root. Both use the same three cases, with two measured passes, identical pinned inputs, and Dense-history audits. Inspect the two summary files and audit.tsv files. Compare hits, fixed and lost counts, full replies and throughput. Compare the shifted original TT24 and TT25 rows with the corresponding TT26 rows. Setup and fitting are outside throughput. Prompt processing is included. Measurements on three prompts are exploratory, and the original TT26 calibration and training are reused.

Keep all files under native/tt27 and scripts/tt27.sh in Git if you retain the experiment. Outputs are written under runs/tt27, which is normally ignored.
