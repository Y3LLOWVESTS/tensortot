# Live attention and full-state controls

Run `bash scripts/tt16.sh full` at the root. See audit.tsv for fixed histories, the group TSVs for autonomous runs and the rates files for both baselines.

Fold keeps first-layer attention and folds its output projection into 256 scores. It omits every feed-forward transformation and five deeper attention layers. Twin fits the paired field with centered Fold scores scaled by 0.42. Span reconstructs candidate weights from Fold codes and rescales the winner of each group of eight using live projections and 24 RMS samples. The other 256 field-only IDs remain eligible. Span got 600 audited decisions correct versus 642 for Twin. Saved and lost in the audit compare Twin with Fold. The longest streak resets at each start.

Rim and Halo retain the Simd six-layer state. Rim screens 256 seed rows against the maximum observed nonseed advantage over the seed mean plus 0.10. All 7,808 first-pass decisions fell back to full band search. Halo selects 1,536 rows by peak standardized calibration score. Its cutoff is the highest omitted score in those units plus 0.35. It took 4,058 fallbacks and matched 62 replies. These thresholds are empirical. The replay column counts all such extra searches inside the timer. The head can lose an answer even when the body is intact.
