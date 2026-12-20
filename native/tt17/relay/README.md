# Relay20, Relay55 and Relay95

Run `bash scripts/tt17.sh full` at the root. The gap settings are 0.20, 0.55 and 0.95 in field score units. Compare replay counts, timings and agreement for all three modes in the trial tables. The replay column counts live attention calls during generation. Cold prefix processing is timed separately within the same call. The visited column records the candidate bank width, not a hardware instruction count.

## What is reusable

At the first layer, the incoming signal is the embedding of the input ID. The pre-rotation key and value depend only on that token. The original projected values can be prepared in the hot table. cache.rs uses the ordinary three-digit matrix path on a miss and always rotates the key for the real position. The query and attention response do not affect the key or value written at this same layer.

On a high-margin field step, append that key and value but skip evaluating the query against the history. On smaller margins run first-layer attention and combine Fold's scores with the paired field. Every later consulted query still has the whole causal first-layer memory. The three thresholds are empirical. Cold starts process the full prompt prefix, and each additional prediction is included in the timer.

## What was verified

The independent post-run audit compares new key and value coordinates by their float bit patterns against the ordinary first-layer context path on 2,304 Dense-history decisions. Each step uses a separate shadow cache and asserts its position. The decisions are 768 warm, 768 previous holdout and 768 new. Skips on these trajectories are in audit.tsv. Relay20 avoided 1,498 attention reads on those trajectories and used 2,010 live attention reads in 8,576 autonomous first-pass decisions. The difference comes from feedback. In the actual autonomous runs the cheap paths enter different histories.

Layer two consumes the previous attention and feed-forward result. Token identity alone cannot recover that layer's input. Preserving layer-one writes proves no later-state equality. Neither output-space projection nor the paired lag table provides a certificate of the winner.

## Suffix diagnostic

After a full run, `bash scripts/tt17-suffix.sh` groups Dense next-token decisions by their last 1, 2, 4, 8, 16 and 32 input IDs. Short prefixes use an explicit pad. For each group the maximum observed count for any one ID is an optimistic upper limit for a deterministic predictor using only that key. Sum the maxima across all keys. This post-hoc count never contributes a prediction to a timed decoder. It ignores absolute position and is an in-sample upper bound, not a generalization estimate.
