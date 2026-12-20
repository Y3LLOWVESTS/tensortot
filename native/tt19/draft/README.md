# TT19 draft experiments

From the TensorTot root, run `bash scripts/tt19.sh screen` for warm cases or `bash scripts/tt19.sh full` and `bash scripts/tt19-report.sh latest` for the complete comparison. Use the [pinned model and setup](../../../README.md). Compare the following modes in `warm-rates.tsv` and inspect the fixed-history results in `diagnosis.tsv`.

## Compact compared with Echo

Echo adds a bias to 16 learned rows, each determined by the corresponding recent input slot. The frozen TT16 field uses the K8DNZ observer’s fixed-point paired lag weights. The frustum itself remains unchanged. Each of 512 scores is additive. Echo may instead copy the continuation of a repeated phrase, using the TT18 suffix search and score gap. Independent generation feeds each decision back to the same implementation.

Compact uses one shared integral scale for the bias and the 16 tables. It chooses the scale from the sum of maximum magnitudes, then checks the sum of maximum absolute rounded integer terms against 32,767. Every partial sum fits in a signed 16-bit lane. The table shrinks from 9,863,168 to 4,931,584 bytes. With scale 937, the absolute sum bound is 32,686. A nearest-integer error of at most half a unit on each of 17 terms gives a two-score gap allowance of 17 divided by the scale before floating-point effects.

The implementation uses an extra unit and an FP32 safety allowance. It recomputes the original float scores if the top result is too close or if the two endpoint gaps change the copy outcome. The resulting gap guard is 0.019569 on this checkpoint. This protects agreement with Echo, whose predictions may differ from Dense. The benchmark asserts identical free-running replies and checks all 9,920 audited decisions. It rescored 501 of those decisions. In the timing files `replay` means a changed copy decision for Echo or a float rescore for Compact.

## Branch compared with Echo

Branch generates 16,384 training choices from 256 separate prompts using the six-layer teacher. It rejects any exact input overlap with the benchmark. The teacher’s observed winners define 725 labels. The adapter trains a multiclass margin predictor over 32 features, including suffix combinations, skipped pairs, initial words, recurrence counts, repeated continuations and sequence length. A deterministic modular map sends the features to 65,536 buckets. Collisions and omissions are possible. The learner runs six passes, averages its integer updates, then stores the twelve largest absolute votes in each bucket.

The predictor uses prompt and generated IDs only. Older words can distinguish histories that map to the same recent Orbit slots. It still cannot choose an ID outside its observed label set. Comparing with Echo measures a combined change in features, candidate set and training volume. The test does not isolate the effect of individual features.

## Vector and Prune compared with Branch

Vector uses AVX2 to keep two high values per lane and finds the earliest label at the maximum. It retains the full Branch votes and checks its winning ID and gap against the original on every audited decision. Free-running replies must also match Branch. Prune keeps only the first four votes per bucket, reducing the vote table to 1,048,576 bytes from 3,145,728. Both tables are resident for the comparison. The time includes vote retrieval, combining, selection and feedback. Prune improved throughput and lost 116 correct decisions relative to Branch. Neither matched a complete Dense reply.

The support counters for these drafts describe the size of the scored label set. They do not imply a full model evaluation. See [the complete experiment](../README.md) for separate generation and fixed-history results.
