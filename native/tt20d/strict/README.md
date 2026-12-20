# TT20D · Prefix exclusion and twelve-vote repair

Use `bash scripts/tt20d.sh full` from the TensorTot root, then `bash scripts/tt20d-report.sh latest`. The [experiment guide](../README.md) explains how to interpret rates and raw counts. The runner uses the original reference and does not require the TT20B run directory or the TT20C diagnosis.

## Enforce separation before prediction

Let E be the set of input ID vectors for all test prompts and h be the current training history, including the pending token. A training step stops before any computation on that step if a vector in E is a prefix of h. Every evaluation history for prompt e starts with e. Excluding all such histories in training therefore excludes every exact test history without needing a single evaluation continuation. The rule still allows shared words and shorter prefixes.

[calibrate.rs](calibrate.rs) applies this rule to TT10's calibration loop. [teacher.rs](teacher.rs) applies it to both halves of the TT20 teacher and asserts the condition again over the collected examples. A single trajectory stopped at length 7, leaving 32,705 decisions. All 1,024 calibration steps remained. The enumeration, training rule, field and numerical routines follow TT20. The new ranking fits 16,353 full teacher score vectors. The inherited TT20B relative copy action is unused here.

## Change the scoring test

Recall sums up to four signed votes per bucket. Wide uses the same 32 features with up to twelve votes each. Both predict independently with their own previous choices. [reason.rs](reason.rs) reads the retained votes only during the offline audit at the first disagreement. At that point the draft's input still equals the Dense history. The report checks the position against the actual first difference from the timed generation.

- `outside` means the retained teacher label list cannot emit the ID.
- `no_vote` means the ID is in the list but none of the current features contributes a nonzero vote for it.
- `outscored` means at least one nonzero vote was present but the total and tie order lost to another token. This includes negative votes.

Cross asks Wide to agree with the 2,048-row projection and requires a restricted gap of at least 2, otherwise performing a bounded global search. Proof scores Wide's proposal in the actual final hidden state and always compares it with the global search using [TT20's seeded method](../../tt20/repair/README.md). The lookup, guess, any correction, and six transformer layers all count in the timer. The standalone predictors bypass those layers.
