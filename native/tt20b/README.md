# TT20B · Which rows can be left out?

The 992-row Lens in [TT20](../tt20/README.md) lost 84 complete replies. The first disagreement in each was a missing row. This run tests whether dense teacher scores can identify a safe subset and whether a relative copy action helps with unusual tokens.

## Reproduction

Use the [TT20 setup](../tt20/README.md). No other run must be present. From the TensorTot repository root, use the first command to check the archived results, or use the remaining commands to generate and verify a new run.

```bash
bash scripts/tt20b-report.sh
bash scripts/tt20b.sh check
bash scripts/tt20b.sh full
bash scripts/tt20b-report.sh latest
```

Optional `micro` and `screen` modes evaluate 3 or 18 starts and still pay the fit cost. A custom full run takes an absolute TSV path as a second argument. Each row contains an integer limit, a tab, then comma-separated input IDs without spaces or a header. IDs must be in 0 through 31,999. Limits are 1 through 128 and input length plus limit cannot exceed 129. Supply the beginning-of-sequence token as appropriate. Custom prompts extend the cold group and invalidate the standard expected counts and digests. Keep the generated files under `runs/`.

The [training rules](rank/README.md) were fixed before evaluating the eight new `second` starts, capped at 96. This brings the count to 144 with 11,456 Dense decisions. Timing, greedy selection and the EOS convention follow TT20. The 56.06-second fit is separate from per-request timing. See [raw rate tables and checksums](../../evidence/tt20b/).

## Full run

| Path | Warm tokens/s | × Dense | × TeamDense | Complete | All-group tokens/s |
|---|---:|---:|---:|---:|---:|
| Dense | 903.99 | 1.000 | 0.457 | 144/144 | 762.32 |
| TeamDense | 1,978.18 | 2.188 | 1.000 | 144/144 | 1,759.03 |
| Simd | 4,220.35 | 4.669 | 2.133 | 144/144 | 3,775.93 |
| Recall | 505,081.73 | 558.724 | 255.326 | 0/144 | 519,090.58 |
| Pointer | 489,125.24 | 541.073 | 247.260 | 0/144 | 567,338.46 |
| Near1536 | 5,028.26 | 5.562 | 2.542 | 83/144 | 4,443.14 |
| Near2048 | 4,977.67 | 5.506 | 2.516 | 94/144 | 4,306.58 |
| Near3072 | 4,722.06 | 5.224 | 2.387 | 116/144 | 4,050.00 |
| Near4096 | 4,441.11 | 4.913 | 2.245 | 121/144 | 3,897.83 |
| Cross | 3,777.98 | 4.179 | 1.910 | 139/144 | 3,448.31 |
| Proof | 4,303.74 | 4.761 | 2.176 | 144/144 | 3,796.99 |

The four rosters missed 111, 77, 31 and 24 Dense winners. The verifier checks that each first miss coincided with the first autonomous error when Simd matched. On the final eight cases, Near4096 matched six, Cross seven and Proof eight. Pointer hit 5,476 of 11,456 fixed decisions against Recall's 5,642. The copy mechanism regressed. Proof changed 5,980 guesses. It spent 3.26 microseconds drafting, 188.02 on the body and 40.43 on the head per warm token. The 600× budget was 1.844 microseconds. The roughly 0.6% pooled advantage over Simd is one recording. TT20 showed the opposite ordering.

**Training overlap discovered after this run.** Both TT20 and TT20B rejected duplicate starting prompts. [TT20C](../tt20c/README.md) found one generated training history containing the shorter test sequence `home`. Its 32 steps overlap, including the initial prediction. The other 143 starts had no full-history overlap with the 512 teacher trajectories. Neither timed decoder reads a reference continuation. Use [TT20D](../tt20d/README.md) for the stricter rerun.
