# TT20C · Diagnose how the fast predictor loses

This is an offline experiment. Fit the TT20 More and Recall models with the unchanged 512 starts. Then read the locally generated Dense traces from a standard TT20B full run. Feed the same Dense history to each method for one decision at a time. No information flows back into training or the benchmark. The timer is irrelevant here.

```bash
bash scripts/tt20c-report.sh
bash scripts/tt20b.sh full
bash scripts/tt20c.sh
bash scripts/tt20c-report.sh latest
```

Skip the second command if the latest TT20B run is already a verified standard full run. The reader checks the raw ID digests first. [Saved evidence](../../evidence/tt20c/) contains only counts, checksums and build details.

## Decomposition

For each winner, the experiment reproduces the four-vote implementation with scalar accumulation and checks the selected ID against its SIMD version. A wrong token is classified as outside the learned labels, inside but with no nonzero vote for it, or inside with a nonzero vote but losing on score or tie order. These categories are exhaustive and disjoint. Negative votes count as active.

| Measure over 11,456 decisions | More | Recall |
|---|---:|---:|
| Four votes per feature correct | 5,588 | 5,642 |
| Outside labels | 363 | 363 |
| No nonzero vote | 1,323 | 1,245 |
| Lost on score or tie | 4,182 | 4,206 |
| Top eight contained the correct ID | 7,900 | 8,007 |
| Twelve votes per feature correct | 5,703 | 5,782 |
| Twelve votes repaired / broke | 363 / 248 | 385 / 245 |

Recall missed the first decision outright on 70 of 144 prompts. Across all 144 first errors, only two were outside the labels, 18 had no vote and 124 lost on score or tie. This is a different failure from Near4096, which sees the final state but may omit the row. Four or twelve votes still leave every prompt with a disagreement on a Dense history. TT20D tests twelve votes independently.

Both models produced 11,400 distinct ordered vectors of 32 hashed feature indices. On this sample no identical vector required two different winners. The minimum error column sums the non-majority labels within each identical vector. Zero only rules out forced conflicts in that particular partition on these examples. It does not demonstrate that a small additive function can learn the answer or generalize it.

## Overlap check

For each Dense decision, compare the entire input ID history to every training history from the 512-start teacher. The case `home` begins as a continuation of a shorter training prompt, so its 32 decisions are shared. Both predictors got 30 of those correct. Removing that case leaves More at 5,558/11,424 and Recall at 5,612/11,424. The remaining 143 starts include all eight `second` prompts. This test concerns the 512-start teacher. TT20D also enforces a prefix boundary for calibration and retrains from scratch.
