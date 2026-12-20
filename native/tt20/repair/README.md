# TT20 experiment 3 · When can the draft decide?

Use `bash scripts/tt20.sh full` from the TensorTot root, then `bash scripts/tt20-report.sh latest`. Inspect the last six non-Compact paths. The three-prompt version is `bash scripts/tt20.sh micro`. The model requirements and timing policy are in the [experiment guide](../README.md).

Every repair starts with the six-layer Simd body on its own continuation. A read from a different decoder's generated state would defeat this test. The cached groups use the same immutable prompt prefix as the controls. Each candidate then updates its own cache.

## Restricted search

[roster.rs](roster.rs) packs all distinct learned output rows and fills out the last tile using the calibration order. This makes a fixed set of 992 rows in this run. An additional scan includes rows from the prompt and earlier generated tokens that are outside this set. Each is scored once. The lowest token ID represents identical weights. Strictly better scores win, with ties resolved by smaller token ID. The gap compares the top two different rows in the restricted search.

| Decision rule | Full searches triggered | Changed restricted winners | Matching replies |
|---|---:|---:|---:|
| Lens always returns the restricted winner | 0 | 0 | 52/136 |
| Agree requires Recall to agree | 5,337 | 156 | 105/136 |
| Margin adds a gap of at least 2 | 8,179 | 177 | 126/136 |
| Lock raises the gap to 4 and also requires More to agree | 9,614 | 188 | 135/136 |

These counts use the first pass per case. A rejected proposal reuses the current hidden state and runs the established TT12 bounded vocabulary search. The second Lock prediction, if used, is charged inside the head timer. The thresholds are experimental.

On 10,688 Dense decisions, 317 winners were outside the fixed set. History supplied 126 of them. All 84 Lens failures occurred at the first remaining missing winner for their prompt. No gap measured within a set can bound the score of an unexamined row. Lock still failed on `tt13-7` at decision 26.

## Seeded search

[seeded.rs](seeded.rs) takes Recall's guess and computes its actual projection score in addition to the usual first 256 rows. The best computed score provides a lower bound on the maximum. The existing TT12 interval search excludes rows using its upper bounds and scores survivors with the original projection. The predictor cannot veto a row on its own. The adapter checks the resulting ID vector against the independently timed Simd path after each generation.

Seeded overruled 5,409 guesses. It reproduced Dense on all 136 starts. Its warm draft, body and head took 3.47, 204.49 and 43.02 microseconds per output respectively. The budget for 600× was 1.825 microseconds for the entire token. This search inherits Simd's numerical behavior. Matching this benchmark gives no guarantee about other inputs or model files.
