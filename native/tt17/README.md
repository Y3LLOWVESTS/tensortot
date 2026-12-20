# TT17 · Selective first-layer attention

**Result.** Relay20 exceeded the 88× speed threshold for candidates and matched 0/114 replies. Simd matched 114/114. No path met both requirements. TT17 preserves the original Dense and TeamDense controls, uses the TT16 compiled field, and adds eight new starts excluded from training.

## Reproduction

From this repository root, on Intel macOS with AVX2, FMA, Bash, the Apple command line tools and Rust, run the following. The original GGUF is external. Place it in `models/stories15M-q4_0.gguf`, in Downloads, or set `TINY_GGUF` to the file's absolute path. The script verifies its SHA-256 digest 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04.

```bash
bash scripts/tt17.sh full
bash scripts/tt17-verify.sh latest
bash scripts/tt17-suffix.sh
```

For saved evidence only, run `bash scripts/tt17-verify.sh` and `bash scripts/tt17.sh review`. The verifier checks dependencies, build source hashes, trial counts, timings and ratios for TT15–TT17 and checks the archived audit totals. The latest option also checks the regenerated TT17 ID logs against saved hashes. New toolchains can change floating-point behavior. Use `screen` for a development smoke run. For extra cold cases, append the absolute path to a two-column TSV containing an output cap and comma-separated input token IDs. The standard hash and count verifier expects the unmodified full prompt set.

To run the first field study on its own use `bash scripts/tt16.sh full` and `bash scripts/tt16-verify.sh latest`. For the state and gate study use `bash scripts/tt15.sh full` and `bash scripts/tt15-structure.sh`. Do not run timing studies concurrently. The scripts work offline. Live results go in runs. Saved tables, build details and digests live in evidence. No test response is needed to build a model.

## Trial design

The only change to the scoring inputs since TT16 is eight new 96-token prompts. The full run uses 18 warm starts in two rotations and 48 extended starts with a prepared common prefix, plus 16 cold, 16 novel and 16 holdout starts including prompt processing. The eight new prompts are the final half of holdout. Report the original 98 separately from the 16 additional prompts when comparing studies. The archive keeps 114 unique starts and 8,576 first-pass decisions. All generated continuations use each path's own history. The end token is timed and excluded from output count. Every match is equality of the complete ID vector, including EOS if emitted. Dense answers are inspected after each timed group of paths. Matching on the tested inputs is empirical. It says nothing about untested prompts or llama.cpp parity.

The four-thread team is used for parallel model work. A field-only lookup uses one thread. Fit on 64 teacher starts after independent 16-prompt calibration, freeze before evaluation, and charge every live call including cold prefill, key/value writes, decisions that consult both estimators and all fallback calculations. Launch x6sdup took 11.95 seconds for setup through calibration and fitting plus 0.051 seconds for the remaining tables. These one-time costs are separate from throughput.

## Results

| Path | Warm tokens/s | vs Dense | vs TeamDense | Whole replies | Fixed histories / 2304 |
|---|---:|---:|---:|---:|---:|
| Dense | 804.37 | 1.00 | 0.53 | 114 | reference |
| TeamDense | 1516.79 | 1.89 | 1.00 | 114 | — |
| Simd | 3780.41 | 4.70 | 2.49 | 114 | — |
| Fold | 50456.31 | 62.73 | 33.26 | 0 | 837 |
| Orbit | 367872.21 | 457.34 | 242.53 | 0 | 854 |
| Twin | 48506.26 | 60.30 | 31.98 | 0 | 935 |
| Relay20 | 93170.99 | 115.83 | 61.43 | 0 | 916 |
| Relay55 | 69687.91 | 86.64 | 45.94 | 0 | 935 |
| Relay95 | 56280.78 | 69.97 | 37.11 | 0 | 934 |

For an aggregate across all groups, sum outputs and wall-clock nanoseconds in repetition zero. This weights each token once, includes cold prefill where applicable, and gives Dense 760.71, TeamDense 1764.84, Simd 3666.78 and Relay20 102053.90 tokens/s. The minimum warm pass ratio for Relay20 was 99.29. Timing will vary. The pass condition is 88× in every timed group including the slower warm pass with perfect reply agreement.

## What remains missing

The paired field can name the true winner on 2,119 of the 2,304 reference decisions. No change of the ranking function on these 512 classes can recover the other 185. Relay20 makes 1,203 incorrect selections even when the correct row is present. An exact solution must support escape to any vocabulary row and keep the state used by all six layers or compute an equivalent result.

Recent history is insufficient by itself. On Dense's actual trajectories, one pair of decisions has the same 32 most recent token IDs but different winners. The story case at prefix length 35 emits ID 297 and prior-fresh6 at length 100 emits ID 322. Position or earlier context could distinguish them. This observation only rules out predictors using the suffix alone.

The warm 88× budget is 14.13 microseconds. Relay20 uses 10.73, leaving about 3.40 microseconds per token for anything extra. Simd costs 264.52 microseconds. A serial strategy that pays for Relay20 every time and one Simd calculation per correction could afford corrections on about 1.3% of steps even with free detection and perfect existing caches. The audited miss rate is 60.2%. This is a budget for that specific strategy, not an impossibility result.

See `relay/README.md` for the key and value invariant, `../tt16/field/README.md` for training and controls, and `../../evidence/tt17` for evidence.
