# TT19 · Can a fast draft survive correction?

**Result for launch `xzi3LK`.** No path achieved both 600× Dense and 128/128 matches. Compact ran at 775.61× and Prune at 735.45× on warm prompts. Both matched 0/128. Simd was the fastest matching implementation at 4.75×. The fastest new matching implementation, SelectPair, reached 4.48×.

## Run and review

Use the root [setup instructions](../../README.md) for Intel macOS, AVX2, FMA, Rust and the pinned TinyStories model. From the repository root run one of the following sequences.

```bash
bash scripts/tt19-report.sh
bash scripts/tt19.sh check
bash scripts/tt19.sh full
bash scripts/tt19-report.sh latest
```

The first line verifies the saved evidence and recomputes results without the checkpoint. The check invocation validates the dependencies, checkpoint and native build. A full run creates a unique `runs/tt19/launch.*` directory and writes `runs/tt19/latest` on completion. A shorter `bash scripts/tt19.sh screen` does one warm rotation and the warm audit. The latest verifier expects the complete standard suite. It will reject a screen or a custom run. To print the historical console summary use `bash scripts/tt19.sh review`.

Custom tests use an absolute path as the second argument of `full`. Each line contains an output cap, a tab and comma-separated input token IDs, with no header. Supply the BOS ID if wanted. The prompt must be nonempty and the prompt length plus cap must be at most 129. IDs are between 0 and 31,999. Duplicates and matches to training starts are rejected. The new cases join the cold group. Keep the input file and local run together. Read the resulting rates directly and verify the local checksum manifest.

```bash
run="$(cat runs/tt19/latest)"
(cd "$run" && shasum -a 256 -qc results.sha256)
cat "$run/cold-rates.tsv"
```

## Design and sequence of experiments

1. [Compact](draft/README.md) reduces Orbit table traffic, preserving Echo’s copy decision and rerunning uncertain scores. A first warm screen produced 647,349 candidates/s and the same 0/18 as Echo. On fixed histories, 423 of 488 errors had a winner in the table.
2. [Branch](draft/README.md) learns interactions and older context from 256 separate starts. Training changes along with the architecture. It got 354/768 warm decisions versus 280 for Echo. Strong margins still made errors.
3. [EchoPair, WidePair and SelectPair](verify/README.md) share unpacked weights across two causally ordered positions. Rejection discards the extra position before the next step. SelectPair spends work on a second position only on a strong proposal. The verifier decides all outputs.
4. [Carry](body/README.md) changes the body’s arithmetic instead of relying on the draft. It matched 128/128, but lost speed on warm prompts.
5. [Vector and Prune](draft/README.md) test whether sparse voting can stay within the draft budget. Vector retains all Branch votes. Prune uses four per feature. Six additional prompts were added for this final pass, following eight introduced in the pilot.

The [122-case pilot](../../evidence/tt19/pilot/summary.txt) ran at commit `a7189fcf7b2f1c28c7e4c1e6e9d0c52daa570196`. To reproduce its code without changing the current checkout, use a separate worktree with an absolute checkpoint path. The pilot group labels are local to each group. The final run prefixes the new cases with `tt19-` to keep labels unique across groups.

```bash
git worktree add --detach ../tensortot-tt19-pilot a7189fcf7b2f1c28c7e4c1e6e9d0c52daa570196
(cd ../tensortot-tt19-pilot && bash scripts/tt19.sh full)
```

## Protocol

One independent greedy sequence runs at a time. Every implementation receives identical prompt IDs and stops on token 2 or at the case cap. The comparisons include the whole sequence and any EOS. EOS work stays in the timer and does not earn an extra output token. The benchmark rotates order and reverses the second warm pass. Results are pooled as total non-EOS tokens divided by total elapsed time. The implementation checks repeated output determinism. It compares replies after all timed paths have generated. No draft, verifier or training step receives a test continuation.

| Group | Starts | Prompt work | Rotations |
|---|---:|---|---:|
| warm | 18 | Shared prefix up to the last input, forked before timing | 2 |
| cold | 16 | Timed from an empty cache | 1 |
| novel | 16 | Timed from an empty cache | 1 |
| extended | 48 | Same prefix policy as warm | 1 |
| holdout | 16 | Timed from an empty cache | 1 |
| extra | 14 | Timed from an empty cache | 1 |

The first four groups cover the old 98 cases. Holdout was already used by TT18. Extra consists of eight pilot prompts plus six further starts. All are distinct by input IDs. They are short English prompts in the same domain. Treat this as a regression suite. Generalization requires a separate blinded study. Fit and compilation costs are separate. The final run took 24.19 seconds for setup and fitting, and another 0.056 seconds for the search tables and plans. Draft timings include reading the prompt into their own state. Dense uses the existing original six-layer path. Simd uses the same model with three-digit activations, a vector gate and bounded vocabulary search. Its internal arithmetic differs from Dense. Complete matches are empirical.

## Measured outcome

| Implementation | Warm tokens/s | × Dense | × TeamDense | Full replies | All groups tokens/s, one pass |
|---|---:|---:|---:|---:|---:|
| Dense | 869.33 | 1.00 | 0.44 | 128/128 | 729.02 |
| TeamDense | 1,964.71 | 2.26 | 1.00 | 128/128 | 1,736.35 |
| Simd | 4,128.06 | 4.75 | 2.10 | 128/128 | 3,561.80 |
| Echo | 366,161.09 | 421.20 | 186.37 | 0/128 | 387,479.28 |
| Compact | 674,265.91 | 775.61 | 343.19 | 0/128 | 680,700.49 |
| Branch | 289,867.38 | 333.44 | 147.54 | 0/128 | 326,517.02 |
| EchoPair | 3,040.48 | 3.50 | 1.55 | 128/128 | 2,799.41 |
| WidePair | 3,199.58 | 3.68 | 1.63 | 128/128 | 2,974.39 |
| SelectPair | 3,898.13 | 4.48 | 1.98 | 128/128 | 3,514.64 |
| Carry | 2,921.58 | 3.36 | 1.49 | 128/128 | 3,448.54 |
| Vector | 357,611.16 | 411.36 | 182.02 | 0/128 | 388,444.69 |
| Prune | 639,352.39 | 735.45 | 325.42 | 0/128 | 752,276.77 |

The gate requires the same implementation to match all replies and clear 600× Dense in each group and warm rotation. Even the less restrictive comparison of average warm throughput and full-suite agreement has no winner. Proposals and retracted positions receive no credit in verified throughput.

### Where the errors arise

- Echo missed the first decision on 100 prompts. For 120 of the 128 first divergences the correct ID was already in the bank. Expanding the vocabulary alone cannot fix those rankings.
- Echo, Branch and Prune all missed token one on 51 prompts. Compact duplicates Echo and Vector duplicates Branch. Even a selector that knew which draft to choose could not match more than 77 of the 128 complete replies using only those choices. This ceiling applies to the measured choices and excludes any new scoring or correction.
- On 9,920 Dense-history decisions, Echo got 3,761 correct. Of 6,159 errors, 5,359 involved in-bank winners and 800 involved outside winners. On 598 decisions the target was both outside the 512 rows and absent from the earlier history. A copy operation cannot generate such an ID.
- Grouping histories by the 16 mapped Orbit slots yields 9,724 signatures. Summing the minority target counts within each group gives a lower bound of 13 errors for any deterministic predictor using only that signature. Echo also sees the original history through its copy rule. This bound applies only to the table input.
- Branch got 4,609 and Prune 4,493 of the 9,920 decisions. For the 1,344 extra decisions, Echo, Branch and Prune got 485, 547 and 536 respectively. The historical 2,304-decision audit remains separate and matches TT18 byte for byte.

### Where the time goes

The warm target is about 521,601 tokens/s, or 1.917 microseconds per committed token. Generating one Compact proposal already costs about 1.48 microseconds. A serial one-proposal verifier would have about 0.43 microseconds left on average. Simd alone spends about 199.08 microseconds in the body and 42.76 in the head. Replacing the entire head with a free correct decision at that measured body cost would yield about 5,023 tokens/s.

At widths 2, 4 and 8 the hypothetical Echo verifier advances 1.336, 1.529 and 1.584 decisions per round. These are counts on Dense histories. The calculation accepts the correct prefix plus one correction, or the whole block on a perfect proposal. It assumes the verifier can supply the actual winner at the first error. It gives no free verification or hardware speedup. Even the eight-position design would need to finish a complete round in roughly three microseconds at that yield and the warm target. The most useful unresolved problem is how to preserve and use context that separates the conflicting histories for substantially less than a full transformer step.

## Evidence and checks

- `<group>.tsv` contains the mode, pass, non-EOS count, elapsed nanoseconds, agreement, first error, stop cause, score counts, retries, paired attempts and timing components. The total includes bookkeeping. For paired paths, the body includes rejected computations and the head includes correction. See the individual READMEs for mode-specific counters.
- `<group>-rates.tsv` contains pooled and worst-pass ratios. `diagnosis.tsv` records the Dense-history error decomposition, prefix lengths, block counts and draft agreement by case. `audit.tsv` preserves the TT18 audit definition. These diagnostics run after timing.
- `build.txt` records the Rust version, host target, compiler flags, hashes and thread count. `results.sha256` covers archived evidence. Prompt histories stay local. `ids.sha256` allows a fresh full run to compare actual input and output IDs with the archived hashes.
- `bash scripts/tt19-verify.sh latest` checks the local manifests and ID hashes, compares audits and recomputes the rates, ratios, counts and first-error checks. `bash scripts/tt19-report.sh latest` also prints the cost and feasibility breakdown. Hot-path timings vary by launch. Small differences in ordering are inconclusive without repeated runs.

## Clean checkout reproduction

Launch `TIZH2K` used a fresh clone of `cad737d` fast-forwarded to `ecef12662f2ea1385e43b18b1d37fde6db5ec3ed` on the same Mac. This run rebuilt from source with the external pinned checkpoint. The binary digest, six ID file hashes, diagnosis and TT18 audit were identical across the two full runs. This checks local reproducibility on the same hardware. Throughput varies across launches.

| Warm result | Original tokens/s | Repeat tokens/s | Repeat vs Dense | Repeat complete matches |
|---|---:|---:|---:|---:|
| Dense | 869.33 | 832.67 | 1.00× | 128/128 |
| TeamDense | 1,964.71 | 1,900.03 | 2.28× | 128/128 |
| Simd | 4,128.06 | 4,056.74 | 4.87× | 128/128 |
| SelectPair | 3,898.13 | 3,805.71 | 4.57× | 128/128 |
| Compact | 674,265.91 | 671,479.23 | 806.41× | 0/128 |
| Prune | 639,352.39 | 630,500.46 | 757.20× | 0/128 |

Use `bash scripts/tt19-report.sh repeat` to recompute the [repeat results](../../evidence/tt19/repeat/summary.txt). The latest verifier also reads each local raw ID record. It checks the shared prompt and cap, emitted count, stop reason, first difference and whole reply against the corresponding Dense row.
