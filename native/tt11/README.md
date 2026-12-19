# TT11 · Can Rapid keep 53× while matching Dense?

**No.** Five verification strategies preserved all 82 tested greedy replies. The fastest of these on the warm workload reached 1,672.9 tokens/s. TeamFine remained the fastest path with matching replies at 2,984.6 tokens/s. Fold generated 62,566.4 candidates/s but diverged on every warm reply.

This release adds four experiments to TensorTot commit `c9d9295b13c76a116c5ec8b9b98168102411ab94`. Run the commands below at the repository root. Start with the mechanism you want to inspect.

| Experiment | Question |
|---|---|
| [A · Error audit](audit/README.md) | How often does the correct answer fall outside the 256 choices? |
| [B · Distillation](distill/README.md) | Can more examples, a better list and a ranking objective improve the same projection? |
| [C · Folded projection](fold/README.md) | Can we combine two matrix operations and estimate one scalar? |
| [D · Causal verification](verify/README.md) | Can two positions share weights and safely recover from bad guesses? |

## Reproduce the run

The historical host was an Intel Mac running macOS 15.7.7 with AVX2, Rust 1.96.1, LLVM 22.1.2 and the macOS command line tools. The runner uses Bash and rustc directly. The external model file is required only for live measurements. Neither Ollama nor a running server participates.

Review the saved evidence offline first.

```bash
bash scripts/tt11.sh review
bash scripts/tt11-verify.sh
```

If you already have the original TinyStories 15M Q4_0 checkpoint, place it in models/ or Downloads, or export TINY_GGUF with its absolute path. Otherwise the earlier project record pins this revision. The download command refuses to overwrite an existing checkpoint.

```bash
mkdir -p models
test ! -e models/stories15M-q4_0.gguf && curl --fail --location --output models/stories15M-q4_0.gguf 'https://huggingface.co/ggml-org/models-moved/resolve/aa8fd9b9b46c50f05dd4eac3ba4ea456e5cdafaa/tinyllamas/stories15M-q4_0.gguf'
printf '%s  %s\n' '6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04' 'models/stories15M-q4_0.gguf' | shasum -a 256 -c -
```

Run the full benchmark and compare your output hashes with the saved launch.

```bash
bash scripts/tt11.sh full && bash scripts/tt11-verify.sh latest
```

Use `bash scripts/tt11.sh check` to compile only, or `bash scripts/tt11.sh screen` for one warm pass, the audit and the first eight cold cases. The verifier's latest mode expects an unmodified full run with the default cases. It checks output hashes including the drafts, the three audit tables, all local file hashes and the consistency of the throughput and match counts. It does not require matching CPU speed. Floating-point or toolchain changes may affect even a single tied decision. Compare the first differing case before interpreting speed.

## Run your own prompts

Pass an absolute TSV path as the second argument. Each line contains a positive output cap, a tab and comma-separated decimal input IDs. Use the same model vocabulary, including BOS if desired. No header. Inputs must be nonempty and distinct from the existing cases and training starts. IDs must be below 32,000. Input length minus one plus cap must fit 128 positions.

```bash
custom="$(mktemp)"
printf '24\t1,9038,2501,263,931\n' > "$custom"
bash scripts/tt11.sh screen "$custom"
```

Custom rows extend cold.tsv and fresh-audit.tsv. Compare them by case name starting with custom. Keep runs/ private because it includes input and output IDs. The strict default evidence comparison will differ on custom inputs. Use the runner's per-reply agreement and the launch's own results.sha256 instead.

## Reported measurements

The saved launch is `launch.tjHIA8` on December 19, 2026. The unmodified GGUF supplied all teacher decisions. The fixed K8DNZ observer repeated tick 256 and the expected emission. All neural arithmetic is isolated in the comparison adapter.

| Warm mode | tok/s | × Dense | × TeamDense | Whole replies | Accepted pairs / proposed |
|---|---:|---:|---:|---:|---:|
| Dense | 823.4 | 1.00 | 0.48 | 18/18 | — |
| TeamDense | 1,723.2 | 2.09 | 1.00 | 18/18 | — |
| TeamFine | 2,984.6 | 3.62 | 1.73 | 18/18 | — |
| Rapid | 48,038.4 | 58.34 | 27.88 | 0/18 | — |
| Larger | 46,039.4 | 55.91 | 26.72 | 0/18 | — |
| Rank | 46,972.5 | 57.05 | 27.26 | 0/18 | — |
| Fold | 62,566.4 | 75.98 | 36.31 | 0/18 | — |
| TwinRapid | 1,436.3 | 1.74 | 0.83 | 18/18 | 336/1,170 |
| TwinRank | 1,485.5 | 1.80 | 0.86 | 18/18 | 414/1,094 |
| Route | 1,610.9 | 1.96 | 0.93 | 18/18 | 56/66 |
| Select | 1,650.5 | 2.00 | 0.96 | 18/18 | 88/126 |
| Bigram | 1,672.9 | 2.03 | 0.97 | 18/18 | 86/104 |

The four unverified draft rows count candidates. All four missed all 34 replies they attempted. The 48 extended cases tested only the reference, TeamDense, TeamFine and the five verification methods. Each of these eight paths matched on all 82 distinct prompts. The warm Dense, TeamDense, TeamFine and Rapid token sequences were independently compared to the saved TT10 launch and matched their respective predecessors on all 18 starts.

| Same-history metric | Warm, 768 | Fresh, 512 | Confirmation, 512 |
|---|---:|---:|---:|
| Rapid correct | 219 | 139 | 132 |
| Winner absent | 191 | 144 | 117 |
| Wrong among available IDs | 358 | 229 | 263 |
| Larger | 269 | 176 | 159 |
| Winners | 288 | 206 | 176 |
| Rank | 307 | 211 | 210 |
| Fold | 286 | 187 | 193 |
| Rank list coverage | 643 | 450 | 446 |

All 1,792 same-history decisions combined give Rapid 490/1,792 and Rank 728/1,792. The difference is 238 additional correct next tokens. The initial 18 prompts were reused from TT10. The first eight cold prompts were examined in development. The last eight confirmation starts were added after the development screen and evaluated in the final full run. They use similar story language and cannot establish generalization beyond this workload.

### What prevents verified 53×

The shortlist matters. Even perfect selection among the old 256 IDs fails 191 times on the original 768 decisions. Rapid also ranks the wrong available ID on 358 steps. Reprojecting its reconstructed state over every row reaches only 235 correct. Fifty-three of 120 proposals with a gap of at least three were wrong across the warm and first fresh sets. Confidence alone cannot certify a winner.

The verification cost matters independently. Supplying free perfect guesses to this two-position kernel produced 2,052.1 tokens/s, about 487 μs per output. The TT10 target of 46,387.8 requires 21.56 μs. At that rate the measured Fold candidate cost of 15.98 μs leaves about 5.58 μs for sequential checking and repair under a one-draft-per-output assumption. The perfect-pair diagnostic is about 22.6 times too slow for the historical absolute target. It is a measurement for this design, not an impossibility result.

Even a hypothetical free confidence oracle that accepted every correct Rank guess and called TeamDense only on its 461 warm errors would pay roughly 348 μs in fallback time per decision at TeamDense's average rate. That illustration ignores differing error costs, drafting, scheduling and the hidden cost of maintaining valid later-layer keys and values. A fallback that needs missing cache state may cost substantially more.

Keep TeamFine as the empirical control. Keep Rank as the stronger draft and Fold as the inexpensive comparator. Before fitting another proposer, require a new way to maintain the deeper cache and verify the output within budget. A profitable verifier needs either a much cheaper representation of the actual model computation or a valid certificate covering both the decision and reusable state. The present result does not justify claiming an Ollama speedup.

### Timing and gate

Warm generation begins with identical dense prefixes up to the last pending input. The timer excludes building, model loading, calibration, allocating the reply vector and copying the shared starting cache. It includes worker activation, scoring, speculation, verification and rollback. The two passes rotate by case and reverse order. The first round also supplies the separate perfect-proposal diagnostic, outside live measurement. Rates divide total generated non-EOS output by total timed seconds. Whole-reply checks include the terminal ID or cap. Duplicated runs must give identical sequences.

Both cold groups include cache creation and prompt processing. The extended set uses the warm convention with one pass. Total nonrepeated reference output is 5,760 tokens. Setup after opening the model was 6.47 seconds. Calibration and preparing the comparison arms are shared in that number. Machine load, power and thermal conditions affect the rates.

A new verified path passes the internal gate only with matching replies across all four groups, at least 53.342× the paired Dense rate in each warm pass, and pooled warm throughput of at least 46,387.8 tokens/s. At this run's Dense speed, the relative threshold alone was 43,922.8. Both requirements are deliberately reported. A completed experiment can exit successfully with the scientific target unmet. The exit status indicates that the benchmark and correctness checks completed.

### Files and preservation

- [Saved evidence](../../evidence/tt11/summary.txt) includes per-trial TSV files, aggregate rates, audit counts, perfect-pair timings, toolchain and input hashes. Only digests of the generated ID files are committed.
- [Runner](../../scripts/tt11.sh) writes each run to a new ignored directory. [Evidence checker](../../scripts/tt11-verify.sh) reads that directory or the frozen records.
- The legacy source-only exporter omits required inputs. From a committed TT11 checkout, create a complete distributable snapshot with `git archive --format=zip --prefix=tensortot/ -o ../tensortot-research.zip HEAD`. Inspect changes before sharing later snapshots. Build products, local models and private runs are ignored.
- Future entries should include the working principle, the paired baseline, exact reproduction command, controlled inputs, per-case disagreements and retained result hashes. Record negative results beside the successes.
