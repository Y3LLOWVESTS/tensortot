# TT21B · Recover omitted candidates with a live transformer state

The short TT21 runs showed that the 16-entry prior never contained every required ID in a single held-out reply. TT21B measures which omissions persist when each candidate receives a real score from an independently advanced six-layer Simd body.

## Run

Use [TT21 prerequisites](../tt21/README.md) and run from the repository root. The first command reads the archived rates. The second builds the teacher automatically on first use. The third summarizes that new run.

```bash
bash scripts/tt21b-report.sh
bash scripts/tt21b.sh
bash scripts/tt21b-report.sh latest
```

The test includes three probe prompts, eight development prompts and eight confirmation prompts from TT21. All 19 were previously examined in TT21. Each path generates independently from input IDs with its own cache and a 32- or 48-token cap. The two pass orders rotate by prompt and reverse direction. Runs must produce equal IDs on both passes. Timing includes prompt work, maintenance of the cache and candidate list, rescoring and selection. Training, static table construction and the post-run diagnostic are outside the timer.

## Method

[banks.rs](banks.rs) ranks candidate IDs by their smallest score deficit among the teacher's top 16 outputs. Ties use descending frequency then ascending ID. No test outputs enter the tables. The [TT20 roster](../tt20/repair/roster.rs) packs distinct rows in groups of 32 and scores earlier request tokens that fall outside the bank.

- Base retains the first 992 ranked rows.
- Next adds up to 64 other rows drawn from training successors of the current input ID. Each list is ordered by its smallest observed deficit, then token ID.
- Reserve combines the same conditional rule with a 2,048-row bank.
- All includes all 3,866 distinct candidates that appeared in teacher rankings. Six additional calibration rows fill the last tile. This limited bank has 3,872 of the 15,072 distinct output rows.

After decoding, each method's restricted vocabulary is reconstructed along Dense histories. The first omitted winner must match the independently generated first divergence. Dense, TeamDense and Simd serve as controls. The output comparison covers every token including an EOS stop. Training and test cases use the same pinned checkpoint.

| Mode | Tokens/s | × Dense | × TeamDense | Missing / 736 | Whole replies | Body µs/token | Head µs/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 720.1 | 1.000 | 0.434 | 0 | 19/19 | 1,177.85 | 208.55 |
| TeamDense | 1,661.1 | 2.307 | 1.000 | 0 | 19/19 | 519.11 | 79.95 |
| Simd | 3,346.4 | 4.647 | 2.015 | 0 | 19/19 | 248.22 | 48.11 |
| Base | 4,032.3 | 5.600 | 2.427 | 14 | 9/19 | 233.74 | 11.74 |
| Next | 3,732.5 | 5.183 | 2.247 | 6 | 14/19 | 244.52 | 20.93 |
| Reserve | 3,613.3 | 5.018 | 2.175 | 3 | 16/19 | 244.19 | 30.06 |
| All | 3,401.2 | 4.723 | 2.047 | 0 | 19/19 | 247.49 | 43.94 |

All reached 3,342 and 3,462 tokens/s on the individual passes. Simd reached 3,291 and 3,404. The pooled difference of about 1.6% is small for a two-pass study. The full body alone averaged 247.49 microseconds per emitted token, including prompt processing. The 600× budget at this screen's reference speed is 2.31 microseconds total. The teacher bank eliminated omissions on this sample. General coverage and a stable speed advantage remain open. The full suite was deferred while the draft still diverged and the six layers accounted for most of the matching path's time.

The [timing tables](../../evidence/tt21b/trials.tsv) preserve both passes. Run `bash scripts/tt21-verify.sh latest` after both grouped TT21 screens and TT21B for raw ID and timing checks.
