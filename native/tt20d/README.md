# TT20D · Full benchmark after excluding evaluation prefixes

This is the primary TT20 replication. [TT20C](../tt20c/README.md) found 32 shared teacher histories on one of the 144 prompts in TT20B. Here all evaluation prompts are known only as inputs when fitting starts. The [prefix exclusion rule](strict/README.md) stops a training trajectory before any such prompt or its extension can supply a label. The run rebuilt calibration and teacher weights, refit row rankings and compared four versus twelve votes with the training data held fixed. Eight prompts are new relative to TT20. They were already tested in TT20B, so the last group is a repeat for this refinement.

## Run on Intel macOS

Use [the pinned model and prerequisites](../../README.md). Rust 1.96.1, macOS 15.7.7, AVX2, FMA and four CPU threads where supported were used for the recording. The first command below checks saved results without a model. The final three commands are sufficient to reproduce the benchmark. No previous run or generated training data is required.

```bash
bash scripts/tt20d-report.sh
bash scripts/tt20d.sh check
bash scripts/tt20d.sh full
bash scripts/tt20d-report.sh latest
```

For a quick intervention without teacher fitting run `bash scripts/tt20.sh probe`. To run this variant on just the original three prompts use `bash scripts/tt20d.sh micro`. For 18 use `screen`. Both still fit the teacher. The latest report requires the standard full run. The [TT20B input format](../tt20b/README.md) also works here. A custom full run changes the cutoff inputs and must be inspected separately.

## Results and interpretation

| Mode | Warm tokens/s | × Dense | × TeamDense | Whole replies | All-group tokens/s | × Dense | × TeamDense |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 862.32 | 1.000 | 0.454 | 144/144 | 722.80 | 1.000 | 0.430 |
| TeamDense | 1,899.18 | 2.202 | 1.000 | 144/144 | 1,681.53 | 2.326 | 1.000 |
| Simd | 3,331.69 | 3.864 | 1.754 | 144/144 | 3,605.06 | 4.988 | 2.144 |
| Recall | 489,539.75 | 567.704 | 257.764 | 0/144 | 521,021.77 | 720.842 | 309.849 |
| Wide | 302,749.64 | 351.089 | 159.411 | 0/144 | 338,466.02 | 468.273 | 201.284 |
| Near1536 | 5,006.78 | 5.806 | 2.636 | 84/144 | 4,225.39 | 5.846 | 2.513 |
| Near2048 | 4,903.93 | 5.687 | 2.582 | 95/144 | 4,137.84 | 5.725 | 2.461 |
| Near3072 | 4,453.69 | 5.165 | 2.345 | 117/144 | 3,897.94 | 5.393 | 2.318 |
| Near4096 | 4,166.10 | 4.831 | 2.194 | 126/144 | 3,647.25 | 5.046 | 2.169 |
| Cross | 3,550.56 | 4.117 | 1.870 | 139/144 | 3,204.04 | 4.433 | 1.905 |
| Proof | 3,982.42 | 4.618 | 2.097 | 144/144 | 3,509.41 | 4.855 | 2.087 |

[Group measurements](../../evidence/tt20d/) cover the original 98 prompts and 46 additional starts. Warm rates pool both rotations of 18 starts. All-group rates sum outputs and time over one pass per start. Warm and extended start with a shared prompt prefix excluding its last ID. The remaining six groups time prompt handling from input IDs. Decoder state is independent after the shared prompt. Each method emits until EOS or the same cap. Exact agreement compares all emitted IDs and stopping. Throughput excludes the EOS ID but charges its computation. Draft rates measure the tokens actually produced by those drafts, which may follow very different continuations.

The [fixed-history audit](../../evidence/tt20d/audit.tsv) uses the Dense history for each successive prediction, outside the timer. Recall matched 5,599/11,456 decisions (48.87%). Wide matched 5,787 (50.52%). The [first disagreements](../../evidence/tt20d/first.tsv) show why this did not become a single whole reply.

| First failure | Recall | Wide |
|---|---:|---:|
| Correct ID outside learned labels | 2 | 2 |
| Correct ID present with no active vote | 18 | 12 |
| Active vote lost on score or tie | 124 | 130 |
| Total starts with a failure | 144 | 144 |

Recall missed token one on 70 starts and failed within three tokens on 108. Wide missed token one on 67 and failed within three on 107. Neither reached nine decisions without an error. The 188 additional individual hits came with reduced throughput. A larger candidate list by itself cannot decide which token should win.

The four Near variants use the full body but score only the [training-selected rows and earlier input IDs](../tt20b/rank/README.md). Only 19 Dense decisions were outside Near4096's candidate set. Those decisions occurred in 18 replies. The first missing ID explains every first divergence of this variant. Cross fell back 8,736 times, changing 65 restricted winners, but missed five full replies. On the eight `second` prompts, Near4096 matched six, Cross seven, Simd and Proof eight each.

Proof treated Wide as a proposed ID, rescored it against the real hidden state and always searched competing rows using TT12's bounds. The search changed 5,669 predictions. Its warm mean was 5.00 microseconds for the draft, 200.87 for the body and 44.53 for projection and search. All of that work counts. At this run's Dense rate, 600× needs 517,389 tokens/s, or 1.933 microseconds total. Even the integrated draft alone exceeded the budget. The fit took 54.23 seconds outside the timing loop. The reference, team, Simd and Proof ID files agreed case by case with TT20B on all 144 starts.

The warm lead for Proof reversed over all groups. The fastest matching pooled result was Simd, 4.988× Dense. This recording supports no 600× matching claim or stable advantage over Simd. The highest-value unresolved question is how to reproduce the context-dependent score ordering supplied by the six layers without paying for them at every decision.

## Integrity

The saved report checks source hashes, case and mode counts, timing arithmetic, rates relative to both controls, per-pass agreement, first error positions and counts of missing rows. The latest report additionally checks raw ID digests, independently reconstructs matches, first differences, stops and emitted counts, and compares the new audits. Timing varies with CPU load and thermals. ID hashes refer to the pinned build environment. Generated histories, weights and binaries stay outside Git.
