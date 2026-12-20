# TT20 · Where the draft diverges

Three stages connect a small causal intervention to an autonomous decoding experiment.

1. [Probe](probe/README.md) changes one attention read or window on 24 teacher decisions without fitting a new model.
2. [Paired query and key experiment](field/README.md) uses the checkpoint's first-layer weights, unmodified and shifted controls, and a larger independent teacher corpus.
3. [Restricted and seeded searches](repair/README.md) test which corrections can safely reuse the fast prediction.

## Run

Use the [root setup instructions](../../README.md) for the pinned GGUF, Intel macOS, AVX2, FMA, Bash and Rust. The saved build used Rust 1.96.1 and four worker threads where supported. Run from the repository root. The first command checks the stored evidence without the model. A fresh full run may take several minutes.

```bash
bash scripts/tt20-report.sh
bash scripts/tt20.sh check
bash scripts/tt20.sh probe
bash scripts/tt20.sh micro
bash scripts/tt20.sh full
bash scripts/tt20-report.sh latest
```

The probe, micro and 18-prompt `screen` modes are optional. They each change `runs/tt20/latest`. Only the standard full run can be checked against the saved full-run ID digests. Fit took 60.05 seconds here and is excluded from decoding throughput. The micro run still fits the teacher. The [pilot](../../evidence/tt20/pilot/) and [expanded micro test](../../evidence/tt20/micro/) record the earlier iterations at commits `e5a3ad3` and `cd95217`. The final runner includes the subsequent repairs.

## What the counters mean

All timings use one sequence at a time and greedy choices. A reply matches only when the entire token vector, including an EOS decision if present, equals Dense's vector. The throughput numerator excludes EOS. The score comparison runs after independent generation. The model never reads reference answers while generating. For the separate audit each method is reset to the Dense history at each decision. A union hit means at least one of the seven drafts had the correct answer. Selecting that answer would require additional information.

Warm (18 starts, two rotations) and extended (48) reuse prompt prefixes excluding the pending token. Cold (16), novel (16), holdout (16), extra (14) and blind (8) start from the input IDs with prompt work charged. These groups include the original 98, the remaining 30 TT19 cases and eight new cases. The last eight were added after development of the small screen. This is one TinyStories checkpoint on short constructed prompts. It measures fidelity to Dense and cannot establish general language quality.

The report pools both warm passes by total tokens divided by total duration. Its second rate counts each start once across all groups. Setup within the request, draft decisions, cache updates, corrections, retries and projection are charged. Per-stage timers are subsets of the total. Disk I/O, building the model, fitting the tables and offline auditing are outside the timer. The 600× gate requires the same decoder to match everywhere and reach that multiple in every measured group and pass.

## Results

| Mode | Warm tokens/s | × Dense | × TeamDense | Complete replies | All-group tokens/s |
|---|---:|---:|---:|---:|---:|
| Dense | 913.27 | 1.000 | 0.477 | 136/136 | 776.44 |
| TeamDense | 1,916.50 | 2.099 | 1.000 | 136/136 | 1,830.22 |
| Simd | 3,752.42 | 4.109 | 1.958 | 136/136 | 3,674.84 |
| Prune | 620,307.56 | 679.219 | 323.667 | 0/136 | 682,344.33 |
| More | 609,041.17 | 666.883 | 317.788 | 0/136 | 707,830.69 |
| Recall | 473,307.87 | 518.259 | 246.965 | 0/136 | 553,733.32 |
| Lens | 4,732.80 | 5.182 | 2.470 | 52/136 | 4,359.03 |
| Lock | 3,792.83 | 4.153 | 1.979 | 135/136 | 3,394.51 |
| Seeded | 3,973.27 | 4.351 | 2.073 | 136/136 | 3,604.45 |

Seeded led the warm matching paths. Simd led across the groups counted once. These measurements give no consistent speed advantage to the draft-assisted search. The 600× gate failed.

In the [audit](../../evidence/tt20/audit.tsv), Prune, Native, Orbit and Shift hit 4,825, 4,867, 4,883 and 4,845 of 10,688 decisions. Orbit gained 38 over Shift and 16 over Native. On the eight new prompts, Orbit and Prune both hit 332 of 768. Increasing training coverage added 403 hits from Prune to More. Recall added 51 more, reaching 5,279. Even choosing correctly among seven drafts with knowledge of the answer would have covered only 6,882 decisions. Their errors overlap.

## Verification

See [saved evidence](../../evidence/tt20/). The verifier checks source and measurement hashes, rate arithmetic, mode counts and first divergences. The `latest` option also verifies the raw ID files against the saved digests and independently compares vectors, stops, output counts and first differences. Prompt histories remain under ignored `runs/`. The [follow-up](../tt20b/README.md) tests the specific vocabulary omissions and adds eight more prompts.
