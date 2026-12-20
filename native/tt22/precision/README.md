# Precision by matrix family

Run `bash scripts/tt22.sh stress`, then `bash scripts/tt22.sh isolate` and `bash scripts/tt22.sh blind` from the repository root. See [the protocol](../README.md) for caps and how to verify a run.

Digits refer to the signed base-254 activation expansion from TT06. The source GGUF stays Q4_0. First-layer cache hits retain the original precomputed values. Byte uses one digit on new products. Two uses two. Feed reduces feed-forward projections only. Late reduces those in layers four through six. On the first three prompts Byte passed, then it missed four of eight on check.

Stress deliberately selects TT12 Mixed/Fence and TT15 Swift failures. It uses their original caps. This is an adversarial diagnostic. Spin passed 4/7 despite its earlier 16/16 across confirm and fresh. Both Fine and Safe passed 7/7. The second run isolates projection groups against Fine. It repeats the stress prompts and adds eight previously unscored starts in blind. The same kernels were frozen for both groups.

| Two-digit region | Stress repeat | New prompts | Total |
|---|---:|---:|---:|
| None, Fine | 7/7 | 8/8 | 15/15 |
| Q2, QKV | 4/7 | 8/8 | 12/15 |
| O2, attention output | 5/7 | 8/8 | 13/15 |
| G2, gate/up | 7/7 | 7/8 | 14/15 |
| D2, down | 5/7 | 8/8 | 13/15 |
| Att2, QKV and output | 5/7 | 8/8 | 13/15 |
| Ffn2, gate/up and down | 2/7 | 8/8 | 10/15 |
| Spin, all | 4/7 | 7/8 | 11/15 |

Each two-digit placement lost at least one reply. A three-digit attention path cannot by itself protect the cache from earlier feed-forward errors. No thresholds or prompt-specific exceptions were used. The timing of individual rows varied, so these short screens are strongest as rejection tests.
