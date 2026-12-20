# TT19 · Paired verification

Run `bash scripts/tt19.sh full` and `bash scripts/tt19-report.sh latest` from the repository root after [setup](../../../README.md). Inspect EchoPair, WidePair and SelectPair against Simd and Dense. All three use one active request. Pairing is within a sequence.

## Mechanism

The pending input is t and the proposed next token is g. The kernel reads each Q4 panel once for both positions and forms separate three-digit products. The two positions share unpacked coefficients, worker dispatches and scales. Each position has its own rotations and attention boundary. The query for t sees no key or value from g. The second query may use both. Six layers run before token selection. A position with one output slot left, a proposed EOS or a declined pair uses the ordinary Simd step.

1. Score the first position with the bounded head. Its winner determines the emitted ID.
2. If the winner is g, keep the second cache position, score its final state and emit the second winner too.
3. Otherwise rewind to immediately after t. The next iteration consumes the corrected winner and overwrites the discarded position. No proposed error enters the output or future attention.
4. End at EOS or the common cap. The timer includes drafting, body work, score search, correction, rewind and bookkeeping.

The serial reference for the paired kernel is Simd. A short startup test compares paired and sequential hidden-state bits, key and value bits across all layers and rewind behavior. Full generation additionally checks each paired reply against serial Simd. Dense agreement is measured independently. All 128 matched on this run. The numeric shortcuts inherited from Simd still require testing on new prompts.

## Routes and evidence

| Route | Rule | Accepted / tried, first pass across groups | Warm tokens/s |
|---|---|---:|---:|
| EchoPair | Use Compact whenever a pair fits | 2,495 / 7,333 | 3,040.48 |
| WidePair | Use the vectorized full Branch whenever a pair fits | 2,967 / 6,859 | 3,199.58 |
| SelectPair | Try Branch only at a vote gap of at least 4,096 | 568 / 649 | 3,898.13 |

The cut controls how much speculative work is attempted. It never permits an unverified token. Even on Dense histories only 683 of 773 high-gap choices were correct. The actual paired counts differ because successful pairs advance two positions. `pairs` counts attempts and `replay` counts rejected second positions. Their difference gives successful pairs. `start_ns` covers initialization and any timed prefill. The draft, body and head measurements are nested within total elapsed time. Accepted proposals do not remove the cost of computing both states. Serial Simd was faster overall.
