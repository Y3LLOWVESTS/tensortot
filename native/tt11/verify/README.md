# TT11 D · Check two causal positions together

Run `bash scripts/tt11.sh full` from the root. Inspect warm.tsv, cold.tsv, extended.tsv, confirm.tsv and the separate perfect.tsv. To inspect only archived findings use `bash scripts/tt11.sh review`.

At the start of a round there is one pending input t. A draft proposes g. Rewind the draft's temporary cache write. The dense network evaluates the two columns [t,g] in one call. The kernel unpacks a Q4 block once and accumulates two dot products in the same lane order as Dense. Both keys are written, but the query at position p reads only through p. The next query can see p+1.

If the first true winner differs from g, emit that winner, discard position p+1 and leave the winner pending. On a match, emit g and the target's second winner. The next pending input is that second winner. A single remaining output slot or a proposed EOS uses one ordinary target step. A real EOS terminates generation and earns no throughput credit. The conservative TT08 bound scores each relevant final state and preserves the smallest ID on ties.

| Method | When to pair |
|---|---|
| TwinRapid | Every eligible Rapid proposal |
| TwinRank | Every eligible Rank proposal |
| Route | Rank margin at least 2.5 |
| Select | Fold margin at least 2.5 |
| Bigram | At least four training observations and one follower accounting for at least three quarters |

Every skipped proposal goes through the single-position dense route. The margin affects scheduling only. A large gap never replaces verification.

For each live row, rounds plus accepted equals generated decisions including EOS. Proposed minus accepted counts discarded second positions. The rate includes all proposal work, both causal columns, fallback, the selected head calls and rewind. A schedule can improve on TeamDense only when saved steps outweigh these costs.

The separate perfect.tsv supplies correct guesses from the reference solely to measure what this particular kernel costs with no draft expense. It includes validation assertions. It is an optimistic diagnostic subject to timing noise, not a speed record or a universal upper bound. The gating decision uses live timings exclusively.
