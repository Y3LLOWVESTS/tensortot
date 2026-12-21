# TT33 | Adaptive precision and attention cache replay

TT32's historical run spent 204.04 microseconds per output on the Proof24 body.
The 400x budget was 3.636 microseconds for the whole decoder. Removing the head
alone would still leave the body over 56 times that budget. TT22's Spin path
lost three of seven stress replies. TT12 traced a previous failure to the
attention history. TT33 tests whether precision can be spent only where a
decision is sensitive, and how much of the history must be rebuilt.

Run "bash scripts/tt33.sh micro" from TensorTot on the Intel Mac. The single run
includes TT32's historical micro cases, its three previously seen shorter cases,
the remaining TT22 stress cases and three new 64-token prompts. The optional
full mode also includes the other archived prompts. All groups share one frozen
calibration. The input SHA-256 file pins the compiler dependencies and teacher
manifests. The model and fixed-v1 integer mechanism stay unchanged. The floating
point operations are in the model adapter.

## Five paths

* Proof24 uses the frozen TT24 draft, TT15 three-digit body and TT20 seeded
  bounded head in the common timing harness.
* Three uses paired gate/up evaluation, paired rotation, vector attention
  and three activation digits. Two uses two digits on the same live products.
  Both retain the precomputed first-layer rows. The digits are signed base-254
  activation terms. The checkpoint remains Q4_0.
* Replay4 and ReplayAll start from Two. At a risky step they rewind the cache,
  run the original Proof24 body on already committed input IDs and choose the
  current output using the full bounded head. Replay4 goes back up to four
  positions since the previous repair. Earlier lower-precision entries can
  persist. ReplayAll rebuilds every pending position since the last complete
  repair or prompt prefill. Neither policy can change earlier emissions.

Every arm uses identical three-digit prompt prefill up to the last pending token.
Each timed reply starts with an empty cache. Prefix preparation, all retries,
rescoring and cache handling count. Results include EOS in token counts as in
TT32. Compilation, common training, calibration, references and diagnostic
replays are outside the experimental generation timer. Two passes reverse both
case and arm order. Repeated prompts are timing repeats. Only the three new
prompts are new to this experiment. They are short, hand-written, in-domain
examples. Generalization needs independent evidence.

## Decision rule

For provisional winner a and competitor b compare the score gap with
r times the Euclidean length of w_a - w_b. This uses the actual dequantized
output pair. On 32 independent training streams compare the two paths at
the same token history. Take the largest positive decrease in the pair gap
per unit row separation among rivals within 0.25 score units or the precise
winner. Freeze r at 1.25 times that value with a floor of 0.001. These are
experimental choices. The observed radius supplies no worst-case guarantee.

The original envelope verifies that row norms are below one. Thus any candidate
that can trigger the rule is within 2r of the leader. Both TT12 pruning stages
are widened by this amount plus 0.0001 for rounding. Surviving candidates get
a full original row dot. The audit checks the screen's winner and trigger
against an exhaustive 15,072-row head on each evaluated reference prefix.
ReplayAll also checks the rebuilt final state and newest keys and values
against a separate uninterrupted three-digit computation after each trigger.
The Dense comparison still determines agreement. Arithmetic in the three-digit
kernel differs from serial Dense.

## Reading the result

The primary screen requires every independent reply and stop to match Dense,
repeatable IDs, no remaining fixed-prefix errors, at least one observed repair,
both three-digit controls passing, and at least 1.03x the faster control in
each pooled pass. The 3% threshold is a practical screening choice, with no
statistical significance implied. The separate 400x line concerns pooled
throughput relative to serial Dense. Neither screen establishes universal
correctness. A fast run that diverges cannot qualify.

* references.tsv records prompts, limits, Dense IDs and both reference times.
* replies.tsv records each independent reply, first divergence (1-based, 0 for
  agreement), timing, replays and changed decisions. Proof24 head time includes
  hint selection. Total elapsed time is the basis for comparisons.
* groups.tsv separates the four sample groups and totals across both passes.
* audit.tsv separates fixes, unflagged misses, regressions and remaining
  errors on Dense prefixes for each live repair policy.
* depth.tsv records only errors of the unguarded Two path on Dense histories.
  At each error, fork the identical cache and separately rebuild the last 1,
  4, 16, or all decode positions after prefill. Every branch uses the same
  committed inputs. Count recoveries independently. Longer replay can change a
  decision in either direction. This diagnostic has access to the correct
  history and earns no speed credit.

Inspect summary.txt first. Inconclusive means one cannot infer a working
repair mechanism on this sample. Results land in runs/tt33 with a new directory
per launch. An interrupted run leaves the prior latest pointer intact.
