# TT24 — high-range field search

TT23 optimized the feed-forward stage while retaining the other expensive
transformer operations. TT24 instead targets **53×, 88× and 600× end-to-end**
relative to the original serial Dense decoder. These are acceptance gates,
not predictions. A candidate must generate every reference reply independently
and meet the speed gate on the same workload before the full suite is opened.

## Requirements and commands

Use the pinned TinyStories 15M Q4_0 GGUF with SHA-256
`6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04`,
macOS on Intel with AVX2/FMA, rustc, Bash, Git and shasum. The loader checks
the model hash. Put the file under models/ or ~/Downloads, or set TINY_GGUF.
The existing TT21 teacher preparation script reconstructs the frozen teacher
cache automatically if missing; the cache is checked against TT21's manifest.
No Ollama, network access, new dependency or hand-copied source is necessary.

From the TensorTot root:

```bash
bash scripts/tt24.sh fast horizon-v1
caffeinate -i bash scripts/tt24.sh exhaustive horizon-v1 28800
bash scripts/tt24.sh report horizon-v1
```

The fast arm runs 32 deliberately different configurations, including
verify-all controls. The exhaustive arm enumerates 792 configurations in a
finite, deterministic grid (the completed rows are skipped on restart).
It scans widths 4/16/32/64, support 2/4/8/16, mixtures of soft teacher votes
and winners, and selected confidence thresholds. Raw paths precede guarded
paths; the duration limits new trials rather than interrupting a trial
in progress. The fit and reference setup are outside this duration. Reports
can be read while a search is running. Do not run concurrent searches on
the same CPU when measuring performance. A new session name is required
if compiler or source changes. Ctrl-C and retry with the same session name;
if a stale lock remains, inspect its PID and remove the lock only after
confirming the process has exited. No results or model answers are overwritten
by a different session.

```bash
bash scripts/tt24.sh validate horizon-v1
```

Validation requires a frozen 53×+ all-matching stress configuration,
and normally starts automatically when such a winner is found.
The full suite comprises 152 historical starts plus 8 new 64-token starts.
Both speed and sequence identity must hold on this larger suite; a screening
pass is not a validated model. Do not use the new starts to tune this
session's model. There is no winner file when no stress candidate qualifies.

## Working principle

The static checkpoint is not read during a raw token decision. An integer
recurrent register carries history, including the last four tokens, first
and latest recognized subject, position, two opposing modular phases, two
decaying token-code waves and two decaying signed projections of the actual
GGUF token embeddings. These are K8DNZ-inspired experimental representations,
not a proven exact frustum reconstruction of the six transformer layers.

The two embedding drives are compiled offline from actual Q4 embedding rows,
using fixed signed projections and a scale normalization. During emission,
only small integers evolve. Teacher distributions are compiled by feature
address with a maximum of 64 scored IDs per row. Each row keeps normalized
soft-target mass and normalized winner frequency. The two are mixed in
integer arithmetic. The model can route to one row or combine multiple
rows, taking a union rather than intersecting candidates. The richer
eight-dimensional residual readout learns pairwise teacher score-gap
corrections via gradient descent, then quantizes its coefficients for
integer runtime dot products. This tests whether the cheap evolving
field expresses a teacher ranking correction, not simply the correct
candidate's presence. Regression, embedding normalization and transformer
reference inference are floating-point model adapters; the recurrent
field and readout at inference are fixed-point.

| Family | Mechanism |
|---|---|
| suffix-route | longest supported suffix |
| subject-route | retained first or latest subject |
| wave-route | phase/decay bucket or suffix fallback |
| suffix-blend | short + long suffix vote union |
| context-blend | suffix, subjects and position |
| phase-blend | suffix plus token-code waves |
| wide-residual | wider complementary contexts |
| all-fields | all non-embedding features |
| weight-wave | GGUF-derived wave features |
| weight-context | GGUF waves with subject and suffix |
| gradient-readout | learned score-gap correction |
| gradient-wide | richer candidate union and stronger correction |

Confidence guard variants lazily maintain the original TeamDense KV cache.
If uncertainty triggers a check, every not-yet-processed prefix token is
replayed before scoring the candidate exactly for that prefix. A previous
wrong draft accepted by the guard is not silently corrected; it remains in
the generated prefix. The always-check threshold 1001 is a control.
All prefix replay, checks, prompt processing, candidate lookup, scoring,
state updates and allocation costs are in generation timing. Fitting and
model load are separate. There is no access to gold tokens in generation,
no use of test targets in fitting, and no baseline slowdown imposed to
improve ratios.

## Measurement and evidence

The teacher is the TT21 frozen corpus: 512 streams, 32,705 decisions, and
16 scored targets per decision. Training excludes benchmark prefixes by
assertion. It is task- and checkpoint-specific distillation; it is not a
general full transformer weight representation. The screen consists of
7 historical difficult starts and 8 earlier development starts, with 1,264
Dense decisions on the archived run. Each candidate is independently
generated 24 times (draft) or twice (guarded). The separate fixed-Dense-history
audit measures draft hits and candidate coverage, not free-generation
accuracy. A reply matches only when its full ID vector and termination
match the Dense vector. The reported first_error column is the sum of
first differing 1-based indices in the first repetitions; per-case
reply IDs and first differences are in the companion .ids file.

The header specifies throughput, measured Dense and TeamDense rates,
multipliers, microseconds per emitted token, checks and replay steps.
Guard checks/replayed steps are summed over measured repetitions. The
rate counts candidate emission and therefore **must not be interpreted
as faithful teacher-equivalent throughput if replies fail**. Different
candidates can stop earlier or generate different lengths. Very fast
lookup loops can repeatedly emit ungrammatical patterns; neither their
rate nor coverage proves model equivalence. A complete match is required.

Archived first fast screen: evidence/tt24/fast. Baseline 672.8 tok/s;
600× target 2.477 us/token, 88× 16.891 us, 53× 28.046 us. 24/32 candidates
reached the 53× raw range and 22 reached 600×; none matched all replies
at those speeds. The largest raw rate was 6.09 million emitted draft
IDs/s (9,053.84×), with 470/1,264 correct on Dense histories and 0/15
replies. Suffix route yielded 538/1,264 hits; width 32 raised its shortlist
coverage to 1,126/1,264 without raising its hits. The verify-all
control restored 15/15 but reached at most 2.28× Dense. This directly
exposes the ranking and state-reconstruction cost gap, not a verified
inference breakthrough. The 8-coordinate residual fit is a deliberately
small approximation, and this initial screen does not establish that
more capacity can or cannot recover the teacher. Full validation has
not been opened. Exhaustive mode remains available to scan the longer
grid.

### Expanded screen (two short resumptions)

Two 12-second search windows after the first fast screen completed another
553 configurations, for 585 total, including all 576 unguarded configurations.
Their full row and ID evidence is archived under evidence/tt24/expanded.
486 measured at or above 600× raw; 576 reached 53× raw. No candidate
qualified at 53× or above. The best fixed-history ranking was 561/1,264
(44.38%). At width 64 the same ranker covered 1,187/1,264 (93.91%) at
811.30×, so 626 decisions had the correct token available but misranked.
At width 32 it reached 1,453.89× with 1,149/1,264 coverage.
The largest raw rate was 6,292,596 IDs/s, 9,977.02× against that
resumption's own Dense timing, not useful faithful generation.
Timings were collected on different sessions with fresh measured
baselines (not a single pooled benchmark); the comparable quantities
are the individual measured ratios and fixed-history counts. Remaining
207 configurations are guarded variants. These can be run with the
exhaustive command; on a new checkout the search starts fresh and
reproduces the teacher and reference data. The historical 585 results
are evidence, not pre-populated live session results.
