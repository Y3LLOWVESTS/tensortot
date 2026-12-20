# TT25 — strict high-range frontier scanner

TT24's broad sweep included guarded candidates that replayed the transformer
on uncertain predictions. Those controls restored agreement at roughly 2×,
which is not a viable solution to a 600× target. TT25 keeps TT24 intact
and instead searches local variations of the high-speed candidates.

## Run

The same Intel Mac, pinned TinyStories GGUF, Rust and frozen TT21 teacher
requirements as TT24 apply. See native/tt24/README.md.

Stop other benchmarks first. From the repository root:

```bash
caffeinate -i bash scripts/tt25.sh search frontier-v1 1800 600
bash scripts/tt25.sh report frontier-v1
```

The positional arguments after search are session, time budget in seconds,
minimum Dense multiplier (53, 88 or 600), optional trial cap (0 means
no cap), and optional TT24 live session name (default horizon-v1).
The floor is locked to the session; a new session is required to change
it. A stopped search can be resumed by the same command. The search can
finish early when the selected parents' local neighborhoods are exhausted.
The trial budget applies after fitting and timing the reference.

For a short diagnostic run limited to 100 candidates:

```bash
bash scripts/tt25.sh search quick-v1 90 600 100
```

An exact stress winner is frozen, and the script automatically validates
it against the full 160-start suite, including 8 new TT24 holdouts.
One can repeat the validation via the validate mode with the same floor.
No exact winner was found in the archived trial. Do not claim that
approximate output throughput is equivalent to faithful inference.

## Algorithm and working principle

TT25 imports TT24's existing field fitting, configurations and original
Dense / TeamDense engines without modifying them. It reads the archived
TT24 raw results and optional prior live TT24 session, rejects historical
seed rows below the requested floor and chooses a diversified set of
seeds by best next-token agreement, candidate coverage, prefix agreement,
speed, and per-family agreement. Those seed measurements are only
selection hints; all selected seeds are rebenchmarked on the current
hardware before admission. No r50/r200/r1001 verification route exists
in TT25's timed emission path. Dense is used only to build the independent
audit references, not to produce a proposed token.

Each accepted parent has a persistent configuration. A child modifies
exactly one parameter: mixture of winner frequency and soft votes,
contextual support, shortlist width, base or context weight, support
weighting, the strength/sign of the learned integer gradient readout,
or one extra context field. The scanner decides whether to prioritize
ranking or coverage mutations by comparing covered-but-wrong decisions
with missing-candidate decisions. It also retains high-coverage and
high-speed representatives, so the narrow high-hit models cannot eliminate
all decoding alternatives. These are localized empirical changes, not
a mathematical reconstruction of Dense's six-layer state.

Within a trial, the unassisted decoder generates every reply independently
16 times. All initial prompt carry updates, scratch allocation,
autoregressive decisions and state updates are timed. The lower of two
eight-repeat aggregate token rates is used for admission relative to
the newly measured Dense baseline. A separate audit on reference histories
records next-token hits and candidate coverage. The audit never supplies the
reference token to autonomous generation. Full reply agreement requires
the complete token sequence to match Dense across all repetitions.

Every tested child must independently meet the selected speed floor
before joining the high list or becoming a parent. Slow candidates
are omitted from terminal listings and parent selection, but their
summaries remain in the ledger to ensure rejected trials are not repeated.
Previously retained records retain their original measured ratios on
resume; they are not claimed to be fresh timings. New children use the
newly measured baseline, and a full exact winner has to pass a separate
full-suite timing gate. Timing remains subject to system load.

## Persistent session files

- ledger.tsv: all measured configurations, parent IDs, depth, audit
  metrics, speed, and admission bit.
- high.tsv: only admitted models at or above the locked floor.
- frontier.tsv: multi-objective leader list for subsequent mutations.
- floor: locked admission threshold.
- build.txt: pinned build inputs.
- winner / validation.tsv: exact stress winner and independent full
  validation measurements, if any.

The scanner reconstructs the leader pool from the ledger on resume.
Sub-floor parents are never used. This is finite local search, not a
guaranteed optimizer or proof of model equivalence. It may plateau.

## Archived first test

The 600× test was run in two invocations of 200 and 300 trials, respectively.
Of 500 total trials, 424 passed the speed gate and 76 did not; 401 accepted
records were mutations of accepted parents. The best high-rate ranking
result was 581/1264 (45.97%) at 2725.25× (2,048,859 emitted IDs/s).
A useful wide candidate reached 573/1264 with 1187/1264 coverage
at 1070.55×. All retained candidates still had zero of 15 complete replies
matching; no exact winner was found. The original TT24 raw search's
best audit agreement was 561/1264, so these local changes made
modest measurable ranking progress while maintaining the speed floor.
The two runs used individually measured Dense baselines rather than
one pooled baseline. Archived evidence is a compact configuration-level
ledger, not per-token traces for all 500 candidates.
