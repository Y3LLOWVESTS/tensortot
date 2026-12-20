# TT23 — automated search of feed-forward operations

TT23 is an experimental search program for the six-layer TinyStories 15M Q4_0
checkpoint. It uses the same Rust model adapter, greedy EOS rule, pinned model,
and TT22 Fine attention and vocabulary head. The search changes only the
feed-forward calculation. It has two modes: a small diagnostic set and a
finite, resumable parameter grid.

The 600× target remains a research objective. A fast reconstruction is not a
verified token generator. The search requires independent autoregressive
generation and retains unsuccessful measurements as evidence.

## Run it

Use the Intel Mac with the same AVX2/FMA toolchain as TT22. From the repository
root, set `TINY_GGUF` to the original GGUF if it is outside the normal
`models/` or Downloads locations. The runner checks its SHA-256. It prepares
the TT21 teacher cache if needed and checks the pinned teacher and TT21/TT22
source hashes.

```bash
bash scripts/tt23.sh fast search-v1
caffeinate -i bash scripts/tt23.sh exhaustive search-v1 28800
bash scripts/tt23.sh report search-v1
```

The last number is the time budget in seconds for the search process (excluding
compilation and initial model calibration before the search entry point).
Eight hours is the exhaustive default. A candidate that starts before the
deadline finishes and commits its result even if the deadline passes. The grid
is finite and a completed grid exits early. Reuse the same session name to
resume. Fast and exhaustive share the same rows: completed candidates are
skipped. Stop with Ctrl-C and resume using the same command. The lock prevents
concurrent writes to one session. After an abnormal termination that leaves a
lock, check the recorded PID and confirm that the process is gone before
removing the lock files. Use only one timed session at a time on this Mac.

For a short execution check:

```bash
bash scripts/tt23.sh smoke smoke-v1
```

Read progress from another Terminal in the repository:

```bash
bash scripts/tt23.sh report search-v1
```

When the search is done, evaluate a single frozen winner:

```bash
bash scripts/tt23.sh validate search-v1
```

Validation first repeats the top 12 stress survivors at most on the seven
historical stress cases plus the eight TT21 development cases. They must match
all 15 and beat Fine by at least 1%. Only the fastest relative to Fine is frozen
and evaluated on eight TT23 prompts that were excluded from fitting and search.
If nobody passes promotion, validation exits without using the holdout. Once
the winner is frozen, that search session is closed to further tuning.
If a frozen validation is interrupted, rerun validate with the same session
name. Further research after inspecting a held-out result requires a new
held-out prompt set, not simply a new session name.

## Search mechanisms

| Family | Experiment |
|---|---|
| 0 layout | Fuse the gate/up work by hidden channel, prepare expanded Q4 nibble panels, or fuse activation digits into one signed 24-bit integer dot. |
| 1 precision | Retain the third activation digit in large-scale input blocks and selectively omit it in smaller blocks. Gate/up and down can have different thresholds. |
| 2 sparse | Rank actual 32-neuron down contributions on training histories and calculate only the selected gate/up and down groups. |
| 3 field | Calculate selected groups and fit a small field to the omitted FFN contribution. Search coordinate order and basis width. |
| 4 delta | Calculate the original FFN periodically, then use the difference in a fitted projection from the last exact anchor. Each layer keeps its own offset. Optional early refresh compares the current normalized input's distance with the anchor. |
| 5 dynamic | Execute gate/up, rank current hidden blocks by squared activation, and selectively evaluate their down projection. |
| 6 flow | Calculate selected groups and predict the omitted contribution using current projected values, their causal first differences and phase-conditioned paired products. |

The field bases include individual coordinates ranked by training energy,
the original deterministic frustum wave bank, a bank under a learned
correlation-based permutation, the shuffled control, and a learned orthogonal
dictionary derived by removing representative activation directions. The
permuted native rows are a proposed mapping from activation coordinates to
field coordinates. The original fixed-point geometry is unchanged.

The fitted readout predicts the residual contribution of omitted neuron
groups. The contributions selected for direct evaluation retain their
original Q4 data and scales. Their sum and the estimated residual are added
before passing the state to the next layer. No test outputs are stored in the
field. All work to calculate the field, select groups, evaluate residual work,
and update the history is included in inference timing.

The integer radix candidate combines the original three signed digits
as `d0 * 254^2 + d1 * 254 + d2`. Its worst-case block sum is bounded by
`32 * 8 * 127 * (254^2 + 254 + 1) < 2^31`. It computes the first two
digits together in signed 16-bit pairs and adds the third using a 32-bit
accumulator. Floating-point reconstruction can round differently from Fine.
The longer search evaluates this layout and the ordinary packed/expanded
layouts on different groups of layers.

The exhaustive grid is exhaustive over the enumerated parameter values,
including several layer masks, budgets of retained neuron groups, field
dimensions, phases via the inherited paired schedule, refresh intervals, and
precision thresholds. Delta configurations also search an empirical
input-distance limit. In family 4 the gate cutoff field is the distance in
percent of the anchor input norm that triggers an early exact refresh, with
zero disabling this rule. It does not enumerate every possible algorithm or
guarantee the throughput target. Families with a recorded survivor receive
priority on the next exhaustive invocation. Failed families remain in the grid.
The exact list for the current invocation is in `plan.tsv`.

## Progressive comparison

1. Capture real Fine FFN inputs and outputs from separate training and operator
   screen trajectories. Streams whose teacher indices are 0 modulo 32 are for
   fitting, and 16 modulo 32 are for the numerical screen. Both include prompt
   positions and up to 12 continuation inputs. They can share common language
   prefixes. Capture stops before any evaluation prompt becomes a prefix.
2. Fit each candidate using only the training partition. Measure relative L2
   error against Fine on the screen, separately for each of the six layers.
   The largest layer error must be no greater than 1%. This tunable research
   filter is an empirical screening threshold, not a correctness proof.
3. Measure complete FFN work across all six layers for every input step of the
   screen, including state resets, field evaluation and exact refreshes. Use
   three alternating Fine/candidate passes, with an extra comparison for
   near-ties. Require at least a 1% operator gain. Fast reports diagnostic
   timing even when reconstruction fails. Exhaustive skips this timing for
   candidates that already fail the numerical filter.
4. Generate independently on the seven historical stress prompts and compare
   with fresh Dense replies, including EOS and caps. Every candidate receives
   its own KV and field memory. Fine and the candidate run twice in reversed
   order and all operations are charged. Dense and TeamDense reference times
   come from the beginning of the search invocation. Require all seven
   replies and a 1% end-to-end speed gain over Fine for promotion.
5. Freeze a single winner after the promotion procedure described above and
   evaluate the eight held-out prompts. A result with complete matches is
   empirical agreement on the declared workload. Use the established larger
   benchmark before making broader claims. The head, attention and other
   stages still execute for each emitted token.

Cached weight layouts, field fitting, capture and model calibration occur
before timed generation. These setup costs can matter for a short session.
The fitting time per candidate is also logged separately. Throughput counts
non-EOS generated tokens and includes prompt processing, cache allocation and
destruction, state updates and the complete head. Ratios are based on measured
rates, never on the old 107 µs estimate. Candidates failing a filter show
0/0 for generation that did not run.

## Reproducible output

The session lives under `runs/tt23/<session>/`:

- `build.txt` fixes the model digest, compiler, flags and source hashes.
  Resuming requires an identical build manifest.
- `header.tsv` describes the individual candidate tables.
- `results/<id>.tsv` is one atomic checkpoint per finished candidate, with
  configuration, outcome, error, measured operator cost, stress matches,
  absolute and relative generation rates, refresh count and fit time.
- `cases/<id>.tsv` contains per-case match flags and first divergence positions
  for the candidates that entered generation.
- `promotion.tsv`, `frozen.txt`, `validation.tsv` and
  `validation-cases.tsv` record the final selection and held-out result when
  the respective stages execute. Fine and TeamDense match flags are also
  reported per case.
- `summary.txt` contains compact progress. Exhaustive reports every 25 new
  candidates and every survivor while all candidate records remain on disk.

The identity format is `f-k-n-b-r-t-g-d-l` with numeric values for family,
kernel, retained groups, basis, rank, refresh interval, gate and down cutoff
percentage, and the six-bit layer mask. Kernel bit 1 expands gate/up nibbles,
bit 2 expands down nibbles, bit 8 uses merged integer gate/up, bit 16 uses
merged down. Kernel 4 uses the original packed values with fused gate/up.
Basis IDs 0–4 correspond to the five bases in the order described above.
No weights, generated binaries or token histories are committed to Git.

The earlier experiments retain their own source and evidence. TT23 is a
research tool and its results are specific to the pinned checkpoint, test
prompts and hardware. Its new implementation and runner are tracked in Git.
