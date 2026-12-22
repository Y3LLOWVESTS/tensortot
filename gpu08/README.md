# GPU08 · One climb through six weight fields

Run `bash scripts/gpu08.sh micro` in the TensorTot root on Intel macOS with Metal.
Use `bash scripts/gpu08.sh audit` to reproduce the separate untimed algebra experiment.
The runner reads the existing TT21 data and checks the SHA-256 of stories15M-q4_0.gguf.
Set TINY_GGUF for a custom location. Results go under runs/gpu08 and builds under build/gpu08.
The installer adds only gpu08 and scripts/gpu08.sh. No backend is selected.

## What is being tested

For each input position, one moving vector carries the six learned transformations.
Attention reads its own layer's prefix cache. Its update changes the input to the
feed-forward network. That update changes the input to the next layer. At the top,
the ordinary final normalization and Q8 vocabulary head select the next ID.
The next position starts a new climb with the updated key/value history.

The fixed-v1 fixture supplies the motion and tests its color pair separately.
All model-specific choices below are experimental. A color pair does not encode
a vocabulary ID here. The field still evaluates the original nonlinear functions.

## A single path with twelve updates

The fixed-v1 clock reaches lockstep at tick 128 and the upper rim at tick 256.
The original fixture uses different angular coordinates on the orbit and the rim.
The two dots stay half a turn apart throughout the climb. For m from 0 through 12,
put a boundary at climb tick `j_m = ceil(128 m / 12)`. The model's 288 coordinates
form a ring. A coordinate i lives in slot `(i + floor(288 angle / 2^32)) mod 288`.
The opposing strand carries i+144 for i from 0 through 143. This permutation
changes where coordinates are stored while preserving their logical order.

In logical coordinates, let D_m be the residual evaluated at the start of its
interval, alternating attention and feed-forward updates. On that interval the
ideal continuous path is `X(u) = X_m + (3u^2 - 2u^3) D_m` for 0 <= u <= 1.
The cubic reaches both endpoints with zero slope. The model adapter rounds
once on completion of each residual. The held D_m includes the model state
and causal history needed at that boundary.

The audit in check.rs lifts sample values exactly to a signed integer with 64
fractional bits, checking representability. The core in field.rs uses integer
turns, Q24 cubic weights, and checked integer accumulation. Each tick rotates
the ring and adds the change in weight times D_m. The changes sum exactly to
2^24. Thus the integrated endpoint is X_m + D_m in logical coordinates before
model rounding. The adapter checks every rounded coordinate against direct
addition and feeds the integrated result to the next calculation. The GPU uses
that endpoint identity to avoid evaluating the interior ticks.

## Results of the untimed Rust audit

Three pinned starts, indices 0, 16 and 31, with up to 16 decisions each.
Each candidate sees the same Dense token prefixes and maintains a separate
cache. Scores are compared by bit pattern across 15,072 unique output rows.
The reference and candidates share low-level projections and the output head.

| Layer input policy | Matching IDs | Final normalized states | Layer-position KV pairs | Scores |
| --- | ---: | ---: | ---: | ---: |
| Frozen6, all six read the initial embedding | 0/48 | 0/79 | 79/474 | 0/723456 |
| Pairs, refresh the input every two layers | 15/48 | 0/79 | 79/474 | 0/723456 |
| Trajectory, use the evolving state | 48/48 | 79/79 | 474/474 | 723456/723456 |

The first two approximations keep each layer's local attention-to-FFN dependency
and accumulate the residuals in order. Both fail. The third executes 10,112 climb
ticks across the 79 positions. All 273,024 residual coordinates match direct
addition at the boundaries. These checks establish sample agreement only.
The audit writes geometry.tsv and audit.tsv.

## Metal experiment

| Variant | Dispatches per ordinary decode position | Purpose |
| --- | ---: | --- |
| Context05 | 45 | GPU control |
| Orbit08 | 4 | One threadgroup carries all six transformations, then three output dispatches |
| FlatOrbit | 4 | Same Orbit shader with all ring shifts zero |
| Bands08 | 33 | Five parallel dispatches per layer, then three output dispatches |
| FlatBands | 33 | Same Bands shaders with all ring shifts zero |

Orbit uses a transposed copy of 186,624 packed Q4 blocks, checked against the
original, adding 3,732,480 bytes of weight data. Its single group may limit
parallelism. Bands folds normalization into projection work and keeps multiple
groups busy. The variants compile separately. Failed candidate warmups are skipped.
The flat comparisons measure the effect of moving coordinates in these kernels.
Dispatch counts differ from command buffer submissions. Earlier prompt positions
omit the final layer work after the cache write.

The micro run uses two mirrored passes and independent greedy GPU decoding.
The rate includes prefill, generation and readback, and excludes EOS from emitted
counts. Calibration, Dense comparisons, warmup, and snapshot checks are untimed.
The program checks Dense reply IDs, maximum aligned Dense KV drift <= 0.001,
and bitwise agreement with Context05 for every active KV and the last residual,
quantized head input and group winners. A candidate advances for further
measurement only if both passes show at least 1.03x wall throughput and a
device time improvement, with valid device timestamps. This small screen
cannot establish a general speedup. Compare the rotating and flat versions
directly before attributing any improvement to geometry. Read summary.txt
and replies.tsv in the printed run directory.
