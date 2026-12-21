# TT41 — Modular Color Ring

Preserve TT40's measured Flow route on the existing research/color-state-v1
checkout: six Relay layers, causal parallel prefix preparation, ordinary
KV state and the parallel certified bounded head. TT41 changes the arrangement
and execution of quantized coefficient blocks. It never substitutes a
token prediction for the actual transformer state.

## Ring arithmetic

A tile contains 16 output rows by 32 input coordinates, in the same number
of Q4 coefficient bytes as the original packed block. Each SIMD lane is
one complete output row, with adjacent coordinate pairs in its two bytes.
The scales stay alongside the tiles in row order. For each signed activation
digit x and unsigned nibble q, the centered dot is sum((q-8)*x). Pairwise
unsigned-byte by signed-byte products fit signed 16 bits. The complete
centered sum is in [-32512,32768]. Accumulate the products and subtract
8*sum(x) in the ring modulo 65536. Lift to signed 32 bits. The one positive
endpoint +32768 has the same low 16 bits as -32768, and is repaired when
all 32 input bytes are -128 and the centered result has that bit pattern.
All original weight nibbles and scales are inverse-audited at encoding.
The three original activation digits are quantized exactly as in Three.
Scale multiplication, digit combination and block addition retain the
original order. The output-head bounds use the same modular operation on
their existing four-bit midpoint field; all surviving scores still use
the original exact scoring kernel and lower-token-ID tie resolution.

## Higher-radix field

Modes are frozen separately for QKV, attention output and the fused FFN
in each layer. Mode 0 retains the Flow operator, mode 1 uses Ring, mode 2
uses Carry24 and mode 3 uses Wide16 (FFN only). Carry24 combines h and l as
z=254*h+l and computes the integer numerator 254*dot(w,z)+dot(w,tail).
The maximum magnitude fits signed 32-bit arithmetic. A final multiplication
by 1/64516 recovers the mathematical dot from all three digits; it changes
floating-point rounding, so complete context bit equality is not claimed.
Wide16 directly quantizes each activation block using one signed 16-bit
coordinate per position; its rounding also differs from Three. Both modes
continue through ordinary attention, rotary, residuals and all KV writes.
No approximate KV is silently replaced during generation.

## Frozen comparison

The existing 16 training starts calibrate the original head and layer-zero
cache. A small two-pass operator timing screen chooses exact Ring only
where it saves at least 3% in aggregate and median in both passes. Field
can choose Carry24 or Wide16 under the same local criterion. An independent
calibration-only whole-reply check removes direct Wide16 first after a
mismatch, then removes all altered-rounding paths after a second mismatch.
A separate calibrated head choice compares Ring bounds with TT40 bounds.
All routes are frozen before scored generation. Field may end up identical
to Ring; Ring may fall back to Flow. Neither is automatically a new win.

Evaluation uses the same 24 TT40 starts and eight additional held-out
starts checked for exact prompt overlap with the pinned teacher and known
prompts. Reference prefixes audit the forced Ring and selected exact state
and six KV writes against Three; both bounded heads are checked against
exhaustive scores. Field reports prefix errors and maximum hidden-state
difference, with bit equality also required when the selected schedule
retains exact arithmetic. Fresh independent generation is measured twice
in mirrored order on all 32 starts. Every generated token and stop is
compared with Dense. Timing includes prompt preparation and actual
autoregressive work, not setup, audit or operator calibration. The
break-even estimate includes incremental encoding and route calibration.
The extra encoded in-memory maps coexist with the originals and are
not a reduction in the GGUF artifact size.

Pass requires all 64 replies and repeat agreement, no reference prefix
errors, at least 3% time savings versus the exact TT40 Flow control on both
passes, no net reserved-set slowdown and a positive paired median.
Altered-rounding routes can only establish sample agreement. The 10x
Dense target is aspirational; no speedup is assumed from a new encoding.

Run from the color-state checkout root:

    bash scripts/tt41.sh micro

One synthetic check is available without the model:

    bash scripts/tt41.sh check

The pinned model, teacher cache and original sources are verified.
Results are written below runs/tt41 with source and result checksums.
