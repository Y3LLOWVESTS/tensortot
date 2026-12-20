# TT15 vocabulary experiments

Use `bash scripts/tt15.sh screen` for the quick Sketch and Quick comparison or `bash scripts/tt15.sh full` to see complete replies. Examine the head column in the profile and the first mismatch in the trial table. Calibrate only on the separate training stream. Do not adjust a cutoff after inspecting the evaluation set.

## Bound

A shared anchor lets the decoder express scores as an anchor score plus a residual dot product. With weight residual r, approximation u, query x and approximation v, the difference between r·x and u·v equals (r−u)·x + u·(x−v). Cauchy–Schwarz bounds its magnitude by ||r−u|| ||x|| + ||u|| ||x−v||. Any rejection also has to cover numerical rounding and preserve the original tie rule. The probe compares against scoring the same state exhaustively. Extra work in that diagnostic is separate from timed inference. The first pilot visited too many survivors to justify promoting this implementation. Its source remains in `filter.rs`.

## Sketch and Quick

A deterministic starting basis followed by repeated application of the calibration second moment and orthogonalization extracts 96 directions from the 288-dimensional output state. Integer pairs share dot-product work in that subspace. Competitive estimated rows get ordinary Q8 scores. A variance objective does not protect low-margin greedy decisions. The residual cutoff here is empirical. Inspect whole replies even if average error looks small. Sketch and Quick both missed all 18 replies in the second pilot.

## Control

Combined retains TT12's conservative search. Simd changes the feed-forward gate while using that search. This isolates the impact of vectorized gate evaluation from any empirical vocabulary filtering.
