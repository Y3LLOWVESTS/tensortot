# Is the underlying Q4 field a sparse gradient?

Run `bash scripts/tt22.sh refine` then `cat "$(cat runs/tt22/refine)/curvature.tsv"`. The [pooled report](../README.md) includes totals. This diagnostic runs outside inference.

Each block contains 32 signed Q4 coefficients and one common scale. A piecewise linear reconstruction stores two initial values, then predicts 2b − a from the preceding pair a,b and pays a residual where the prediction changes slope. A long exact linear ramp would need no such corrections. The control reads position (13j + 7) mod 32. The paired transform forms two 16-value fields using the sum and difference of opposite entries. The two fields can be inverted by adding or subtracting and dividing by two. These are provisional layouts for the existing weights.

Across 42 matrices and 186,624 blocks, 5,332,470 of 5,598,720 interior positions required corrections. The permutation needed 5,333,659. After pairing, 5,049,930 of 5,225,472 positions needed corrections. No unpaired block was a single exact ramp. This test measures nonzero second differences, not compressed bytes or the entropy of the residuals. It does not rule out different learned coordinate orders or sparse structure outside each block.
