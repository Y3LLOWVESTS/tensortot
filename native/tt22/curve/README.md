# Local gradients on the exponential

Run `bash scripts/tt22.sh curve` from the root. Use `confirm` and `fresh` for disjoint 48-token screens. See [setup and timing](../README.md).

The exponential in both attention and SiLU is smooth. Choose the nearest integer tick k to 8x/log(2), split it into an octave and one of eight phases, then reconstruct the anchor 2^(k/8) from an eight-value register and the exponent bits. The residual r = x − k log(2)/8 has magnitude at most log(2)/16 in real arithmetic. Ramp uses 1+r, Bend adds r²/2, and Cubic adds r³/6. Safe keeps Cubic and three matrix input digits. Outside the normal test interval the curve path falls back to scalar exp for that vector. This is an adapter inspired by phased reconstruction. The original integer geometry is unchanged.

The pointwise check uses 163,840 positions from −80 inclusive to 80 exclusive at spacing 1/1024. Maximum sampled relative errors were 9.661e−4, 1.407e−5 and 2.980e−7 respectively. Sampling checks implementation behavior. It offers no sequence-level error bound.

Fine and Spin rotate paired components in SIMD lanes and use the TT15 degree-seven range reduction in vectorized attention with three and two input digits respectively. Fine preserves all three digits in each matrix projection. This is the control for the cheaper curves. On the four screens curve, confirm, fresh and stress, Fine matched 31/31 at 3,426.4 tokens/s. Safe matched 31/31 at 3,398.0. Ramp matched 27/31. Its activation averaged 4.38 µs per input step against 6.20 for Spin. A cheaper local calculation alone was insufficient.
