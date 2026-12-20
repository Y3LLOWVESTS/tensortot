# Static frustum map

Run `bash scripts/tt22.sh check` and inspect `cat "$(cat runs/tt22/check)/error.tsv"` from the root. See [setup](../README.md).

The fixed-point TT04 path generator produces 24 even and 24 odd wave channels, arranged in three tiles over 288 coordinates. Opposite samples preserve the even component and reverse the odd component. The floating-point adapter projects the normalized feed-forward input onto these channels. A separate ridge fit per layer predicts the full 288-value output. Shuffled permutes coordinates with the same frequencies and fit size. Linear uses all 288 coordinates. LastWave changes just layer six. This placement of hidden dimensions on the frustum is an experimental assumption.

Errors are sums of squared deviations divided by summed squared target magnitude. Zero is perfect and one is the error of predicting zero. The previous-step comparison begins each prompt at zero. On check, layer six scored 0.564 with Orbit, 0.541 shuffled and 0.412 with the affine model. Even the last-layer-only replacement failed 8/8 replies. Orbit generated 4,932 tokens/s and matched 0/8. The observed error measures one small fit and cannot establish what a larger learned representation could recover.
