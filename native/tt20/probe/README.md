# TT20 experiment 1 · What changes the winner?

Use the [pinned checkpoint](../../../README.md) and run from the TensorTot root on Intel macOS.

```bash
bash scripts/tt20.sh probe
run="$(cat runs/tt20/latest)"
cat "$run/probe.tsv"
```

The three original TT04 prompts each contribute their first eight Dense decisions. The [saved table](../../../evidence/tt20/probe/probe.tsv) has one row per decision. The probe compiles separately and skips teacher fitting. Its numbers describe changes in token choice. It does not measure throughput.

For each pending input the probe starts from the real Dense cache. It temporarily rewinds the current slot, recomputes the pending step under an intervention, then overwrites the slot with the ordinary Dense step. Earlier keys and values stay intact. Every unmodified final hidden vector must match the original Dense step bit for bit. Each continuation advances using only the original winner.

- `layer1` through `layer6` show the ID from normalizing each intermediate residual and applying the original vocabulary head. These are diagnostic readings. Intermediate states were never trained to be final predictions.
- `before_ff6` is the result immediately after layer six attention and before its feed-forward addition.
- `w1` through `w16` restrict attention in all six layers of the current step to the most recent 1, 2, 4, 8 or 16 positions, including the current one. The historical cache still carries information from earlier positions. This measurement cannot establish that a free-running truncated cache preserves replies.
- `self1` through `self6` allow only the current position in one layer while keeping all other attention reads. A difference is evidence that a particular read changed the decision in this context. Multiple interventions can affect the same token.

| Readout | Matches on 24 decisions |
|---|---:|
| After layers 1, 2, 3 | 0, 1, 6 |
| After layers 4, 5, 6 | 9, 12, 24 |
| Before final feed-forward | 17 |
| Windows 1, 2, 4, 8, 16 | 7, 12, 17, 17, 23 |
| Self only at layers 1 through 6 | 18, 14, 16, 16, 14, 17 |

On `boy` at step one, layer five favors ID 940 (“He”). Final attention changes it to ID 4335 (“Tom”). Restricting only that final attention step to self selects 940 again. The top-two final gap is 0.694288. On `forest` the first three readings favor “dog” and the last three favor “named”. On `story` layer five already favors the correct first piece “L”. These examples motivated retaining query-dependent context and checking the effect of a broader teacher corpus.
