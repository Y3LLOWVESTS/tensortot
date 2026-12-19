# Can an orbit trace restore the missing history?

The TT11 Fold draft stops after the first attention calculation. Context adds two corrections indexed by the current token and the previous pair. Both use fixed 2,048-slot tables, so collisions are possible. History resets at the final prompt token. The first-layer attention cache still contains the prefix.

Orbit adds a 32-channel trace of the incoming embedding. Each pair samples an even and an odd harmonic from the existing integer field, separated by half a turn. The even component stays fixed and the odd component reverses sign. Construction asserts both relations. Embedding channels supply the sample coordinates. This mapping is a research assumption. It has no role in the fixed-frustum emission rule.

The adapter quantizes an embedding to signed bytes, applies those integer directions and updates the integer trace with three parts previous history and one part current projection. The normalized trace adjusts 256 class scores. Shuffle permutes the embedding channels before the same operations. Five deterministic margin-update passes average the residual weights. Samples with unavailable labels advance history and skip the update. The 64 calibration streams are separate from the benchmark. All corrections freeze before timing.

Run from the repository root with the checkpoint described in the parent README.

```bash
bash scripts/tt12.sh screen
d="$(cat runs/tt12/latest)"
cat "$d"/{warm,novel}-audit.tsv
```

Check corrections on fixed histories separately from complete replies. Across 1,280 decisions Fold got 475 right, Context 501, Orbit 503 and Shuffle 510. Orbit repaired 87 and broke 59. These controls give no evidence of an advantage specific to the orbit geometry. The 256-ID set excluded 214 correct choices.
