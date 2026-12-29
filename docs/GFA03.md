# GFA03 · Complementary input fields

Does the same input-dependent lookup table pay for itself across two projections? This screen evaluates layer zero gate and up weights for the same signed-byte fixture. It is an operator experiment. It does not load an inference engine, generate tokens or compare quality.

## Run from the TensorTot root

Use an Intel Mac with AVX2 and F16C, Bash, shasum and a recent stable rustc (tested with 1.96.1). The only source dependencies outside native/gfa03 are the existing native/glimmer02/main.rs inventory reader and native/glimmer04/main.rs packed baseline. No network access, additional crates, model conversion tools or GFA01/02 patches required.

```bash
bash scripts/gfa03.sh check
bash scripts/gfa03.sh stream
```

Check is model-free. Stream includes the resident measurement. For resident only use `bash scripts/gfa03.sh screen`. See the repository README for obtaining the benchmark file Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf separately. Resolution order is GFA_MODEL, models/, then ~/Downloads/. Use `bash scripts/gfa03.sh verify` on a new checkpoint to check the full SHA-256. The fast screen pins both sample hashes and checks file size, GGUF metadata, tensor dimensions and non-overlap. Never publish weights or generated binaries.

Outputs go under ignored runs/gfa03/screen.*. The last line shows the directory. The [reference report](../evidence/gfa03/report.txt), [manifest](../evidence/gfa03/manifest.txt), [resident timings](../evidence/gfa03/times.tsv) and [read plus compute timings](../evidence/gfa03/stream.tsv) are included. Compare identities, exactness and sizes across runs. Timings vary.

## Mathematical contract

For each quartet of signed inputs, define F(m) as the sum over positions whose mask bits are set. Construct entries 0 through 7, then fill F(15−m) = A−F(m), where A is the sum of the quartet. Opposite positions are defined by complement, a proposed algebraic interpretation of half-turn pairing. This does not simulate frustum dynamics. Expand the complementary results once during input preparation. Small tables supply the low and high bytes to AVX2 shuffles on 16 rows together. Build time and input sums are charged to each invocation.

For each row and group of 32 codes, the four-plane kernel evaluates the unsigned dot via four binary masks per quartet, weighted by 1, 2, 4 and 8. The three-plane version fits one center c per row per group by maximizing the count within ±3 (lowest c wins ties). Encode q as r = q−c+3 when it fits, otherwise r = 7 and append the original nibble. For A32 = sum of group inputs, the dot is

```text
(c−3) A32 + sum over quartets of [F(m0) + 2 F(m1) + 4 F(m2)]
          + sum over exceptions of (q−c−4) x
```

Intersection of the three masks locates all escapes without another position stream. Corrections are scalar in this version. Both formats retain the original 16-byte block headers. Each stripe contains 16 rows, ordered by block, then group. The four-plane record uses 256 bytes per group across 16 rows. Three planes use 192 bytes plus eight center bytes and packed exception nibbles rounded up to whole bytes per group. All centered records are evaluated, even when expensive. GFA02 used different rows and raw fallback, so its size is not a direct comparison. Reported payload counts are exact in-memory stream lengths, excluding vector capacity, input tables, file wrappers and external indexing.

Recover every original code and header. Compare every field dot to scalar multiplication before applying the Q4_K scale and minimum codes. Keep half-to-float conversion and FP32 block reduction in adapter.rs. Require finite, bitwise-identical scores to the unchanged single-input packed kernel. The signed-byte input uses the recorded seed and generator. It is a fixture, not captured model state. Synthetic checks include ± extrema and mixed escape patterns.

## Timing and interpretation

Sample 16 spans per projection, starting at rows 1248·i for i = 0…15, taking 8 full rows each. One worker and one 6,656-element input for both projections. The packed arm prepares one input and its group sums. Field4 prepares one bank. Center3 builds a bank for each projection. Shared3 reuses one bank. Raw sample gathering and offline code packing are separate from the timed paths. Both resident and read-plus-compute use four counterbalanced passes. The resident measurement averages three calls per pass following validation. The sequential measurement uses a warmup and a single timed call per arm and pass. Each timed call includes rewind, two sequential reads into reusable buffers, preparation and both projections. Outputs are checked outside the timer. Each ratio is the median of paired packed time divided by candidate time, truncated to thousandths. Higher is better.

Stream mode briefly stages three payloads totaling under 3 MiB in private files unlinked immediately after creation. It syncs the writes and requests macOS F_NOCACHE. These small reads do not establish physical SSD traffic or whole-model streaming performance. No overlap, full-matrix extrapolation or sustained token rate is claimed.

On the recorded run the centered payload saved 61,623 bytes (6.43%). All three lookup arms were slower than packed AVX2 in both measurements. Sharing preparation did not recover the gap. The exception loop handled 247,838 of 1,703,936 codes. Profile it before attributing the whole slowdown to it. Keep packed AVX2 as the current execution path.
