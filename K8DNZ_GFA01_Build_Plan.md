# K8DNZ / TensorTot · GFA01
## Gradient Field Algebra — build plan for direct matrix evaluation

**Status**  Design ready for implementation. No checkpoint results yet.  
**Flagship**  Affine color plane with two shared input sums.  
**First decision**  Can the plane and its exact corrections beat packed Q4_K on one real feed-forward projection for a single input?

Use GFA01 in new files, binaries, reports and run directories. Reserve model names for identifying benchmark inputs and recording provenance. Leave earlier experiment names and evidence intact.

## 1 · The idea worth testing

A gradient can be useful twice. Its parameters can replace many stored weights. Its formula can also let us calculate a whole set of outputs from a few shared sums. Either benefit can exist without the other. Measure each separately.

Start with a deliberately easy matrix. Rows are outputs and columns index input features, both starting at zero.

```text
             column →
             0   1   2   3   4
row 0        2   4   6   8  10
row 1        3   5   7   9  11
row 2        4   6   8  10  12
row 3        5   7   9  11  13
```

The plane is W[r,c] = a + b·r + g·c with (a,b,g) = (2,1,2). For any input x, compute

```text
A = Σ x[c]                  total input
B = Σ c·x[c]                first moment of the input
y[0] = a·A + g·B
step = b·A
y[r+1] = y[r] + step
```

**The recurrence is the flagship implementation.** After two reductions, one addition produces each successive row output. For x = [1,2,3,4,5], A = 15 and B = 40. The output must be [110,125,140,155]. Changing W[2,3] by −2 changes only the third result, by −8. This is the first correction test.

The unrestricted plane has rank at most two. Its outputs always form an arithmetic progression. That is a powerful shortcut and a severe restriction on what it can express. A full learned matrix is unlikely to obey it. Test the global plane as a diagnostic, then keep the same formula on independent local tiles. A tile resets the row and column origins. Sum contributions across column tiles into each output row. Never sum distinct output rows together.

## 2 · Benchmark contract

| Item | Pinned starting point |
|---|---|
| Benchmark only | Muse Glimmer 1.5 30B INT4, Q4_K |
| Existing local file | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Expected bytes | 15,686,273,440 |
| Expected SHA-256 from prior helper | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| Hardware target | 2019 Intel MacBook Pro, 8 GiB, AVX2/F16C, four workers |
| First matrix | `blk.0.ffn_up.weight`, 19,968 output rows × 6,656 inputs |
| First complete projection | 132,907,008 weights, 519,168 blocks, 74,760,192 packed bytes |
| Companion matrices | Gate has the same shape. Down has 6,656 outputs × 19,968 inputs. |
| Primary workload | One activation vector, including input preparation, all corrections and output writes |
| Secondary workload | Eight independent vectors with identical scheduling in both arms |

These dimensions and identity values come from the prior inventory and helper. Verify the actual file before publishing evidence. A previous checksum command was interrupted. Reuse a completed verification for an unchanged file within a session. Treat a size match alone as provisional. Read dimensions, type, offsets and spans from GGUF. Refuse overlap, out-of-bounds spans, unsupported types and unexpected shapes. Do not hardcode offsets.

Use the existing local checkpoint read-only. No new checkpoint, server build, model conversion or whole-model expansion is needed for the first decision. Keep the comparison inside TensorTot, on an isolated `vision/fixed-frustum-v1` checkout. Preserve the K8DNZ core, earlier scripts and evidence. Do not switch a dirty working tree.

## 3 · Preserve what the model actually stores

Each 256-weight Q4_K block uses 144 bytes. The 16-byte header contains two binary16 factors and packed scale/minimum information. The remaining 128 bytes contain 4-bit codes. For each of eight groups of 32 weights, let q be the unsigned code, s and z the decoded group scale and minimum codes, and d and m the block factors.

```text
w[r,j,k] = d[r]·s[r,j]·q[r,j,k] − m[r]·z[r,j]
```

Here r is the row, j the group within one block and k the position in that group. Block index is implicit. Use the established nibble order, including the alternating low/high groups. Keep the headers byte-for-byte.

**Two complementary screens**

1. Inspect effective weight values on a bounded sample using exact dyadic integers. For finite binary16, multiplying by 2^24 gives an integer. Decode the bits directly and use checked i128 for diagnostic fits. This reveals whether the model values look smooth even when the code grid does not.
2. Implement the production candidate on q first. Exact recovery of the codes plus untouched headers preserves the checkpoint representation. Effective-weight smoothness by itself does not prove good code compression, and equal codes with different scales can represent different weights.

An important limitation follows. Even when q forms a perfect plane, different row scales and minima generally break the recurrence for the final scaled outputs. Apply the recurrence to **code dot products**, then apply each row's actual quantization parameters. Do not copy the ideal whole-matrix complexity estimate into a Q4_K performance claim.

## 4 · The executable flagship

Use a tile of eight consecutive output rows by one aligned 256-column block. Within it fit eight independent 8 × 32 planes. Cache the two moments once per input group for all rows using those columns. The absolute column is 256·block + 32·j + k. Use local k in B.

```text
q[r,j,k] = a[j] + b[j]·r + g[j]·k + e[r,j,k]

A[j] = Σk x[j,k]
B[j] = Σk k·x[j,k]
P[0,j] = a[j]·A[j] + g[j]·B[j]
P[r+1,j] = P[r,j] + b[j]·A[j]
T[r,j] = P[r,j] + Σk e[r,j,k]·x[j,k]

U[r] = Σj s[r,j]·T[r,j]
V[r] = Σj z[r,j]·A[j]
block_output[r] = d[r]·U[r] − m[r]·V[r]
```

Sum blocks in original order. For the existing signed-byte fixture this matches the earlier operator's arithmetic when the same floating-point evaluation order is retained. For real quantized activations include the actual activation scale for each block in both arms. Comparing against an unscaled fixture cannot establish compatibility with an inference engine.

### Represent shallow gradients without rounding away the shortcut

A nonzero integer slope across 32 columns spans at least 31 levels. A nibble has only 16 levels. A naïve integer-only fit will often collapse to a flat field. Use the following bounded candidates, in this order.

- **F0** uses the exact integer plane above. Include a constant and a row-only ramp as cheaper controls.
- **F1** uses a common denominator D = 8 or 32. Fit integer numerators a,b,g. Store E = D·q − (a + b·r + g·k). Evaluate the entire numerator including E·x, assert divisibility by D, then divide once per row and group. Rounding predictions per cell would invalidate the two-sum identity. Fractional slopes can make E dense. Measure the cost before proceeding.
- **F2** uses a shared staircase h[k] = floor((p·k + t)/D) with Euclidean floor for negative values. Fit q = a + b·r + h[k] + e. Replace g·B by H = Σ h[k]·x[k]. Cache H only where the same shape is reused. Charge shape IDs, cache construction and lookups. This accommodates nibble steps while retaining the row recurrence.

Use checked integers in the core. Start with i64 moments and accumulators, i128 for fits and products used to prove bounds. For |x| ≤ 128 and a group of 32, |A| ≤ 4,096 and |B| ≤ 63,488. The corrected |T| ≤ 61,440. Bound the larger intermediate predictions and corrections separately before narrowing. Reject an invalid representation instead of saturating it. Keep any float arithmetic confined to the isolated reference and model adapter. No π or floating-point phase calculations.

### Deterministic fitting

For a rectangular R × C grid, use u = 2r − (R−1), v = 2k − (C−1). Both centered coordinates sum to zero and are mutually orthogonal over the grid. The least-squares starting slopes in original coordinates are

```text
b = 2·Σ(u·q) / Σ(u²)
g = 2·Σ(v·q) / Σ(v²)
a = mean(q) − b·(R−1)/2 − g·(C−1)/2
```

Compute ratios with integer numerators and denominators. Treat a zero denominator as zero slope. Round scaled coefficients to nearest with ties to even. Recompute the intercept after rounding the slopes. Also try a median residual intercept and the most frequent residual intercept, breaking ties toward the smaller value. For the small development sample only, try ±1 numerator step on each slope. Choose by serialized bytes, then correction count, then fixed variant ID and coefficient order. Keep a separate speed choice based on development timings. Squared error is a starting heuristic, never the acceptance criterion.

## 5 · Make the residual pay its way

A raw 8 × 32 group occupies 128 bytes of codes. Eight such groups plus the original 128 bytes of headers occupy 1,152 bytes per eight-row tile. Use the following deliberately simple first format so the cost can be audited by hand.

| Component | Encoding |
|---|---|
| File header | Magic, version, endian marker, source digest, tensor name and dimensions, recipe ID, tile count, index offset and payload checksum |
| Tile directory | One u64 offset per tile plus a terminal offset, increasing and bounded |
| Raw tile | One tag byte followed by the original 1,152 bytes |
| Mixed tile | One tag byte, 128 original header bytes, eight group records in order |
| Raw group | One tag byte plus 128 packed code bytes in a defined reversible order |
| F0 sparse group | One tag byte, three signed i16 coefficients, u16 count, then (u8 index, i8 error) pairs |
| F1 sparse group | Denominator encoded by tag, same coefficient and count widths, then (u8 index, i16 numerator error) pairs |
| Bitmap alternative | Replace count and indices by a 32-byte presence mask, then signed errors in increasing index order |

Index = 32·r + k. Reject duplicates, invalid counts, noncanonical order, out-of-range errors or reconstructed codes outside 0…15. Encode little-endian. A field with no corrections can use a special seven-byte tag-plus-coefficients record. Preserve the exact interleaving when repacking. Use raw fallback if any field does not fit.

**Local break-even.** F0 sparse costs 9 + 2K bytes for K nonzero corrections. It beats 128 bytes only at K ≤ 59. F1 costs 9 + 3K and needs K ≤ 39. F0 bitmap costs 39 + K and needs K ≤ 88. These are local screens before tile and directory costs. Compare the complete artifact against the original tensor payload and report the file header, index, alignment, raw tags and any codebooks. A fully raw fallback with wrappers can be larger. In that case retain the original packed tensor directly and record the failed candidate.

**Compute break-even.** A sparse correction involves an index, a gather, a multiply and an accumulation. The baseline processes many packed codes per SIMD instruction. Fewer multiplies alone can still lose. Maintain a histogram of K and time representative buckets. If mixed groups cause expensive unpacking, test all-field versus intact raw tiles before adding any more formats. Never reconstruct dense rows in the timed field path. An independent decoder may reconstruct them for validation.

## 6 · Variations in priority order

Implement F0 and its constant control first. Use the development sample to choose at most two further families for timed evaluation. Always retain the flagship results, including failures.

| ID | Formula or procedure | What would justify it |
|---|---|---|
| C0 | Existing packed Q4_K, ordinary row dot products | Ground truth and speed baseline |
| C1 | q = a + e, then q = a[r] + e | Tests whether a slope adds value beyond a common level |
| F0–F2 | Plane, rational plane, staircase | Primary design and shallow-gradient remedies |
| V1 | q = a + br + gk + h·rk + e | A horizontal slope that changes with row. The same A and B suffice. Row step becomes bA + hB. |
| V2 | q = a[r] + g[r]·k + e | Independent row slopes. Still two moments, with extra parameters and no shared row step. |
| V3 | q = a + br + gk + h·max(0,k−t) + e | A slope change. Add one shared hinge moment at fixed t = 16. For [2,4,6,8,9,10,11,12], use a=2, g=2, h=−1, t=3. |
| V4 | q = a + br + gk + h·k(k−1)/2 + e | Curvature. Add one shared integer moment. Compare against two shorter planes with all headers counted. |
| V5 | q = a[r] + b[r]·f[k] + e | One shared 32-value signed template learned on development data. Charge template, coefficients, IDs, and the input projection. Compare with a linear ramp. |
| V6 | Opposite-pair sum and difference fields | Tests the original half-turn pairing against ordinary adjacent pairs and a fixed shuffled pairing. |
| V7 | Circular shift, reflection or odd stride modulo 32 | Tests coordinate order. Change the input coordinates identically. Include remapping and separate moment tables in timing. |

For F2 start with D = 32, p in {−8,−4,−2,2,4,8}, t in {0,16}. For V5 freeze one shared template per matrix family from a development-only average of mean-centered rows scaled to integer units, aligning sign by the first nonzero centered entry. Reject a zero template. Fit its coefficients with the same centered regression principle. No per-tile free dictionary. Define and version extra record layouts before comparing any extension.

### Opposing dots and the field

Within one 32-code group, pair k with k+16 for k = 0…15. Define S = q[k]+q[k+16] and L = q[k]−q[k+16]. Then

```text
2T = Σ ( S[k]·(x[k]+x[k+16]) + L[k]·(x[k]−x[k+16]) )
```

The numerator must be even. Fit the two 16-column fields separately, include both corrections, then divide exactly. Keeping pairs within a group preserves shared scale and minimum. S and L have the same parity, so an unconstrained pair of fitted fields can be invalid. Verify parity and range after correction. A reversible change of coordinates alone saves no work. A benefit requires simpler fields, fewer corrections or cheaper access.

The fixed frustum, opposite half-turn separation, simultaneous motion and paired emission belong to the original vision. Interpreting columns as angular bins, rows as height and colors as weight values is a proposed adapter. A local group half-turn is not evidence of a global matrix symmetry.

For the optional geometry comparison, feed a frozen recipe and seed to the existing fixed-point mechanism. Record successful phase pairs and missed emissions. Map phase to 32 bins by integer scaling. Generate a reusable permutation by taking the first occurrence of each antipodal pair, with a fixed tick budget and unvisited pairs appended in numeric order. Record fallback coverage. A rotation of all columns must also rotate x. If a recipe needs a distinct permutation per row, charge all separate moments or reject it. Compare the identical order replayed from a table, natural order, and a deterministic shuffle. This isolates any value of the schedule. Never alter the original timing to force coverage.

### Color representation

The numerical field is authoritative. Display code 0…15 as grayscale 17·q for an exactly reversible preview. For signed effective weights use a fixed diverging palette centered at zero with the same range across comparisons. Show original, fitted field, signed residual and raw fallback mask side by side. Label clipping and include a numeric scale. An attractive gradient can be manufactured by sorting every row, but each different ordering also changes how x must be accessed. Charge the full permutation and input cost. Do not feed display pixels back into the operator.

## 7 · A small first run that can reject the idea

**Stage A · Algebra check.** Use the worked plane, its one-error version, a signed input with A = 0, and one real packed block. Exercise both nibble halves, varying scales, and nonzero minima. Check exact reconstruction, integer U/V and both field and raw paths. One compact test command, one status line.

**Stage B · Sample before building a fast kernel.** Use layer 0 up only. At row-tile indices floor(i·2496/16), i = 0…15, read eight complete rows each. Each row has 26 blocks. This gives 416 eight-row tiles, 3,328 group fits and 479,232 original bytes. Read 16 contiguous spans. Show quantiles of nonzero corrections, actual bytes, raw-fallback share and the fraction of groups with nonzero slopes. Compare F0 against C1. Add F1 and F2 if slopes collapse. Include the exact effective-weight screen on the same sample.

**Stage C · Choose and freeze.** If the fit is poor, run the cheap V1/V2/V6 screens and one shuffled control on that same sample. Select at most two challengers. Freeze recipe, dimensions, fit order, tie-breaking, file layout, compiler flags and selection rules in a manifest. Train any reusable shape on this sample only. Per-tile coefficients may be computed on new weights by the frozen encoder. Include them in stored bytes. Never tune from held-out timings.

**Stage D · Independent check.** Use up projections from layers 13, 26 and 51 with the same sampling rule. Check gate and down separately at those layers, replacing 2496 by rows/8 in the formula. Reserve these until the design freezes. Describe the resulting nine samples by layer and projection. If a revision uses those results for tuning, pick fresh untouched layers for confirmation.

**Stage E · One complete matrix.** Only if the sample warrants it, serialize the layer 0 up matrix once. Verify every reconstructed block against source in a separate streaming pass. Time the full projection, including raw fallback, with the same input as the control. Repeat on a held-out full matrix only after a win. Keep one candidate artifact at a time. No 52-layer sweep by default.

**Stage F · Inference gate.** A projection win licenses a later integration task. Capture real activation vectors and scales from a compatible reference or a validated native implementation. Verify one full layer, then logits and greedy token IDs for a fixed prompt. Confirm tokenizer, attention, KV state and stopping behavior before timing generation. Report prompt time, time to first token, decode intervals, committed tokens and wall time separately. Shared processing of eight independent inputs cannot predict the next eight dependent tokens. Speculation would need an acceptance and rollback test.

## 8 · Implementation map

Use Rust standard library and Bash. Keep the model-specific adapter separate from the deterministic field logic. Reuse the existing inventory and packed operator through a narrow adapter, preserving old entry points and numerical order. Keep new output under ignored build and run directories.

| Proposed path | Responsibility |
|---|---|
| `native/gfa01/main.rs` | CLI dispatch, bounds and one-line summaries |
| `native/gfa01/source.rs` | Inventory validation, read-only range reads and sample manifest |
| `native/gfa01/q4k.rs` | Header and nibble unpack/repack, exact dyadic reference |
| `native/gfa01/plane.rs` | Integer fitting, candidate choice, deterministic ties |
| `native/gfa01/format.rs` | Canonical field records, raw fallback, byte accounting |
| `native/gfa01/moments.rs` | Input reductions, recurrence, corrections, checked U/V |
| `native/gfa01/paired.rs` | Antipodal transforms and optional frozen phase schedules |
| `native/gfa01/adapter.rs` | Existing packed SIMD control, float scales and ordered reduction |
| `native/gfa01/measure.rs` | Timing, verification, resource deltas and compact TSV |
| `scripts/gfa01.sh` | Build once, locate local model, run selected stage |
| `docs/GFA01.md` | Reproduction instructions, scope and measured outcome |

**First implementation boundary.** Build only check and screen initially, with C0, C1, F0 and the shallow-slope controls. A real serializer or an exact counting writer using the same record emission code is required. Delay SIMD optimization, graphics, server integration and new dependencies until the sample establishes a reason.

Proposed CLI after implementation, shown here as an interface contract. These commands do not exist yet.

```bash
bash scripts/gfa01.sh check
bash scripts/gfa01.sh screen
bash scripts/gfa01.sh confirm
bash scripts/gfa01.sh bench --inputs 1
bash scripts/gfa01.sh bench --inputs 8
```

Resolve the model from `GFA_MODEL`, then local models directory, then Downloads. No automatic download. Print the chosen source identity and result directory once. Store only a small manifest, sample summary, and measurements by default. Never commit weights, derived weight artifacts or private prompts.

## 9 · Verification and timing rules

1. Independently decode the sampled source and compare exact repacked bytes. Avoid using the same scale/minimum extraction helper on both sides of the audit. Include a known hand-encoded block. Check signed arithmetic, divisibility, tail bounds and the all-raw path.
2. Compare U and V for every tested block and output. Compare final f32 bits against the existing packed control for identical evaluation order. Reject nonfinite results. If a different order changes bits, record the first mismatch and stop the exact-output claim. Distinguish exact stored weights, operator equality and model token agreement.
3. Reuse the historical deterministic signed-byte generator, seed 0x724588121903531a, with its original shifts 13, 7, 17 and range −127…127. Freeze input hashes for each width. The first vector in the eight-input run must match the single-input run.
4. Compare equal work. For one input use the faster verified packed single-input path measured in development. For eight inputs include the packed shared-eight path. Do not compare the new eight-input implementation only against eight serial traversals. Report all control times.
5. Separate a resident-buffer kernel measurement from streamed wall time. Match thread count, compiler target, read policy, buffer budget and outputs. Keep total staging at or below 32 MiB in each arm. Count moment creation, scheduling, residual decoding, gathers, permutations and output writes. Use a checksum outside timing to consume results. Record requested bytes separately from physical disk traffic. Do not call a cache state cold unless established.
6. Start with three paired runs, alternating order, after one untimed warmup on a small sample. Record raw times and median paired ratio. If results are close or inconsistent, label inconclusive or extend to seven pairs on that matrix only. Log swap-out delta, peak RSS where available and interruptions. Stop on sustained memory pressure. Avoid large traces and repeated full scans.
7. Record conversion time and scratch space separately. For a positive per-use saving Δt, break-even uses = ceil(conversion time / Δt). If Δt ≤ 0 there is no time payback. Count the checkpoint plus sidecar for deployment if both must remain installed.

## 10 · Decision rules

These are proposed engineering thresholds for the first pass. Freeze them before timing. They are not predicted results.

| Evidence | Decision |
|---|---|
| Any reconstruction, U/V or required output mismatch | Stop that variant. Save the first counterexample. |
| F0 loses to constant-only C1 | Report that slopes added no value on that sample. Keep C1 as a control. |
| Almost all tiles revert to raw and no measured compute advantage | Stop before a full matrix. Report why the residual dominated. |
| At least 10% complete byte saving on the development sample, or a credible measured kernel gain of at least 10% at equal input count | Advance to independent confirmation. For the compute route, include a small timed sample with real correction costs first. |
| Exact held-out bytes improve but streamed time does not | Retain as a storage result only. |
| Median paired speedup ≥ 1.10× on a full held-out projection, with every pair faster and no correctness failures | Advance that projection and workload to a real-activation check. |
| Eight-input win only | Investigate prefill or independent batches separately. No batch-one speed claim. |
| Mixed held-out outcomes | Restrict claims to measured tensor families. Do not extrapolate across layers. |

Use saved fraction = 1 − candidate bytes / original packed bytes. Use speedup = control wall time / candidate wall time. For multiple matrices, report total control time divided by total candidate time alongside individual ratios. A future model-level upper estimate requires measured fraction f of baseline time actually replaced and operator speedup s. With zero extra overhead the estimate is 1 / ((1−f) + f/s). For example, 4× over half of runtime yields 1.6× overall. Never substitute tensor byte share for measured time share.

**Minimum result row**

```text
tensor  sample  variant  inputs  source_B  header_B  field_B  residual_B  raw_B  index_B  total_B  nonzero_pct  fallback_pct  exact  control_ms  candidate_ms  speedup
```

Make byte columns disjoint. Include tags and padding in the owning record. Report raw fallback by original weight count and correction density among field-coded cells. Mark missing measurements as NA. Save per-pair times separately from summary values.

## 11 · What the first result should teach us

The most informative comparison is F0 versus constant-only coding versus the same F0 fitted after a fixed column shuffle. If the real ordering wins, neighboring columns contain usable gradient structure. If constant-only coding ties, common levels explain the result. If the half-turn transform also beats adjacent and shuffled pairs after all costs, investigate its geometry further. Otherwise preserve the simple control.

A failed exact fit is a useful outcome. The next question would be whether a model trained with field structure can preserve quality. That would be a separate, explicitly approximate research program. Do not silently drop residuals or change the original model to rescue this experiment.

**First deliverable to request next**  A compact Rust check and screen implementation, with one command for the worked example and one for the 479,232-byte real-weight sample. The first report should answer how much structure survived the exact correction cost, which formula won, and whether a full projection is justified.
