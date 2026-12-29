# GFA01 · Gradient Field Algebra

Can two shared input sums and sparse corrections replace packed Q4_K row calculations? This first patch implements the worked example and the development sample (stages A and B). It uses integer arithmetic in Rust with overflow checks. It requires no external crates, server, model conversion or private project files.

## Reproduce

Run from the TensorTot root. The model-free check needs Bash and a recent stable Rust compiler (tested with 1.96.1 on Intel macOS). The screen also uses the existing repository inventory reader and shasum. Use a Unix environment with a 64-bit target.

```bash
bash scripts/gfa01.sh check
```

Expected first values are 110, 125, 140, 155. A change of −2 in row 2, column 3 reduces 140 to 132. Additional checks cover a zero-sum input, signed values, packed header bits, low and high nibbles, the sparse/bitmap transition and mixed/raw tiles.

The benchmark input is Muse Glimmer 1.5 30B INT4 Q4_K from the [official model repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). Obtain it separately under its applicable terms. Put `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` in `models/` or your Downloads directory, or point `GFA_MODEL` to it. An explicit path takes precedence. The script never downloads weights.

```bash
bash scripts/gfa01.sh verify
bash scripts/gfa01.sh screen
```

Verify reads the full 15,686,273,440-byte file once. Repeat after changing the model. Expected SHA-256 is `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`. Screen independently checks the inventory, file length, tensor shape and pinned sample digest each run. The sample digest alone cannot authenticate the other weights.

The last printed line names the ignored run directory. Compare its summary.tsv with [the recorded summary](../evidence/gfa01/summary.tsv). The [manifest](../evidence/gfa01/manifest.txt) lists the sample digest, seed, compiler and source hashes. Only aggregate results are saved. To force a rebuild after changing toolchains, remove the ignored build/gfa01 directory.

## How it works

Read 16 spans from blk.0.ffn_up.weight (19,968 output rows × 6,656 inputs). Span i starts at row 8 × floor(i × 2496 / 16), for i from 0 through 15. Read eight complete rows each. The sample hash covers the concatenated source spans before regrouping. Each span yields 26 tiles, each tile eight 8 × 32 code grids. This is 479,232 weight bytes plus reading GGUF metadata.

For each grid the flagship F0 fits q[r,k] = a + b·r + g·k + e[r,k]. With A = sum(x) and B = sum(k·x), begin at a·A + g·B and add b·A per row. Add each indexed correction e·x to its own row. Apply separate scale and minimum codes for each group. The recurrence is for the code dots. Final weights can have different binary16 factors on each row.

- C0 keeps the original packed sample. C1 fits a common constant. C1row uses one modal code per row.
- F0 searches a neighborhood of the rounded least-squares slopes. Intercept choices include rounded mean, lower median and mode. Ties use record size, correction count and coefficient order.
- F1/8 and F1/32 scale the codes by the denominator before fitting. The exact corrected numerator must divide evenly.
- F2 replaces g·k with floor((p·k+t)/32) using p in ±2, ±4, ±8 and t in 0,16. The horizontal component is mandatory for this control.

Every candidate is encoded and decoded before fallback. Check every recovered code and each group dot against scalar multiplication. Check U = sum(s·dot) and V = sum(z·A) against an independent packed-byte walk. Use one deterministic signed-byte vector of length 6,656, with a separate slice for each block and the same input across rows. Final floating-point scaling, real hidden states and generation are outside this screen.

For the effective-weight diagnostic decode binary16 factors as integers scaled by 2^24. Measure the fraction of centered energy explained by the two unconstrained least-squares slopes per nonconstant grid. Average those fractions equally, using 24 fractional bits. This descriptive upper bound on plane fit is distinct from the size of an exact discrete encoding.

## Accounting and outcome

The in-memory sample format uses a 128-byte header, 417 little-endian u64 offsets and a tag per tile. It keeps original quantization headers. A field record includes the family and residual mode, coefficients, and either no residuals, indexed errors or a 32-byte bitmap with errors. F1 errors occupy two bytes each. Other errors occupy one. A raw group uses a tag plus 128 bytes. Prefer a raw tile on ties. Every selected tile must repack to identical bytes.

K10/K50/K90 describe correction counts **before** fallback. Horizontal and vertical columns count fitted nonzero b or g coefficients by axis (horizontal g, vertical b). The forced_group_B column counts group records without fallback, comparable to 425,984 bytes of raw codes alone. The total_B column includes all overhead and fallback. Raw_B includes raw record tags. A zero field_corrections value with all groups raw means no fields were selected.

On the pinned sample, F0 needed 214 corrections per 256 codes at the median. With F0 bitmap encoding, 89 errors already tie the 128-byte raw code payload. Every variant chose raw tiles. The 483,112-byte wrappers cost 3,880 bytes more than C0. The 10% storage threshold failed. STOP is a successful measurement. Keep C0 and skip the full matrix benchmark for these variants. See the [concise report](../evidence/gfa01/report.txt).

The experiment covers one sampled projection. It establishes neither a throughput result nor a conclusion about other layers, orderings or antipodal transforms. The screen recomputes moments for validation and has no optimized timing path.
