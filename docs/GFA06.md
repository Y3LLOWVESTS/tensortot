# GFA06 | Antipodal color fields

Run `bash scripts/gfa06.sh` from the TensorTot root.

Requires the installed GFA03 and earlier TensorTot sources, recent stable Rust, Intel x86_64 macOS with AVX2/F16C and the same Q4_K checkpoint as GFA03. The launcher searches models/ and ~/Downloads/ or accepts GFA_MODEL. It reads the GGUF inventory and checks the two sampled SHA-256 digests and file size. This is sample validation only. For whole-file verification use `bash scripts/gfa03.sh verify` separately.

No network, model writes, or stored benchmark claims. Build output goes to build/ and each run gets a fresh private directory under runs/. Share report.txt and the relevant TSV if desired. A PASS describes correctness on this sample only. No text generation or tokens/s measurement.

## Question

Does fixed half-turn pairing help describe the Q4_K codes more economically than a per-row predictor with the same residual format? The comparison uses two projections, 16 spans of eight rows each, 26 blocks per row, eight grids per block. A grid is 8 × 32 codes. See summary.tsv and the printed pair statistics. Open field.svg locally to view the first gate grid, its predicted colors, and residuals. It reveals a small sample of actual weight codes. Keep it private.

## Mapping and provisional choices

A 4-bit code q maps to RGB = (17q, 34 min(q,15−q), 17(15−q)). Recover q from red and check the other channels. RGB is a reversible coordinate system, never a three-byte expansion in the stored stream. The true weight is d times s times q minus m times z. Its scale and minimum data remain in the original header.

This is an encoding experiment on the lockstep part of the vision. It assumes alignment at entry. It samples 16 pairs of opposite points over eight heights, one row per tick. One turn is 65,536 units. Each tick advances both dots by three of 32 angular bins. The second offset is always exactly 32,768 units. No floating point or trigonometry. Fixed geometry is implicit in the angular and height coordinates. The eight rows are observations, with only the final height corresponding to the upper rim. The mapping, palette, rotation rate and wave are experimental choices. There is no free-orbit trigger or full trajectory simulation here.

For angular bin u let t = u mod 16. The first half uses h = floor((min(t,16−t)+2)/4). Negate it in the other half. The centers can vary by height. A pair has predicted values c[r]+g h and c[r]−g h. Actual colors need not be complements. Report equality, q1+q2=15 and total absolute difference separately. A complementary input mask is a separate algebraic identity.

## Four matched formats

- row uses one center per row, with g fixed at zero.
- plane uses the flagship F0 formula a + b r + g k. It pays for a single intercept and two slopes.
- frustum uses row centers plus g h(r,k) and interleaves opposite partners.
- shuffled uses exactly the same fitter and field with a fixed permutation of the columns that breaks the original half-turn relation. Input positions move with their codes.

Fit integer centers or a in 0..15. Try slopes 0, −1, +1 in that order and prefer fewer escapes. Ties keep the first slope and lowest center. The plane search is intentionally small. These are per-grid fits with paid metadata, not a learned model. A flat fit is allowed in the rotating arms. A single shuffled control does not establish statistical significance.

## Direct formula and exact recovery

Let p = c[r] + g h(r,k). For the plane take c[r] = a + b r and h = k. Store v = q−p+3 for errors in −3..3. Otherwise store v = 7 and append the original nibble. With A = sum(x), B[r] = sum(h x), and F(m) the sum over a quartet's selected positions, compute

```text
dot[r] = (c[r]−3) A + g B[r]
       + sum over quartets of (F(m0) + 2 F(m1) + 4 F(m2))
       + sum over escapes of (q−p−4) x
```

Fill F(15−m) = A_quartet−F(m). The plane base advances by b A. For rotating fields the moment changes with the tick. The experiment audits the forced representation before fallback, then decodes the chosen bytes, checks integer U and V against a separate scalar packed walk, and repacks the original blocks byte for byte.

Each tile stores 128 header bytes plus eight self-delimiting records. Each field record pays one family/slope byte, one plane parameter byte or four center bytes, 96 mask bytes and ceil(escapes/2) exception bytes. A raw record pays one tag and 128 code bytes and wins ties. Packed is the original untagged GGUF sample. Counts exclude diagnostic output, fixed decoder code, temporary buffers and external file wrappers. Forced counts and nonzero slopes describe pre-fallback fits.

Evaluate total bytes against packed, row and shuffled. If frustum only matches shuffled, the evidence for angular structure is weak. This screen measures storage and exactness only. It makes no timing or token claim.
