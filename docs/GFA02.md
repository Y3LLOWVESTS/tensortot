# GFA02 · Shared coordinates and paired gradients

Use Bash, stable Rust (tested with 1.96.1 on Intel macOS), shasum and the existing GFA01 source. This screen reuses native/gfa01/q4k.rs and native/glimmer02/main.rs. Include both dependencies when publishing. No other checkout or third-party crate is required.

From the repository root, run the synthetic check and then the real-weight screen.

```bash
bash scripts/gfa02.sh check
bash scripts/gfa02.sh screen
```

Use the same read-only Muse Glimmer 1.5 30B Q4_K checkpoint described in [GFA01](GFA01.md). Set GFA_MODEL or use models/ or Downloads. The screen pins the sample SHA-256. Run `bash scripts/gfa02.sh verify` for a full file hash when changing checkpoints. Each run prints its ignored runs/gfa02 directory. Compare summary.tsv with [the reference](../evidence/gfa02/summary.tsv).

## Design

Use the same 16 spans of the layer-zero up projection as GFA01. Learn 208 separate permutations from the first eight spans (64 rows), one for each aligned 32-column group in a row. Sort columns by training code sum with original index as the tie breaker. Freeze the orders and apply them to the remaining eight spans (64 rows, 239,616 bytes). The same order applies to weights and inputs. These rows were already in the GFA01 development sample. They are held out only from fitting the GFA02 permutations.

Compare the original column order, stride (7k+3) mod 32, a seeded shuffle and the learned orders. For pairing, split each order into two halves. Compare natural half-turns with adjacent, shuffled and learned pairs. Use S = u+v and D = u−v. Compute S·(x+y) and D·(x−y), add, check parity and halve. Check the inverse permutation and recover every original code. Use the unchanged Q4_K headers. Compare all integer dot products and both scale and minimum accumulators against the scalar reference, even when the record will be rejected.

## New residual format and control

GFA01's dense byte corrections were expensive. Here every row of a group gets an intercept, chosen to maximize the number of values within three codes of its prediction. Each gradient grid also has a shared slope from −1, 0, +1, preferring zero on ties. The coordinate is floor(4k/n)−1 for n = 32 or 16. Compute the input sum and the input moment in this coordinate. Add corrections exactly. The center control omits the slope entirely while using the same correction encoding.

The in-memory bitstream uses 3 bits for errors −3 through +3 and a reserved escape followed by the original symbol. Intercepts and escaped symbols use 4 bits for ordinary codes, 5 for sums and biased differences. Slopes cost two bits per field. Each record rounds to a byte. The table reports actual encoded record lengths before fallback, then selects raw at 128 bytes or more. Escapes and nonzero slopes count all attempted fields.

Totals use a sequential layout with 128 bytes of assumed file metadata, 208 bytes for fallback flags, 26,624 bytes of unchanged block headers and 6,656 bytes for each learned map bank where applicable. Fixed orders are identified by the recipe. Only group records are physically encoded and decoded. Container overhead and raw copies are counted. No standalone compressed model is written. Input rearrangement, decoding cost, and token generation have no timing measurements here.

## Decision

The center control counted 225,306 bytes, saving 14,310 bytes (5.97%) versus packed input. Natural gradients increased that by 777 bytes. Learned gradients cost one additional byte of selected records versus natural order before paying for maps. Every paired grid fell back to raw. See [report](../evidence/gfa02/report.txt).

The 10% storage threshold was missed. STOP is an expected decision with a successful exit. Keep this as a local coding result. It does not demonstrate acceleration or generalization to other layers.
