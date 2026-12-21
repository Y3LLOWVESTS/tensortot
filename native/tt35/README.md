# TT35 · Shared palettes for the first feed-forward layer

Run `bash scripts/tt35.sh micro` from the isolated TensorTot checkout on an Intel Mac with AVX2 and FMA. The optional `bash scripts/tt35.sh check` uses one synthetic fixture and needs no model. It does not measure throughput.

The installer makes a local clone on `research/color-state-v1`. It copies the committed baseline, verifies its inputs and adds TT35 as working files. It leaves the source repository, its untracked work and the K8DNZ vision branch alone. There is no remote on the clone. The runner reads the original model and TT21 data if available. With no TT21 cache it uses the existing preparation script in the clone. The checkpoint search order is `TINY_GGUF`, local models, original models, then Downloads. The runner pins the SHA-256 of the model, code and prompt data.

## The question

Can a worker replace repeated multiplication by direct lookup from a palette shared by all 1,536 gate and up rows? A color here is an exact signed sum of four activation digits. A color address is a pattern of bits from four frozen weights. Every new normalized input changes the palette. The compiled addresses stay fixed.

| Arm | Stored per quartet per digit | Work per input |
| --- | --- | --- |
| Three | Existing packed Q4_0 | Existing `paired_gate::<3>` |
| Full16 | 16 halved values in two byte planes | Build both halves once and shuffle |
| Half8 | 8 signed 16-bit sums | Recover the opposite half in registers and shuffle |

## Exact rule

For four signed digits x, let S be their sum. Bit b from each of four unsigned Q4 codes forms mask m_b, with the first weight in the least significant bit. P(m) adds x[j] for each set bit and subtracts x[j] for each clear bit. P(15−m) = −P(m). The compiler stores the address of the opposite of j at j+8 for j below 8. These are data arrangements only. The original frustum geometry and clock stay unchanged.

Every P has parity r = S mod 2, with r in {0, 1}. Write H(m) = floor(P(m)/2). Then

    sum_j (q[j] − 8) x[j]
      = (sum_b 2^b P(m_b) − S) / 2
      = sum_b 2^b H(m_b) + (15r − S) / 2.

The final correction is independent of the weights. Compute it once per 32-digit block by adding eight quartet corrections. Keep the sign when shifting negative odd numbers. Half8 negates P before the shift. The scalar check recovers every signed P and verifies both builders against direct sums. The Gray path changes one sign at a time by adding or subtracting twice one digit.

For signed bytes, |H| ≤ 256. Eight quartets give a weighted sum of magnitude at most 30,720. Each unsigned byte-plane accumulation is at most 30,600, below signed 16-bit saturation. Reassembling the planes modulo 65,536 recovers the signed sum exactly. Widen to 32 bits before the correction, since the corrected answer can reach +32,768. The new palette arithmetic is integer only. The TensorTot adapter retains Three's floating-point quantization, scale factors, accumulation order and gate.

## What gets measured

1. Compile layer zero's fused gate and up blocks once in memory. Invert and compare all 442,368 nibbles, 13,824 raw scale words and their expanded values. The payload contains 221,184 address bytes and 27,648 raw scale bytes. The hot view uses the addresses and 55,296 expanded scale bytes. Original codes are inaccessible from this view. Offsets describe the logical payload. No transformed model is written.
2. Take the final prompt position of the first 32 distinct qualifying TT21 training prompts in file order. Exclude prompts beginning with a held-out prompt, including the additional TT34 cases. Read only prompt IDs for computation. Reset the attention position and overwrite every accessed key and value for each prompt. Retain normalized 288-value inputs in RAM only.
3. Check both builders, every 32-term digit dot against a scalar reference, all 1,536 scaled rows against Three and the 768 gated outputs bit for bit. Reject nonfinite output. The single extreme fixture also exercises the positive overflow boundary.
4. Choose the faster verified builder for each layout over two reversed passes. Record preparation, construction and prebuilt lookup separately for diagnosis. Warm each complete arm once. Time two passes with reversed input and arm order, rotating which arm leads. Each of the four existing workers receives 192 outputs. Each timing includes input digits, palette construction where applicable, dispatch, lookups or multiplies, scales, gate and output stores. Consume each output and compare after the timer. Compilation, capture, scalar audits and diagnostic passes stay outside these intervals.
5. Advance only for bit agreement and at least 5% less total time than Three in **each** pass. The break-even count uses the whole one-time encoder cost divided by the mean measured saving per projection. The 5% screen is an engineering decision for a small sample. Confirm a win on layer five before adoption.

A KEEP result retains Three. The optional TT36 suggestion assumes that all eight quartets in a digit block have sum of absolute values ≤255 and that their share of the prebuilt interval could be halved at no routing cost. This is an optimistic sensitivity calculation using the measured fraction of eligible blocks. It gives no measured speedup. If table building cannot explain the gap, the independent TT37 idea is to prepare down-projection inputs inside the producer workers.

## Reading the result

`runs/tt35/latest-micro` names the last successfully completed directory. Each directory has a short `summary.txt`, compiler and input identities in `build.txt` and a `results.sha256` manifest. Verify it from that directory with `shasum -a 256 -qc results.sha256`.

| File | Evidence |
| --- | --- |
| `layout.tsv` | Payload sizes, fingerprint, encoding and capture times |
| `audit.tsv` | Agreement counts, digit eligibility and whole-process peak resident bytes |
| `builders.tsv` | Repeated build totals in nanoseconds and selected builder |
| `projection.tsv` | Pass totals, ratios relative to Three, paired wins and table sizes. Diagnostic columns are totals for 32 separate calls |
| `samples.tsv` | Training row numbers, execution order and all 192 individual call times |

A Rust assertion failure writes `failure.txt` and leaves the last successful pointer intact. A projection win says nothing yet about whole replies, token throughput or persistent context across tokens. This stage ends before the down projection.
