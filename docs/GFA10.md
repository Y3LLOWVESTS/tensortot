# GFA10 — FoldStock, complete projection and native qualification

GFA09 established eight-stream native dispatch but disagreed with the default tiled reference. The GFA10 pilot established that Glimmer's eight Q4_K scale codes are all 1 and its eight minimum codes coincide within the examined blocks. This release preserves the exact shared traversal and selects the stock rounding order.

## Run

In the TensorTot checkout, after applying the patch:

```bash
bash scripts/gfa10.sh
```

The default performs the complete layer-zero up projection with frames 2 and 3 from the existing GFA08 capture, using four workers. It selects the fastest qualifying row schedule from contiguous row ranges and 128-row cyclic chunks. If the exact comparison and timing gate pass, it measures two native generation rounds, alternating which implementation runs first. Both arms receive the same starting IDs. The model is mapped once and two small inference contexts retain independent sequence memories. Each round checks all finite logit bits and all greedy IDs before feeding the shared winning IDs to the next round. A first mismatch stops immediately.

A run uses the existing Glimmer model and the pinned GFA08 build (Ollama f15458bf676886a48e2d8792f8cf6735fae19794, llama.cpp b13448). The default capture is runs/gfa08/capture.vnUtXQ. Override GFA_CAPTURE or GFA_MODEL if moved. The projection adapter parses actual GGUF metadata, reads only the 74,760,192-byte up projection, and validates captured Q8_K data. The native loader performs its ordinary metadata checks. There is no automatic full model hash, download, source checkout, model rewrite, or repeated old experiment. GFA08 and GFA09 launchers now also skip their old automatic checkpoint hash. The explicitly requested GFA03 verify command remains available. Small build fingerprints cache the two newly compiled translation units and the harness.

Other modes are optional:

- `bash scripts/gfa10.sh projection` stops after the projection.
- `bash scripts/gfa10.sh native` uses the contiguous schedule from the initial local preflight without running the projection.
- `GFA10_CHUNK=128 GFA10_ORDER=fold-first bash scripts/gfa10.sh native` tests the alternative weight-access schedule and starts with FoldStock. Use only if the first native result warrants it.
- `GFA10_STEPS=4` extends the native comparison. Default two is deliberately short.
- `bash scripts/gfa10.sh check` compiles without model access.
- `bash scripts/gfa10.sh smoke` uses the local SmolLM2 135M Q4_K_M file, providing a real general-header native check. It is not Glimmer evidence.

The default reports the result in runs/gfa10/run.*. It uses the previous disk/swap safeguards and refuses full generation if swap cannot be inspected. It may stop before native inference if the projection is no longer faster. It does not run extra full-model passes automatically.

## Mechanism

Each output row consumes each original packed block once for eight lanes. A complete three-word group-metadata guard checks all eight scales and minima. A uniform block adds eight signed 16-bit pair sums before widening, eliminating 56 of the 64 scale-related word multiply-add vectors across eight streams. The worst pair magnitude is 3,840 and eight pairs are bounded by 30,720. This is exact for all legal nibble and signed-byte values. A general block uses the original eight scales and minima with shared unpacking and widened accumulators. It never restarts the row. The activation bytes, eight group sums, total and scale are prepared once per input block in the existing backend scratch workspace and reused by every output row.

The stock finish reduces the integer lanes per block and carries out the original tiled AVX2 FMA sequence. The separate packed finish retains the previous vector-dot reduction order. Mixed-header tests compare both. Unmodified unsupported operators retain native dispatch. The hook is restricted to contiguous F32 input/output, Q4_K weights, eight lanes, regular 2D shapes, width at most 32768 divisible by 256, and sufficient scratch space. It uses the original matrix post-scale. The projection and native harnesses force stock's tiled path on; the experimental backend is pinned to this implementation. All native floats are confined to this adapter.

## Local preflight, 29 December 2026

The complete layer 0 up projection has 19,968 rows of width 6,656. Each of the two real activation frames contains eight streams. Its 519,168 blocks per frame are all uniform on this checkpoint. The integer audit includes -128 and 127 and changed scale/minimum metadata in both packed halves. A tiny mixed-header graph, including a zero activation block, passed the stock and packed comparisons.

| Arm | Pass 1 (ms) | Pass 2 (ms) | Pass 3 (ms) | Median paired vs Stock8 |
|---|---:|---:|---:|---:|
| Stock8 | 47.920 | 46.584 | 41.207 | 1.000x |
| FoldRange | 14.704 | 13.722 | 14.679 | 3.259x |
| Fold128 | 25.118 | 20.519 | 14.673 | 2.270x |

319,488/319,488 scores per arm, exact. 1,038,336 candidate logical visits versus 8,306,688 hypothetical independent packed visits. This is the same 87.5% reduction on a complete real projection. Matrix read time was 87.70 ms outside the graph timings. These are resident times, not native Glimmer generation rates. The block-visit count is the number of executed row loops multiplied by blocks per row, with uniform-block counts collected in the kernel. The reference for the 87.5% is eight independent packed traversals; default tiled Stock8 already shares weight access.

A separate two-round smoke on SmolLM2 passed 16/16 IDs and 786,432/786,432 logits, including 110,592 general blocks and no uniform blocks. Its last local run measured Stock8 287.1121 and FoldStock 328.3736 aggregate tokens/s (1.144x). This measures a small different model and should not be projected onto Glimmer. The subsequent native Glimmer comparison is recorded below.

## Interpretation

The experiment reports aggregate and per-stream throughput, process CPU time and major faults, counts of candidate dispatches and logical block visits, and the verified uniform fraction. Major faults are process events, not SSD byte counts. Both contexts reference the same mapped weights but separate KV and graph buffers, approximately one additional context compared with GFA09. This lets the experiment alternate the order without replaying tokens. The setup may change memory pressure. Compare only paired arms in the same new run. A strict stock match is mandatory. A speed gate pass requires both default rounds to favor FoldStock and pooled speedup at least 1.10x. This remains an eight-stream screen, not single-user acceleration or a statistically conclusive benchmark.

The layer census expects 417 Q4_K projections and 103,549,056 blocks per round on Glimmer. The native report explicitly checks coverage. It will report partial coverage if a graph or backend dispatch differs. No expected visits are asserted for unsupported operations. The fallback is exact on the tested pinned arithmetic path, but extension to other architectures requires requalification.

If native gains disappear, compare the alternate access schedule or proceed to a bounded staging/read-ahead experiment. Do not scale resident throughput directly into token output. The model exceeds RAM and actual page delivery is unresolved. Preserve GFA09 and the working pilot as separate controls.

The final patch qualification repeated the projection once after adding the schedule selection and native comparison reporting. It again matched every score. Its paired medians were 2.729x for FoldRange and 2.749x for Fold128 (minimum 2.665x and 2.602x respectively). The difference between the two candidate schedules was small and reversed the initial ranking, so the default selects on the user's current machine conditions rather than treating the first resident measurement as a permanent winner.

## Recorded Glimmer qualification

The full layer-zero up projection measured 2.928× median (2.558× minimum) for FoldRange and matched all 319,488 scores per arm. The 8-stream native run measured 0.1658 aggregate tok/s for Stock8 and 0.1678 for FoldStock (1.012×, 0.0210 tok/s per stream). It matched all 16 generated IDs and 3,232,768 logits across two paired rounds, with full coverage of 834 native calls and 207,098,112 logical visits versus 1,656,784,896 independent visits. Correctness passed; the native throughput gate did not. See `evidence/gfa10` for the projection, native results, original one-worker pilot and provenance. This motivated the streamed single-user GFA12 design, not a claim of 8× inference speedup.
