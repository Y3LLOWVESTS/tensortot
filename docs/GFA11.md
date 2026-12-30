# TensorTot GFA11 | Can we reach 14× for one user?

**29 December 2026 · Intel MacBook Pro · 8 GB RAM · CPU only**

**Advance the 16-position verifier.** It processed two groups of eight real activation vectors in one ordered pass through three complete Glimmer feed-forward blocks, with every tested output matching the one-input reference. A single user benefits only when enough of those positions predict a correct continuation. The live small-model test achieved that on a rename with an unchanged answer. It lost time on a change from sum to product.

**14× is the first target. 20× is the stretch goal.** Neither is a measured Glimmer generation speedup. The largest live decode gain in these probes was **1.966×** on a short SmolLM2 edit with a previous reply already available. No Glimmer generation, training, checkpoint rewriting, or full checkpoint scan was performed in GFA11.

## The strongest signal

Each complete FFN consumes three 74,760,192-byte Q4_K matrices. The new adapter reads 13 tiles per matrix into alternating 5,750,784-byte buffers. Four workers process each tile with GFA10 FoldPacked, evaluating two eight-input groups before the tile is released. The shared input is quantized once for the gate and up projections. The backend then evaluates SwiGLU, quantizes that result and computes the down projection. The streamed timer includes these operations and the reads.

| Streamed layer | Mapped comparison layer | Streamed 16 inputs | Mapped one input | Mapped time ÷ streamed time | Useful positions for 14× | For 20× |
|---|---|---:|---:|---:|---:|---:|
| 0 | 1 | 179.053 ms | 387.471 ms | 2.164× | 6.47 | 9.24 |
| 2 | 3 | 185.928 ms | 385.242 ms | 2.072× | 6.76 | 9.65 |
| 31 | 32 | 180.934 ms | 393.320 ms | 2.174× | 6.44 | 9.20 |

**Interpretation.** Seven useful outputs would clear 14× for the FFN arithmetic and delivery in these three comparisons. Ten would clear 20×. Those are screening estimates. The cold controls used different, equally sized neighboring layers in a second invocation. All six started with zero of 54,757 pages resident and each process read counter rose by about 224.3 MB. Each layer was timed once. The two runs were not interleaved. The projection tests below give a more conservative threshold.

**Correctness was checked on the same weights.** Each of the 16 outputs was compared with a separate one-input ggml graph on that same layer. The adapter checked the gate, up and SwiGLU arrays by bytes, then all 319,488 final floating-point scores for finiteness and bit equality. The inputs came from GFA08 layer-zero frames 2 and 3. Layers 2 and 31 used these as workload proxies. The test begins after pre-FFN normalization and ends before post-FFN normalization. The vectors do not represent 16 consecutive generated tokens.

**Cache control matters.** Immediately after streaming, 44,773 of 54,757 pages were resident for each same-layer reference. Those partially cached one-input calls took 100.7–109.5 ms and read only 40.9 MB apiece. Relative to those calls, even full use of all 16 positions implies just 8.67–9.78× FFN throughput. This is why the tables separate cold and partly cached timings. The stored process counts measure OS-accounted reads, not physical NAND transactions.

## Which width to keep

GFA11 tested 36 disjoint 4,096-row up-projection ranges of 15,335,424 bytes each. Each group of three arms ran across six layers with all six order permutations. Every window had zero resident pages immediately before timing. The process counter rose by roughly 15.34 MB for each. All **1,253,376** tested scores matched the stock one-input graph for their own rows. These are four-worker microbenchmarks. The mapped timing uses the stock vector dot on the mapped rows. The explicit paths read 512 rows at a time with one reader overlapping the four compute workers.

| Path | Median mapped-one time ÷ pass time | Implied throughput with every position useful | Layers clearing 14× at full use | Layers clearing 20× at full use |
|---|---:|---:|---:|---:|
| Single input with explicit reads | 1.886× | 1.89× | 0/6 | 0/6 |
| 8 positions | 1.837× | 14.69× | 4/6 | 0/6 |
| 16 positions | 1.732× | 27.72× | 6/6 | 6/6 |
| 24 positions | 1.783× | 42.79× | 6/6 | 6/6 |

The two wider arms use layers 7, 19, 35, 47, 13 and 41. The narrower group uses layers 5, 17, 33, 45, 11 and 39. The slightly better ratio at width 24 is within the spread of these short runs. Width 16 is the smallest tested width that cleared both thresholds across every cold pair at full use. It needs **9 useful positions for 14× and 13 for 20×** to clear the worst observed cold pair at the projection level. Eight positions cannot meet the first requirement across all six pairs.

For a speed goal G, the useful outputs required for this operator equal G multiplied by the measured pass time divided by the mapped-one time. The full-use column multiplies the paired time ratio by the number of inputs. It is a throughput comparison against one cold mapped input. Consecutive tokens have a causal dependency, so the speed of computing many supplied inputs is only an opportunity.

### Repeated range control

When the same 15.34 MB range was reused, the OS read counter rose only 1 MiB per timed read despite requesting F_NOCACHE. Widths 1, 8, 16 and 32 averaged 4.082, 4.146, 5.722 and 9.087 ms. The 32-input control includes the repeated beginning-of-sequence frame. Relative to one explicitly streamed input, no tested width reached 20× even with full use in the repeated-range test. The overlapping read path beat blocking reads by a paired median 1.141×, minimum 1.127×. These measurements are kept separate from the fresh-window comparisons.

## Which arithmetic matches which baseline

On two layer-zero windows, each with 4,096 rows and eight captured inputs, FoldStock matched all 65,536 Stock8 scores. Only 3,540 matched independent Stock1 calculations bit for bit. **FoldPacked matched all 65,536 Stock1 scores.** It preserves the vector-dot reduction order. Stock8 uses a different tiled reduction order. A rounding difference can change a later greedy decision. The old GFA09 mismatch with Stock8 still stands.

The 133-byte direct record stored the original two half-precision fields, a common minimum code and the 128 payload bytes. Every uniform header was checked for unit scales and matching minima. Reconstruction of all 144 source bytes was required. Both direct finishes matched their respective controls. Across four mirrored resident trials the Stock8 finish ran at 1.114× FoldStock and the Stock1 finish at 1.069× FoldPacked. Encoding and inversion cost 10.218 and 4.629 ms for the two slices, outside the resident timers.

The 7.64% reduction applies to eligible records before indexing and format overhead. The direct format was tested in RAM. The streaming and full-block tests used original GGUF bytes. Keep the compact kernel as an option and defer a checkpoint conversion.

## K8DNZ field and exact storage probes

The Rust experiment reuses the deterministic fixed-v1 observer. It checks tick 256, the paired emission and miss behavior. Applying its phase to weight coordinates is a provisional experiment. At each of layers 0, 25 and 50, the first eight spans trained integer frequency tables and eight separate spans tested them. Each span contains eight up-projection rows. Gate and next-layer reference slices use matching coordinates. The rotated control shifts 17 rows within each partition. Every run verified headers, nibble ordering, a complete integer rANS inverse and exact stack termination.

| Context for the up weights | Stored target bytes | Interpretation |
|---|---:|---|
| Original Q4_K | 718,848 | Three held-out slices |
| Uniform header and unconditional rANS | 581,614 | 19.09% smaller |
| Fixed-frustum wave phase | 582,315 | Four bytes larger than scrambled phase |
| Scrambled phase | 582,311 | Control |
| Opposite half-turn | 582,766 | First half decoded before second |
| Same-layer gate | 583,107 | Rotated control 583,119 |
| Next-layer up | 583,099 | Rotated control 583,110 |

Totals include 16 framing bytes per slice, probability tables, five header bytes per block, stream bytes and final state. The last two methods also need the reference. An original matching reference costs another 718,848 bytes across the three targets if it is not already present. The plain integer decoder alone took 9.109 ms to recover the codes. At the older measured 1,195 MB/s scan rate the saved bytes would avoid only about 0.115 ms of reading. The decoder is roughly 79 times over that budget before repacking or computing. Stop this decoder for live inference. There is no evidence here for a reusable geometric law across these weights.

## A live test of useful output

SmolLM2 135M Q4_K_M ran on the pinned CPU backend. The proposer searches the current suffix or a previous, separately generated response to a related prompt. It sees no future target continuation. The verifier consumes the last committed token plus up to 15 proposals. It keeps the accepted prefix, emits the target decision and removes rejected KV positions. The engine checks the final position after every call. Timers include proposal lookup, verification, greedy selection and rollback. Prompt prefill and creation of the prior response are outside the warm comparison.

| Related request | Width | Accepted drafts over two runs | Decisions per call | Matched greedy replies | Warm decode speed |
|---|---:|---:|---:|---:|---:|
| Rename a function | 8 | 56/56 | 8.00 | 2/2 | 1.774× |
| Rename a function | 16 | 60/60 | 16.00 | 2/2 | 1.966× |
| Change sum to product | 8 | 24/56 | 1.60 | 2/2 | 0.924× |
| Change sum to product | 16 | 26/74 | 1.68 | 2/2 | 0.844× |
| Change one detail of a story | 8 | 2/18 | 1.03 | 2/2 | 0.926× |

The two passes repeat the same 32-decision fixture in opposite timing orders. The rename returned the same 32 IDs as the prior request. The product variant shared 12 aligned IDs with the earlier output. The edit test charged 368.653 ms to build the rename prior separately. The 16-position run averaged 92.134 ms vs 181.148 ms stock. Building that prior just for one query would lose time. Reuse an already available answer. This is a greedy ID check of short outputs, with no independent assessment of code quality or equivalence of every logit. The earlier width-eight screening run is retained in draft.tsv. The table uses the direct width comparison in edit.tsv for both code cases.

A suffix-only draft produced zero accepted tokens on the story and rename. Repetition produced 1.78 decisions per call at width eight and 0.986× decode speed. With default tiled arithmetic both draft widths diverged on the repeating prompt at decision 24 in both passes. Those results are rejected. The vector-path comparisons disable tiled multiplication on both the baseline and candidate and use their own serial reference. They do not certify equality to default tiled generation.

## From these results to a single user's target

| Baseline | Observed rate | 14× target | 20× target |
|---|---:|---:|---:|
| Historical GLIMMER01 isolated user, one timed additional token | 0.01896 tok/s | 0.2655 tok/s | 0.3793 tok/s |
| GFA10 FoldStock per stream with eight simultaneous streams | 0.02098 tok/s | 0.2936 tok/s | 0.4195 tok/s |
| GFA10 FoldStock aggregate across eight streams | 0.16780 tok/s | 2.349 tok/s | 3.356 tok/s |

Use the isolated-user goal for interactive work, with a new same-engine baseline before declaring a win. The historical one-token run is too short for a reliable comparison. The per-stream GFA10 reference has a 47.6765-second step. At that pace 14× allows 3.405 seconds per useful token and 20× allows 2.384 seconds. With nine useful tokens the entire pass must finish within **30.65 seconds** for 14×. With 13 useful tokens the 20× budget is **30.99 seconds**. Include proposal, all layers, attention, output head, sampling, failed verifications and KV repair.

The aggregate target is much harder. At 16 useful outputs, 14× aggregate would require a full pass in 6.81 seconds. Simply repeating the median measured cold FFN time of 180.934 ms across 52 layers already estimates 9.41 seconds before the rest of the model. This illustrates the risk of mixing denominators. It is not an inference forecast.

## Decision for the next build

1. Preserve GFA10 FoldStock for eight independent streams. Use FoldPacked for a one-user prototype and compare every sampled operator with the serial stock path.
2. Keep one bounded reader and two buffers. Verify each causal candidate group across the same weights. At width 16, two groups of eight can share each tile. Verify attention masks, position IDs, output-head ordering and rollback before allowing a token to commit.
3. Start with repeat edits where the prior response already exists. Following a mismatch, use the authoritative token and return to ordinary decoding when the prior has no useful matching span. Count every abandoned proposal. Compare with a stream-only baseline to separate the benefit of scheduling from that of the draft.
4. Use 9 and 13 useful decisions as provisional projection screens. Decide the final result by matched generated IDs, stops, state after rollback and actual committed tokens per second against a fresh one-user control. Avoid a full checkpoint run until the small tests justify it.

## Reproduction and evidence

The included launcher reads the original TensorTot checkout on this Mac and writes only unique result folders plus transient binaries. It verifies source, small evidence, capture and library hashes. The GGUF is checked by metadata, size and unchanged file identity. There was no new full-model hash. No weights, private activation data, build products or external downloads are included. Use the run guide in the kit for individual modes.

The stored run IDs under evidence/gfa11 are Hs4Uha for field, slice and draft, ZEEslx for fresh reads, c9SrjN for wider reads, Ek39EN for the direct edit comparison, 5VFaeO for block equality and l7JW0s for cold neighboring controls. These were incremental probes. Provenance files record each actual source fingerprint. The final launcher consolidates modes and the selected earlier source variants are retained under revisions. An early launcher fingerprint can differ from the final one. The archived summary joins measured results from those runs.
