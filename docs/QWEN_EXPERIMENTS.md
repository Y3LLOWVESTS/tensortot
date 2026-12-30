# TensorTot | Can Qwen deliver another 5–10×?

30 December 2026 · Qwen3-32B Q4_K_M · Intel MacBook Pro, 8 GB · one greedy CPU sequence, four workers

**Recommendation. Keep GFA13 Window24 as the control. Test 16-position panels inside the streamed feed-forward projections at widths 24, 48 and 64.** At 64 positions the most we could get from a wider window alone is 2.67× if time per pass stayed flat and every position committed. The measurements below make the next decision concrete. Can we increase useful output while keeping computation hidden behind the single weight read?

For interactive use, also test combining prompt processing with the first verification pass. This can reduce the wait for the first reply even when steady-state decoding stays the same.

## What the 61× result measures

The [Qwen archive](../evidence/gfa13/qwen/trial-first/) is one interrupted comparison. Both arms used the pinned Ollama-derived llama.cpp CPU backend directly. See [GFA13](GFA13.md) for the build, flags and exact input. The 20-token prompt repeats four colors five times. No chat template was applied. One target-model pass confirmed all 23 proposals from the suffix rule and supplied one more token. All 24 arrived together.

| Measurement | Stock | Window24 |
|---|---:|---:|
| Prefill, excluding model loading | 80.778 s | 24.171 s |
| Recorded decode | 19 tokens in 1,316.258 s | 24 tokens in 26.976 s |
| Observed decode rate | 0.014435 tok/s | 0.889673 tok/s |
| Available for independent comparison | 19 | First 19 of 24 |

- **61.63×** divides the observed rates. Equivalently, 24 positions per pass times 69.277 seconds per stock step divided by 26.976 seconds per trial pass. The ratio includes both a change in memory access and more work per pass. Neither contribution was isolated experimentally.
- **48.79×** compares time to obtain the first 19 IDs, charging the trial the entire pass. **27.31×** also charges both prefills. Loading is excluded throughout. All 19 IDs and 19 × 151,936 float32 score values matched bit for bit. The final five trial positions lack an independent stock comparison.
- Treat the 61.63× figure as a recorded observation on this workload. One order, the incomplete reference, disk pressure and the ease of this sequence limit interpretation. A complete 24-token comparison remains open. The old Glimmer 83.1× used a historical incremental-token comparison. Its matched three-token result was 9.44×. Neither figure predicts chat performance.
- The same Window24 code on the smaller checkpoints yielded 0.926× stock on TinyStories and 0.871× on SmolLM2 when pooling both orders. TinyStories accepted 0/23 proposals and exercised no Q4_K path. SmolLM2 accepted 14/53 in ten rounds. Each had a faster first order and a slower reverse order. The repeat prompt alone does not ensure acceptance.

## Which TinyStories engines matter

The archive uses different implementations on the **same 15M Q4_0 weights**. Where marked warm, throughput pools two passes on 18 starts. The last column counts full reply matches against that experiment’s TensorTot Dense over its larger suite. Rates from different suites or timing boundaries should stay separate.

| Implementation | Tokens/s | Timing | Complete matches |
|---|---:|---|---:|
| [TT20B Near1536](../evidence/tt20b/warm-rates.tsv) | 5,028.26 | Warm | 83/144 |
| [TT20D Near1536](../native/tt20d/README.md) | 5,006.78 | Warm | 84/144 |
| TT20D Near2048 | 4,903.93 | Warm | 95/144 |
| [TT12 Exit3](../evidence/tt12/warm-rates.tsv) | 4,978.79 | Warm | 0/90 |
| [TT20 Lens](../evidence/tt20/warm-rates.tsv) | 4,732.80 | Warm | 52/136 |
| TT20D Near4096 | 4,166.10 | Warm | 126/144 |
| TT20B Proof | 4,303.74 | Warm, training overlap | 144/144 |
| [TT19 Simd](../native/tt19/README.md) | 4,128.06 | Warm | 128/128 |
| TT20D Proof | 3,982.42 | Warm | 144/144 |
| [TT40 Flow](../evidence/tt40/summary.txt) | 3,951.10 | Includes prompt, two orders | 48/48 |
| [TT26 Proof24](../evidence/tt26/full/summary.txt) | 3,786.00 | Full suite | 160/160 |

**What to borrow**

- **TT19 Simd and TT40 Relay/Flow.** Reuse prepared inputs, keep workers active, process a block while it is hot, and select schedules per shape. Flow measured 5.26× against Dense, 2.22× against TeamDense and only 1.083× against Three. The last comparison estimates the incremental benefit over its strong predecessor. Multiplying 5.26 by 61.63 would count overlapping work.
- **TT20D Near and Proof.** Near ran the whole body but scored a learned subset of vocabulary rows plus input exceptions. Its 5,007 tok/s therefore comes with substantial reply changes. Proof rechecked competing rows and corrected 5,669 proposals. Its warm lead reversed across the suite, where Simd reached 3,605.06 tok/s and Proof 3,509.41. Prefer TT20D for this comparison because [TT20C](../native/tt20c/README.md) found 32 teacher histories shared with one TT20B evaluation prompt.
- **TT26.** Proof24 corrected 6,731 of 12,352 decisions and finished just ahead of Simd at 3,762.6. Pair24 reached 3,660.0. Fast drafts can help only when enough consecutive tokens survive to pay for their verification. TT26's name refers to the TT24 draft, separate from Qwen's 24-position window.

## Where Qwen spends work

The GGUF directory gives 384 Q4_K and 65 Q6_K streamed matrices across 64 layers and the output projection. One complete pass traverses 19,315,891,200 logical weight bytes, excluding embedding lookup and small unhooked operations. The trial's OS read counter increased by 19,320,115,200 bytes. Stock recorded about 19.35 GB per decision. The model file is 19.76 GB on an 8 GB host. Rate improvements here depend strongly on storage and memory pressure.

| Group | Logical bytes per pass | Share | Consequence |
|---|---:|---:|---|
| Q4_K | 15,099,494,400 | 78.17% | Eight-position packed dot already present |
| Q6_K | 4,216,396,800 | 21.83% | Current loop decodes one position at a time |
| Feed-forward gate, up and down, both types | 15,237,120,000 | 78.88% | First target for shared inputs and tiling |
| Output projection, included in Q6_K | 638,131,200 | 3.30% | Limited opportunity from vocabulary pruning alone |

The last two rows describe functions and overlap the type rows. Byte share differs from wall-time share. Under a simplified time-proportional-to-bytes assumption, eliminating the output read entirely buys only 1.034×. There is no measured Qwen time breakdown yet. The first experiment should collect it.

## New operator experiment on this Mac

The [comparison adapter](../native/gfa13_probe/width.cpp) reads six actual Qwen weight slices, each at most 2 MiB. The slices cover the first rows of layer 0 gate, layer 0 and layer 8 down, layer 0 attention output, the final output head and layer 63 up. Four CPU workers use the same Q4_K packed kernel and Q6_K dot as GFA13. Deterministic synthetic activations are quantized before timing. Data are resident. The timer includes worker launch and join. It excludes disk reads, activation preparation, attention, sampling and KV maintenance. These are operator measurements.

1. [Width screen](../evidence/gfa13/probe/width.tsv). Two opposite orders. Width 128 took 5.57× the aggregate compute time of width 24 for 5.33× as many positions. **0 of 57,984 sampled Q4_K blocks** met GFA10's exact unit-scale condition. This sample gives little reason to prioritize Glimmer's specialized branch. It cannot establish a zero hit rate over the entire checkpoint.
2. [Panel comparison](../evidence/gfa13/probe/panels.tsv). For each width, run full row, 16-position panels, 16-position panels, full row. The candidate finishes 16 positions over the resident rows before starting the next 16. Each individual dot retains its original reduction order. All 1,247,968 sampled output slots across widths compared bitwise equal between schedules. A separate single-column check covers the first eight Q4_K lanes of every sampled row. The Q6_K comparison tests the schedule with the same native dot on both sides.

| Positions | Original loop, ms | Panel16, ms | Aggregate speedup | Rough Panel16 projection time if scaled to all rows |
|---:|---:|---:|---:|---:|
| 24 | 5.280 | 5.047 | 1.046× | 7.67 s |
| 64 | 15.646 | 13.513 | 1.158× | 20.74 s |
| 128 | 33.363 | 25.910 | 1.288× | 39.85 s |
| 256 | 84.889 | 53.567 | 1.585× | 82.73 s |

Timings sum the six sample means. The largest individual gain at width 256 was **2.65×** for the sampled Q4_K down projection with 25,600 input elements. Large activation arrays are a plausible explanation. A cache counter test would be needed to attribute the gain.

The right column is a planning calculation. Multiply each sample's mean seconds per row by the GGUF row count of its type and input dimension. Average the two 5,120-input Q4 samples for that class. The [review script](../scripts/gfa13-probe.sh) prints the calculation. It extrapolates tiny resident samples, including thread setup, to different tensors and tile sizes. This can overstate or understate the kernel cost. It is neither a hardware limit nor a measured generation rate. In particular, the CPU can overlap disk I/O.

## What another 5× or 10× would require

Count only committed tokens for a single sequence. The targets are **4.4484 and 8.8967 tok/s** relative to 0.889673. If a round commits C tokens and costs T seconds including proposals, verification and rollback, its rate is C/T. For many rounds divide total committed tokens by total time. Never average ratios or credit a rejected tail.

| Committed tokens per pass | Maximum time for 5× | Maximum time for 10× |
|---:|---:|---:|
| 24 | 5.395 s | 2.698 s |
| 48 | 10.790 s | 5.395 s |
| 64 | 14.387 s | 7.194 s |
| 96 | 21.581 s | 10.790 s |
| 128 | 28.775 s | 14.387 s |
| 256 | 57.549 s | 28.775 s |

- At the measured 26.976 seconds per round, the two targets require 120 or 240 useful positions. At 128 or 256 evaluated positions respectively, that means at least 93.75% of the window must be useful. The relevant statistic is the length of the consecutive correct prefix before the first miss. Isolated later hits cannot help.
- Staying at 24 requires 3.58 or 7.16 GB/s of effective projection throughput if the full read remains. The recorded 0.716 GB/s includes computation and waiting. It is not an SSD bandwidth measurement.
- At width 128, even the optimistic case of complete disk overlap needs around 1.39× more projection throughput than the panel extrapolation for 5×. At 256 the corresponding requirement for 10× is around 2.88×. Both leave other model work to pay for. The current data favor a measured 48/64 check before widening further.
- A separate check comes from the 31.98 billion scalar weight products per position in the hooked projections. Keeping that exact workload would require about 142 or 285 billion such products each second, plus the other operations. A panel speedup and a wider window must be evaluated together because they affect the same pass.

## Experiments in recommended order

### 1. Measure overlap and carry Panel16 into real streamed tiles

Keep the 24-token reference executable intact. In a separate trial, add a single set of counters for bytes, cold first-tile waits, next-tile join waits, compute, barriers, quantization, head and total elapsed time. Count overlapping intervals once on the critical path. Compare the current row loop with Panel16 **inside** each 6 MiB tile, before the reader may overwrite it. Start with 24 positions and one actual gate/up/down block containing each down type. Follow with 48 and 64 using the same rows. Include a nonmultiple of eight in the correctness check. Verify the reader still reads each tile once. Retain this schedule only for shapes that win in both orders.

### 2. Reuse the feed-forward inputs and pack the Q6_K rows

Borrow TT40 Relay's reuse principle and [GFA11's shared gate/up input](GFA11.md). First quantize and pack the common gate/up activations once per layer and batch. Prove input identity and lifetime. Do not reuse a pointer after the graph allocator recycles it. Compute each output in its existing reduction order. Separately try a four- or eight-column Q6_K dot that unpacks weights and signed scales once for several inputs. Compare every output against the original Q6_K dot on real rows. Measure gate/up sharing, packed Q6 and both together. Prioritize the 25,600-input down rows. Do not change the GGUF or store a second checkpoint.

### 3. Keep a reader alive across projections

The [current hook](../native/gfa13/hook.inc) blocks on the first tile of each matrix and can create a reader thread for each next tile. Try one persistent reader with the same two buffers, then look one tile ahead across adjacent matrices when execution order is known. Tag each buffer by tensor, offset, size and generation. Drain or discard a prediction on a graph change. Count unused reads. Keep a change only if wait and wall time fall without higher swap or extra model traversals. Skip cross-matrix lookahead if measured first-tile waits are small.

### 4. Widen the verifier only when each extra position earns its cost

Start with a fixed output budget, for example 96 tokens for the 24/48 comparison and 192 for 24/48/64. Use the same prompts and stopping rules in every arm. Begin with a single diagnostic round to avoid a long run when the target already misses the budget. Record accepted length, committed length, first rejection, actual reads, first visible output and total time. At 26.976 seconds, 25 committed tokens beat the present rate. At 40 seconds it takes 36. With 64 correct positions the break-even time is 71.94 seconds, while 5× requires 14.39 seconds. Report the two thresholds separately.

The current implementation cannot simply take a larger CLI number. In the experimental copy, change the Rust proposer cap, C++ decision limits, batch allocation and checks, hook scratch sizes, reporting and context length together. The current batch and microbatch are 64 and context is 256. At 128 or 256 ensure a logical window actually makes one model traversal. Increase context for the prompt and position budget. Check KV position, rollback after a miss, end-of-generation and the next step after rollback. Reject a silent split into multiple full reads as evidence for a one-pass design.

### 5. Fuse prefill and the first window for shorter waits

The suffix predictor can read the prompt without first running the model. Feed 19 prefix inputs followed by the 24 verification inputs, starting with the pending last prompt token, in **one 43-position causal batch**. This fits the current batch size. Request logits only for the last 24 inputs and map batch indices correctly. Compare each score against separate prefill and Window24. Test an early mismatch and verify the retained cache position. Current prefill plus decode takes 51.147 seconds. A combined result below 34.098 seconds gives a 1.5× improvement to the first complete burst, excluding load. Report this metric separately from sustained decode.

### 6. Predict when to draft and when to fall back

TT20D and TT26 support using cheap candidates under exact verification. Start with the current committed-history suffix match and add a confidence rule using match length, repeated occurrences and the previous rejection. From a separate development set, choose the width with the best measured total committed tokens divided by total time for each confidence group. Include width one. If no candidates justify a long round, fall back to the measured fastest short path. Avoid loading a second 32B checkpoint. A small model would require compatible tokenization or explicit text-to-target retokenization, with all costs counted.

Test four inputs separately. Use the original colors control, a structured continuation with a deliberate change, a code edit and an unseen story or chat prompt. Freeze the settings before held-out prompts. A previous-answer edit is a separate workload that must state how the answer was obtained. GFA11's SmolLM2 rename reached 1.966× with a prior answer, while a semantic edit fell to 0.844×. No recorded future IDs may enter a live proposal. This experiment targets **generalization**. The current 23/23 color run has no extra acceptance available at width 24.

### 7. Reserve vocabulary shortcuts for the end

Only pursue the TT20D Near/Proof pattern if the measured output head is costly. Use a shortlist to propose a winner and compare against the full head during audit. Any skipped competitor needs a conservative numerical bound with deterministic tie handling. An exact winner alone does not satisfy the original all-logit comparison. Label winner-only work separately. The full-score control remains the promotion standard.

## How to keep the original result testable

1. Keep [GFA13](GFA13.md), the original evidence and model digest unchanged. Use a new run directory for each arm. Include toolchain, model, CPU settings, memory headroom, order, prompt IDs and source hashes. Avoid a new full stock run while the machine is low on disk or swapping. A fresh matched 24-token stock run still needs to finish before calling this a full baseline.
2. First compare a candidate against the saved Window24 score stream on all 24 positions and the independent stock stream on 19. Those are two different checks. For an eventual claim, compare every committed token, stop, score bit and post-rejection continuation against an independent serial reference over the same output budget. Exclude every incomplete pair from full-run speedup claims.
3. Keep the 24-token control unchanged for short requests. Wider trials need a longer budget and a Window24 control that advances through repeated windows on that same budget. Limit adaptive short requests to the remaining output count. Report first output, prompt plus decode, decode only, CPU and read counters, and peak memory separately.
4. Run a second order only for a surviving candidate. Promote only when the exactness checks pass, the old fixture holds up against the concurrent control, and the intended workload improves in both orders. Report all workloads including losses. One verified 24-token burst cannot establish a 5× gain on conversation.

## Reproduce the review

Run from the TensorTot checkout. The first two commands require no weights. The last two read the TinyStories archives.

```bash
bash scripts/gfa13.sh review
bash scripts/gfa13-probe.sh review
bash scripts/tt19-report.sh
bash scripts/tt20d-report.sh
```

For a fresh operator screen, place the pinned Qwen file as described in GFA13. Verify it once. The probe only checks the file size so repeated operator runs avoid hashing the 19.76 GB file. A local GFA13 build is required and is prepared automatically if missing. The following commands perform no full-model generation.

```bash
bash scripts/gfa13.sh verify qwen
mkdir -p runs/gfa13
probe_run=$(mktemp -d runs/gfa13/probe.XXXXXX)
bash scripts/gfa13-probe.sh > "$probe_run/width.tsv"
bash scripts/gfa13-probe.sh panels > "$probe_run/panels.tsv"
```

Raw times will vary. The initial width screen preceded the addition of the panel comparison switch to the adapter. The original trial binaries were used for the model evidence. No experimental panel loop was installed into the inference engine.
