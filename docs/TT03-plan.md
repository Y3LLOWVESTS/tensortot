# tensortot • Build plan v2

**18 December 2026 | TT03 evidence and the next engineering decisions**  
Rust on Intel macOS · one active sequence · original GGUF frozen · 10× committed output as the research target

## 1. Decision for the next session

Keep the TT03 exact Rust decoder as the working reference for TinyStories. It improved both paired runs. Preserve stock Ollama as the external product baseline. The engines disagree on a near tie, so the higher Rust number is still an engineering result. **There is no verified 10× result, no demonstrated model-wide 99% compression and no established frustum-specific token speedup.**

The most useful discovery is about **where to put an input on the spiral**. The raw tensor column index is a poor default. Order input coordinates by the directions the model uses on real tokens. Put strong coordinates at strong samples of the fixed wave. Map opposite rows by how well their shared and differential responses can be predicted together. Compile the result in input order so the live kernel reads adjacent memory. This is implemented in TT03. It improved two diagnostic layers. A plain learned projection still predicted the important channels better.

**Next build** — TT04 should predict how each feed-forward channel changes the downstream result. Spend an exact dot product on the channels with the most influence. Test this first as a measurement. Require a bound or full verification before skipping any calculation in the exact engine. Keep approximate experiments off the generation path. See sections 9–12 for the implementation sequence, thresholds and alternatives.

| What we can decide now | Evidence | Action |
|---|---|---|
| Reuse the same input across Q, K, V and gate/up | Fusing the dispatches raised pooled Rust throughput from 658.41 to 792.74 tokens/s | Retain |
| Compile the head into groups of eight unique rows | Added another 6.85% over fusion to 847.01 tokens/s pooled | Retain for greedy TinyStories |
| Replace learned gate and up matrices with 48 projections | Even the best mapped pair fit left about 0.92 relative error in the nonlinear product | Reject as an exact replacement |
| Generate the 48 regular paths as needed | 192 B of phase parameters versus 9,216 B of samples, with a 0.291 µs median difference per bank | Keep as a candidate when cache pressure matters |
| Learn the coordinate map | More of the important activation signal found in both layers | Carry the idea into TT04 with a stronger control |
| Train a large draft generator now | Best free and perfect proposal ratio for this verifier was 1.85× | Defer. Reopen only after the verifier budget changes |
| Use a 135M result to forecast 1B and larger | Native helper failed to bind its private socket. TT03 supports only one TinyStories digest | No forecast. Obtain a separate native baseline first |

The distinction behind these decisions is simple. A short rule for the wave can be evaluated cheaply. The much harder problem is finding a short rule for what a trained layer **does** on the inputs it sees. Those are two different measurements.

### How this changes the previous plan

This is the working successor to `tensortot_Build_Plan(2).md`. It does not require overwriting any existing file. The earlier plan and TT01/TT02 are evidence records. In an eventual project integration, use this document as the main plan and retain v1 as a historical reference.

| Previous section | Revision |
|---|---|
| 1–3, scope and history | Retain independent Rust work, immutable GGUFs and the exact target. Move the field learner behind a cost test. Replace stale statements that no end-to-end internal result exists. |
| 4–5, geometry and pilot | Keep the fixed-v1 contract. Add activation-conditioned placement, phase compilation, exact bank tests and independent controls from sections 4–6 below. |
| 6–8, reference and verification | Maintain separate product, native and Rust results. Use the new verifier screen as a Rust measurement. The independent native experiment remains open. |
| 9, field proposer | Do not start a large training run. First measure whether downstream decisions are predictable and affordable. |
| 10–11, exact methods and native design | Promote row reuse, grouped dispatch and panel layout to tested status for this one model. Keep other kernels on trial. Distinguish a changed student from accelerating the original. |
| 12–15, integration and milestones | Use the release rules, file map, run commands and handoff in sections 12–16. Keep earlier native scripts and historical identities for reproducibility. |

## 2. Scoreboard and what a token means

One token counts when the output decision is committed to the single user's sequence. A wave sample, a color, a dot product, an unused draft, a second concurrent request and a prompt token earn zero output credit.

| Run | TT02 | Fused body, old head | TT03 | Ollama, separate screen |
|---|---:|---:|---:|---:|
| First launch | 644.23 | 779.12 | 830.72 | 800.94 |
| Second launch | 673.23 | 806.84 | 863.95 | 748.26 |
| Both launches, total committed / total decode seconds | **658.41** | **792.74** | **847.01** | **773.70** |

Rates are tokens/s. The rows line up by launch number only. Ollama was timed separately. The two Rust launches used the same kernel sources with diagnostic additions between builds. Each launch rotated three arms across three prompts and three repeats. Each arm committed 576 timed tokens per launch. The separate warmup/audit checked 192 decisions × 32,000 scores, every final hidden-state component and the three saved ID sequences. The audit does not multiply the number of distinct decisions by repeated timings.

- **Internal result.** Aggregate TT03/TT02 was 1.2865×. All 18 paired observations improved. Their median ratio was approximately 1.283×, with observed range 1.076–1.582×. Including prefix processing, pooled TT02 and TT03 rates were 590.47 and 757.85 tokens/s. Setup and process launch are outside these timers. No claim about peak memory or thermal stability follows.
- **Default result.** The user's unchanged `ollama run` recorded 1,280 generated tokens in 1.720322 s and reported 744.05 tokens/s. Its prompt lacked the comma and ended in “who.” Total duration 2.281630 s included loading. Keep this as historical default behavior. Its working 10× target is 7,440.5 tokens/s.
- **Closer product screen.** Ollama 0.40.24, unmodified local tag, raw text, non-streaming, temperature zero, seed 42, 64 generated tokens. Context reported 128, size_vram zero. No forced thread count. One warmup per prompt then three measured repeats per launch. Repeated responses were stable. Prompt cache state was server-managed. The API uses its own evaluation boundaries. The Rust timer includes the forward pass on the pending final input token. The products differ in tokenization boundary, cache controls, runtime, and possibly sampling and numerical details. No API speedup ratio is certified.
- **Short-run caveat.** A single 64-token result can move the rate materially. Forest reached 791.91 and 646.29 tokens/s in the two stock screens. Keep both. The first Rust reporting command returned a broken-pipe status after the successful timing and ID assertions. The cause was truncating a digest pipeline. The included script writes the complete digest before displaying three lines. The second run finished cleanly.
- **The provisional goal.** Ten times the 773.70 product screen is about 7,737 tokens/s or 129.25 µs per committed token. This is a planning budget. Replace it with 10 times the matched benchmark for each model and workload. Do not use the slower earliest Rust loop as the denominator.

### One disagreement that matters

| Prompt fragment, exactly as sent to Ollama | Stock eval tok/s pooled | TT03 decode tok/s pooled | Same 64-token response bytes |
|---|---:|---:|---|
| Once upon a time, there was a little girl named | 808.61 | 826.20 | Yes |
| One day, in the forest, a little dog | 711.73 | 881.71 | Yes |
| Once upon a time, there was a little boy named Tom. | 809.23 | 835.19 | No |

The last response starts “ Tom had” in Ollama and “ Tom was” in Rust. On a separate three-token diagnostic, Ollama reported a log-probability difference of about +0.003681 for “ had” over “ was” even with repeat penalty set to one. The Rust adapter returned a logit difference of +0.0203438 for “ was” over “ had”. These numbers describe opposite decisions. They do not identify a unique cause. Comparing text hashes cannot prove identical internal token IDs.

Freeze this as the first native compatibility fixture. Compare the prefix including BOS, the first generated token 4335 and the second decision between 471 and 750. Compare pre-sampler logits, transformed scores, scale and activation quantization, position IDs, normalization epsilon, rotary parameters, accumulation order and ties. Begin at the first differing hidden state. Do not special-case those words, remove this prompt, or loosen the ID gate. A native port should run both kernels inside the same target runtime.

## 3. What transferred from compression

The historical values below were reviewed in project evidence. They were not re-encoded in TT03. The low-dimensional examples have a real explanation that points to a very specific design.

| Measured history | Why it mattered | Inference experiment it justifies |
|---|---|---|
| REF22 gradient `G(x,y)=(x+2y) mod 256`, 128×128 gray8, 16,384 → 37 B | Each pixel is determined by coordinates and a small law. Other packet contracts produced 53 and 90 B. | Turn the field into a calculation that touches only parameters and input summaries. |
| Clean composite 45 B, eight isolated faults 67 B, periodic-fault packet 50 B under a related mode | The last case had 512 bad pixels, but one exception in an 8×4 repeated tile. The pattern of errors mattered more than their count. | Measure shared residual patterns after projection. Count index, scale, correction and lookup costs. |
| Affine 1,980 → 42 B, modular 1,280 → 38 B, polynomial 1,024 → 33 B | These specific mathematical fixtures saved roughly 97–98%. The 99% cases were particularly regular fields. | Establish a legal coordinate system before fitting. |
| Shuffled polynomial 1,024 → 943 B, pseudorandom 1,024 → 1,047 B | Same polynomial values in the wrong order lost most of the advantage. A generator could also expand its input. | Keep shuffled coordinates, signed constant waves and learned low-rank controls. |
| Snapshot study, Kennedy motion 4,837 B vs copy 4,997 B even though copy got 205 more cells right | Correct guesses carry different value. The numeric twin matched the physical recursive bodies. | Score predicted channels by avoided output damage and saved time. Require a non-geometric twin. |
| Flower RGB8 AFR6 historical handoff, 1,179,648 → 204,856 B | An anchor and brightness plane carried most information. The exact correction stream was still 15,198 B. | Use a shared basis plus paid exceptions. Treat the earlier 378,701 B checkpoint as a different stage. No image code is resumed. |
| TinyStories KGG04 19,077,344 → 6,743,347 B, SmolLM2 KGG07 105,454,432 → 94,807,523 B | TinyStories had an unusually strong pair and row identity structure. Larger-file storage behavior was materially different. | Repeat the census by role. The input embedding selects a row, while the head scores many rows against a different state. |
| KUTRC06 Q1_0 1,863,680 matching payload bits, 524,160 → 261,819 B combined | The two sign planes matched in that window. Separate scales were cheaper than a guessed multiplier. | Share a sign projection only with aligned inputs. Scale the block outputs independently. The conditional 94.07% saving required an anchor. |
| KUTRC07 layer12_k45 476,160 → 283,718 B. Same-file layer12/15 control selected independent coding | Two precisions of related weights can be useful storage partners. They may never be needed simultaneously during inference. | Only share live work between operators with the same input and compatible mathematical meaning. |

### Translate a short law into an inexpensive operator

For an affine row `w[j]=a+bj`, two input sums suffice for every such row. Compute `S=Σx[j]` and `M=Σj x[j]` once, then return `aS+bM`. If a modular generator wraps, account for wrap locations. Ordinary neural arithmetic cannot silently use modular values.

For a piecewise linear row let `κᵢ = w[i−1]−2w[i]+w[i+1]`. Build suffix ramps `Rᵢ = Σ_{j>i}(j−i)x[j]` in a backward pass. Then

    w·x = w[0]S + (w[1]−w[0])R₀ + Σᵢ κᵢ Rᵢ.

For a periodic correction of period P, build `C[r]=Σ_{j mod P=r}x[j]` once and multiply only the P amplitudes. For independent exceptions add their genuine differences times x. Choose a native tile when these alternatives lose. Direct computation is attractive when the same summaries are reused across many rows.

**Why the old 12.95× result did not carry over automatically.** The 768×128 fixture was designed from 16 waves and four terms per output pair. Its dense i64 path used 98,304 products and the direct version 1,992. The precomputed bank alone was already fast. The slope-change method added about 1.05× over that shared bank. The learned TinyStories gate slice still had 86,705 nonzero pointwise corrections out of 98,304 codes. A trial representation was estimated at 191,860 B against 55,296 B packed Q4. Across its Q4 layers 5,332,470 of 5,598,720 interior second differences were nonzero. Fitting more digits to this particular predictor has little leverage.

The compression experiment to emulate is the discovery of a simple common law. A compressed archive that must be streamed and expanded for each token can make inference slower. Pack once at load time where useful. Measure setup time and the number of tokens needed to pay for it.

## 4. Fixed geometry and the map we actually tested

### Protect the original account

A, B and C have equal circumferences. B is the small lower rim of one stationary upright frustum. The A and C dots orbit in opposite directions at unequal steady speeds. Both must arrive together at the relevant horizontal centerline contacts. During lockstep they climb at equal height, equal speed and half a turn apart. The evolving field is sampled at a valid simultaneous upper arrival. Preserve ordered local colors A then C. A timing change may yield a different pair or none. The audible hum has no established mathematical function. The image is a spatial reference.

The following numbers are **provisional engineering choices**. They define a reproducible experiment. Preserve the reference behavior separately from all AI interpretations.

| Item | Fixed-v1 fixture |
|---|---|
| Arithmetic | Q = 2³² units per turn, H = Q/2, U = Q/256. Wrap angles only. Checked clock. No floats or π in dynamics, field sampling or the integer proof. |
| Free orbit | Start A=H, C=0. Advance +5U, −7U. Local equalities at ticks 32 and 96 do not authorize transfer. Tick 128 reaches (0,H). |
| Continuity | Change the center of reference to B. The same physical contact points now read (H,0). No input consumed at release. |
| Climb | j=1…128. L=H+3Uj modulo Q, opposite L+H, t=128+j. Section radius 128+j, height 5j. |
| Landing | Tick 256 reaches (0,H). Seed-zero ordered RGB `00 A0 FF / FF 5F 00`. Numerical two-wave fixture `(−13324,−5132)`. A limit of 255 ticks and step `3U+1` discard the candidate. |
| Boundary | The numerical observer is separate from RGB. Both outputs are intermediate projections. A language token requires the remaining layers and original sampler. |

### Compile an observer once

For phase p, define `q=p>>16` and `T(p)=2 min(q,65535−q)−32767`. Flipping half a turn sends T to its negative exactly. With an angular harmonic k, moving to the other dot adds kH. Even k keeps the sign. Odd k reverses it.

    p(j) = k L(j) + 2U j + U t + offset        modulo Q
    z_b  = Σⱼ T(p_b(j)) x[index_b(j)] × sign_b(j)
    E_p  = Σ even amplitudes[p,b] × z_b
    O_p  = Σ odd  amplitudes[p,b] × z_b
    y_A  = bias_A + E_p + O_p
    y_C  = bias_C + E_p − O_p

A valid recipe and legal landing authorize the compiled bank. TT03 runs the fixed-v1 fixture and checks both sides. The fast path is an arithmetic compilation of that first legal climb. Each evaluation uses a fixed relative time. The learned operator does not drift with wall time. Use a fresh recipe check when the seed or timing changes. No geometry changes are used to improve a benchmark.

**An important limitation** follows by substitution. The sampled phase is `kH+128U+offset+(3k+3)Uj` modulo Q. A flat sequence with this slope and offset returns identical samples. TT03 checks this for every live tick of each path. Any benefit shared with the flat twin belongs to the sampled basis. The geometry can organize the design even when a faster equivalent implementation uses a linear phase counter.

### Derive the input addresses from the model

Work on the full 768×288 gate and up matrices in layers 0 and 5. The decoder supplies the actual normalized 288-vector entering these matrices. Use the scaled Q4_0 response as target. Every 32-column block applies its own scale. The fitted coefficients represent an approximation to the action of the matrix.

1. **Divide the climb.** Use 128, 128 and 32 live input samples. The last 96 positions of the third climb carry zero input. Keep the termination check at step 128. Four harmonics of each parity and two offsets per harmonic give 8 projections per parity per tile. There are 48 projections in all, 24 on each side of the parity decomposition.
2. **Collect a small independent calibration set.** Run the frozen decoder for six prompts, taking 64 real states per prompt. Center the inputs using only those 384 observations. Compute 48 approximate principal directions by four covariance power steps with reorthogonalization per direction. These are a bounded numerical heuristic. Calibration, ridge fitting and comparison to floating-point GGUF operations live in the isolated adapter. The fixed-v1 mathematics remains integer-only.
3. **Invert the address assignment.** For feature i and parity s, use direction `2i+s`. Sort the 288 input coordinates by decreasing absolute loading. Sort the live wave samples by decreasing absolute value. Place the strongest coordinates at the strongest samples. Store one sign flip and one address per live sample. The two opposite readings of a given wave must share the same assignment. Use stable index order on ties.
4. **Understand exactly what is optimized.** For a fixed list of wave magnitudes and a single direction, this maximizes their signed inner product among selections, permutations and independent flips. After aligning signs, an inverted pair of entries can be swapped for a gain `(a−b)(c−d)≥0` when a≥b and c≥d. This proves a local assignment property. It does not solve the joint nonlinear model or make all the directions independent.
5. **Fit shared and differential responses.** Normalize each projected feature by its calibration RMS after centering. Fit the even and odd banks separately to centered output rows with `λ=0.02n` ridge penalty, n=384. Fit both gate and up. Linearity of the solve means that halving sums and differences of the per-row coefficient arrays produces exactly the paired least-squares coefficients up to comparison-adapter rounding. The individual output means are paid biases.
6. **Choose opposite partners by predictive cost.** In each consecutive group of eight FFN channels evaluate row pairs jointly on gate and up. An edge (i,j) costs the squared sum of the two even residual traces plus the squared difference of the odd residual traces, summed over both matrices. A global factor of one half can be dropped. A bitmask recurrence obtains the minimum among the 105 perfect matchings. Restore original channel order before nonlinear mixing. Never reorder rotary pairs, residual paths or cached KV.
7. **Estimate the price of corrections.** Rank pairs by calibration error in the product `SiLU(gate)×up`. Reserve the worst 48 of 384 pairs for exact evaluation and use the fit on the rest. TT03 simulates these exact channels using their already recorded values. The diagnostic gives no runtime credit. A deployed candidate must actually compute and pay for these 96 channels, indices and associated down columns.
8. **Compile memory order.** The mathematical path runs in tick order. The implementation can invert the index map into a contiguous row in input order when the arithmetic permits. Integer sums in the tested range agree exactly. For floating-point paths preserve the required order or audit any difference separately.

The first three tiles describe the support length of each basis function. With learned addresses, a 32-sample function may select any 32 of the 288 coordinates. Different functions can overlap. This is an input transform of the candidate only. The original quantization blocks never change.

## 5. What the learned map accomplished

The evaluation used the three existing story prompts, 192 positions per layer independent of the six calibration starts. They were previously used for engineering and have now been inspected repeatedly. Treat them as development data. This is teacher-state evaluation on the original model. No approximate hidden state was passed to the next layer.

### End of the gate/up calculation

Let `z = SiLU(Gx) ⊙ Ux`. Lower is better in the table. Each number is `sqrt(Σ||ẑ−z||² / Σ||z||²)` across the evaluation set. These are relative vector errors. They are neither percentages of wrong tokens nor language quality scores.

| Predictor | Layer 0 | Layer 5 |
|---|---:|---:|
| Calibration means | 0.996 | 1.024 |
| Original wave order, adjacent pairs | 0.954 | 1.000 |
| Original wave order, matched pairs | 0.954 | 0.999 |
| One fixed shuffled input order, matched | 0.956 | 1.018 |
| Walsh signs, matched | 0.957 | 1.029 |
| Learned coordinates, constant magnitude with sign | 0.921 | 0.926 |
| **Learned coordinates, triangle amplitudes** | **0.921** | **0.917** |
| Learned full directions split by parity | 0.924 | 0.907 |
| Ordinary 24-direction projection, independent output rows | 0.879 | 0.860 |
| Learned coordinates with 1/8 exact pair repair | 0.823 | 0.735 |
| Ordinary 24-direction projection with 1/8 repair | 0.801 | 0.703 |

The main improvement came from learning the coordinates. On layer 0, changing from sign-only to triangular magnitude changed the error by less than 0.001. The 24-direction control uses the same number of output mixing coefficients and different basis storage and execution cost. It can combine all 24 features freely for each output. The parity design has 48 total basis directions but constrains their use in pairs. Report both distinctions.

### Can the field decide where to spend work?

A second test retained exactly 96 of 768 channel products. For chosen set S, the score is `Σ∑_{i∈S} zᵢ² / Σ∑ᵢ zᵢ²`. Higher is better. Selected values are assumed exact and other values are set to zero for the diagnostic.

| How S was chosen | Layer 0 | Layer 5 |
|---|---:|---:|
| Fixed channels ranked by calibration energy | 28.00% | 44.12% |
| Original wave order | 33.75% | 44.37% |
| Shuffled wave order | 33.51% | 41.46% |
| Walsh | 33.20% | 45.12% |
| Learned sign-only | 36.16% | 50.82% |
| **Learned triangle map** | **38.00%** | **51.89%** |
| Full learned directions split by parity | 37.58% | 52.29% |
| Ordinary 24-direction control | 41.14% | 56.46% |
| Best possible choice after seeing the true products | 83.91% | 88.01% |

The last row is a hindsight ceiling for this particular zero-fill objective. It requires the answers. Even that row leaves relative product errors of 0.401 and 0.346. It is unsafe to infer that 12.5% of channels suffice. Keeping 192 exact channels with perfect hindsight retained 93.63% and 95.54%. The down matrix can amplify, cancel or suppress these errors. That missing measurement motivates TT04.

**Structural cost test.** Equal numbers of output coefficients do not guarantee equal bytes. Gate plus up is 442,368 original weights, or 248,832 packed Q4_0 bytes. The paired candidate has 768 channel pairs counted across the two matrices × 48 coefficients = 36,864 coefficients. At an untested int8 deployment width, the coefficients alone are 36,864 B. Add a 13,872 B mapped byte bank, 1,536 float32 biases (6,144 B), 768 u16 partner/order entries (1,536 B) and at least a scale strategy. Even before scales, centering, corrections and framing this example reaches 58,416 B, already above the 24,883 B budget for tenfold shrinkage. The current FP64 fitting arrays are larger still. For exact repair of one eighth of the original gate/up rows, the raw selected rows alone cost 31,104 B. Avoid counting a repaired row's original computation and its proxy twice. A 10× layer result requires another source of leverage.

## 6. Can the compact field be read without a noticeable delay?

**For the regular bank, the added time was small in absolute terms on this machine.** For the real learned weights the reconstruction error remains the obstacle. The following are hot, isolated bank measurements on 192 real layer-0 inputs normalized to signed ±127. Each method ran in six rotating batches of 768 evaluations. Medians are per full 48-projection bank. Compare only rows within the same group.

| Input layout and method | Basis payload | Median µs | What is being paid |
|---|---:|---:|---|
| Regular, AVX2 stored samples | 9,216 B | 0.360 | 4,608 i16 wave values |
| Regular, AVX2 phase generation | **192 B** | 0.651 | 48 pairs of u16 start and increment |
| Mapped, gathered samples | 18,432 B | 8.488 | u16 signed address and i16 value per live point |
| Mapped, gathered phase generation | 9,408 B | 10.991 | Same addresses plus phase recipes |
| Mapped, contiguous phase bytes | **13,872 B** | **1.715** | 48 rows of 288 bytes plus 48 zero markers |
| Mapped, contiguous expanded AVX2 | 27,648 B | **0.698** | 48 rows of 288 i16 values |

**How to use the finding.** The regular bank's parameter payload fell by 97.92%. The actual operation took 0.291 µs longer, about 1.81× the time of an already cached table. For the mapped basis, the byte representation cut the expanded payload by 49.83% and cost about 1.017 µs extra. It was about 6.4× faster than our scalar indexed generator. That gain combines contiguous access, a different representation and SIMD. The controls do not isolate those factors. Choose the fastest layout that fits the live cache, then time it in the layer. None of these savings applies to the whole GGUF.

**The byte representation.** The sampled phases are multiples of U. There are 256 possible sampled triangle values. A mapped row contains at most 128 nonzero samples, so at least one phase code is unused. Choose a missing code as that row's zero marker. Place the signed target amplitude's phase code at its input column. In a 16-lane group, widen the phase bytes, shift left eight bits, fold around the half turn, then zero the marker lanes. The sign reversal is already represented by the opposite phase. TT03 checks every mapped coefficient and compares all 48 outputs against scalar evaluation on each input. Accumulations obey `128×32767×127 < 2³⁰`. The separate suffix-ramp identity also matched the original bank with 1,108 nonzero terms versus 4,608 live samples.

These are logical payloads for the active representation, excluding executable code and container overhead. The lab holds alternatives simultaneously. The timers exclude offline fitting, input scaling, channel mixing, the model and allocation of the basis. Timing a field by itself cannot establish a speedup for the complete inference path. Run-time compression can be valuable when the saved reads exceed the decode cost. For a single hot bank, an expanded vector can win.

## 7. Keep the exact engineering win

TT02 stored the original compact Q4 data with precomputed block scales. TT03 builds on that verified baseline. The new code uses the first generic property seen in the compression work, repeated use of one already available input.

1. **Concatenate output rows.** Each of six layers used seven synchronous dispatches for Q, K, V, attention output, gate, up and down. Concatenate Q/K/V and gate/up rows at setup. The number of layer dispatches falls from 42 to 24 per token. Keep attention output and down separate because they consume newly computed inputs. This changes scheduling, not the number of Q4 products. Retain the existing 16 accumulators and final reduction order.
2. **Repack the vocabulary projection.** The head stores 15,072 unique rows for 32,000 output IDs. TT03 processes eight rows simultaneously. Each 32-byte load supplies four signed weight bytes from each of eight rows. Broadcast the four matching activation bytes, multiply and sum in the corresponding lane, then apply the original block factor. Keep the nine block additions in their original order. The quantized activation excludes −128. A two-term signed sum is bounded by 2×128×127=32,512. No AVX2 pair saturation occurs in this range.
3. **Preserve greedy ties.** Rows are inserted in order of their first token ID. Search for a strictly larger score among the unique rows and return its earliest original ID. Duplicates cannot change this result under the current greedy rule. A sampler that assigns separate probabilities or penalties to individual IDs must preserve multiplicities and per-ID transformations. Restore full scores for that contract.
4. **Check behavior.** The audit expands the comparison logically over all 32,000 original IDs. It checks finite scores, bit equality, hidden states, token IDs, stopping and the saved sequence digests. The timed path computes its own continuation, feeding its own chosen ID. The saved traces are assertions, never live input to this timing loop.

The original model, TT02 and K8DNZ remain unmodified. TT03 is a separate research kit. Both decoder versions and multiple head layouts are resident in the benchmark. No process memory reduction is claimed. The source model is still required.

### Where 10× runs out of time

The second separate phase profile measured 975.7 µs for the decoder body and 173.6 µs for the vocabulary head plus greedy selection, about 85% and 15%. The first measured 983.6 and 161.7 µs. These are separate probes and should not be spliced into a timing record. Both parts individually exceed the 129.25 µs planning budget. Even an instantaneous body leaves too much time in this head. Eliminating the head alone could give only about 1.18× on the second profile.

For a fraction f of the original time improved by k, the best possible total ratio without new overhead is `1 / (1−f+f/k)`. A 20× local kernel needs at least 94.74% coverage to reach a 10× total. A 10× local kernel cannot reach the target if any positive overhead remains outside it. Calculate with measured elapsed fractions. Do not multiply speedups from isolated experiments.

A related traffic check for TT03, assuming one logical pass per decision, counts 3,359,232 B of Q4 blocks plus 746,496 B of separate layer scales, 4,340,736 B of head codes plus 542,592 B of head scales. That is 8,989,056 B before cache, KV and remaining work. At 7,737 tokens/s this represents about 69.55 GB/s of logical reads. Cache reuse can satisfy part of that traffic. This is an accounting model, not a measurement of DRAM bandwidth. Measure physical traffic or explicitly keep this label.

Use `break_even_tokens = extra_setup_time / (old_time_per_token − new_time_per_token)` for a positive per-token saving. The recorded TT03 setup includes a second decoder and repacking. It is not a clean extra setup differential. Measure separate processes before using this formula for deployment.

## 8. Perfect proposals as a decision test

The kit also implements causal multi-position verification in Rust. It supplies correct future proposals offline solely to determine the cost of checking them. Within a layer the batch shares Q4 block expansion across up to four positions, while attention sees only its causal prefix. Each position still has its own full unique vocabulary projection and greedy decision. The test covers three prefixes at their original depth and again after 24 additional committed tokens. Three alternating repeats per case and depth give 18 comparisons per length. All positions matched final hidden-state bits and greedy IDs. A deliberately wrong middle proposal was discarded and the corrected pending input replayed successfully.

| Proposed m | Scored m+1 | Serial ms per round | Verification ms | Free perfect speedup | Time left at 10×, ms |
|---:|---:|---:|---:|---:|---:|
| 4 | 5 | 5.986 | 3.785 | 1.582× | −3.186 |
| 8 | 9 | 9.857 | 5.792 | 1.702× | −4.806 |
| 16 | 17 | 19.425 | 10.513 | 1.848× | −8.571 |
| 32 | 33 | 40.090 | 22.975 | 1.745× | −18.966 |

A round begins with one pending token. The model checks m proposals and produces a bonus decision. If A match up to the first disagreement, a full round commits A+1, respecting termination and remaining space. Keep the replacement pending. Drop every invalid KV entry before the next round. If every proposal is accepted, the bonus is pending. Do not feed any committed token twice.

    C = 1 + Σᵢ P(A≥i)       before end and length limits
    effective_rate = Σ committed / Σ(draft + verify + rejection + bookkeeping)
    budget_for_draft_and_overhead = C/(10 B) − V
    free_perfect_ratio = serial_time_for_(m+1) / V

B is the specified baseline tokens/s. C is expected committed progress per round. V is in seconds for the budget formula. The table uses its own matched serial times. For product planning, even 17 correct decisions at 7,737 tokens/s allow only 2.197 ms all-in. The measured verifier took about 10.5 ms, so it would need to become roughly 4.8× faster before even a free perfect draft could meet that particular budget.

The verification timer excludes offline trace construction, matched prefill and the separate rejection check. It includes batch preparation inside the scorer, Q4 work, causal state and scoring. The candidate sequence is known to the benchmark. The result is an optimistic bound for the tested implementation and lengths, with measurement noise. It is neither a deployment result nor a bound on future architectures. This panel allocates temporaries, leaves the head serial across positions and has not been tuned for each CPU.

**Decision.** Stop training plans that depend on this verifier providing 10× by itself. Next try sharing the output head across positions, reusing scratch and preserving the same correctness test. If no feasible setting leaves a positive budget, spend the next session on execution and representation. A smaller real gain can still be useful. Do not infer speed from prompt ingestion with only one final scored position.

## 9. TT04 • Test the influence of a channel before predicting it

**Primary hypothesis.** A useful map predicts which computations would change the downstream answer. The largest intermediate product can be unimportant when its down-projection column is small or its effect is cancelled. The snapshot experiments taught the same lesson about the value of a correct guess.

### 9.1 First experiment, no model changes

Start with layers 0 and 5. Then test a previously unseen middle layer only after the selection rule is frozen. Use the same two endpoint layers for development, six calibration prompts and the three TT03 evaluation prompts for smoke testing. Add wholly new, disjoint prompts before promotion. The following thresholds are proposed research decisions. They are not historical project requirements.

1. Extend the adapter to record the normalized input x, products z, residual stream before the FFN, dense FFN update `y=Dz` and final decision margin. Keep short sums or bounded temporary buffers. Here D denotes the actual dequantized down matrix, shape 288×768.
2. For each channel compute the local importance proxy `aᵢ=zᵢ² ||D[:,i]||²`. Use the exact scale and signed code for each block. An exact single-channel omission changes the update by that squared norm in real arithmetic. For joint omissions there are cross terms. Always measure the actual output after down projection.
3. Group 32 adjacent channels as a physical unit so one block of each down row is addressable. For group b, compute `v_b=D[:,b]z_b`. The ignored output is `Σ_{b omitted}v_b`. The squared error contains both individual energies and pairwise inner products. Use this exact formula when judging an ordering. Never assume orthogonality.
4. Compare static training-average influence, current product magnitude, the new influence proxy, a perfect-hindsight greedy residual search, and TT03's mapped, signed and PCA predictors. The two true-signal rankings are diagnostics only. A low-cost predictor may use x and information already produced at this layer, never true uncomputed z or future tokens.
5. For a stronger hindsight diagnostic start at residual r=y. Add the block maximizing `2 r·v_b − ||v_b||²` and update r. For the first two choices, enumerate 24 singles and 276 pairs to check greedy quality. Greedy beyond two is a heuristic, not an upper bound. Compare 1, 2, 3 and 6 kept blocks out of 24. Record both the best and the learned choices.
6. Measure `||y−ŷ||/||y||` over the evaluation set, residual-stream error and p95 per-position error with zero denominators counted separately. Replay each single-layer substitution through the rest of the frozen model at identical prefixes. Log maximum logit difference, top-two gap, first changed greedy ID and position. No approximation may silently enter the exact decoder.
7. Check a zero-work control, full 24-block reconstruction and one wrong-address injection. Same full path and order must give identical scores. The wrong address should be caught by a numerical check even when the winning token does not change.

**Provisional stop rule.** If even hindsight with two groups cannot get near the desired quality, stop describing two-block zero-fill as an exact route. More specifically, above 5% aggregate relative down-output error or any greedy mismatch, do not integrate it as a replacement. A zero-mismatch sample is still insufficient for a universal guarantee. Investigate an anchor or use it only as a proposal. If p95 errors dominate, inspect the worst three states instead of adding a broad regression suite.

### 9.2 The more promising alternative • anchor plus two opposite corrections

The image experiments found a compact shared description plus exceptions. Apply that idea **after** the nonlinearity, where the desired output is only 288 numbers. A single short law for every stored row may be unnecessary.

    h = Bx                         shared signed wave features
    y₀ = μ + Ah                    low-cost approximation to the down update
    v̂_b = μ_b + A_b h              predicted contribution of group b
    ŷ = y₀ + Σ_{b selected}(v_b − v̂_b)

Require `μ = Σ μ_b` and `A = Σ A_b` if the group corrections are meant to reconstruct the same anchor. Otherwise define the residual model explicitly and verify the all-groups limit. Subtracting the predicted contribution prevents paying for it twice. Fit anchors on calibration inputs only. Do not materialize 24 full predictions every step. Store a small shared anchor and low-rank corrections, and charge their access.

For two groups carried at opposite angles, fit `(v_b+v_c)/2` in the even basis and `(v_b−v_c)/2` in the odd basis. Evaluate shared components once and recover group contributions by additions and subtractions. The best partners minimize residual downstream cost on calibration data. Preserve the physical identities of all outputs. This is a new mathematical use of the opposite dots. It must beat a matched flat, sign-only and learned alternative before receiving credit.

**Make it executable.** Project x into 8 or 16 features first. Learn a cheap 24-score router for estimated improvement per measured microsecond. Pay for the router, gather/scatter, coefficients and real fallback. Compare a single shared column order, one order per input tile and the per-wave addresses from TT03. The per-wave version is accurate enough to be a diagnostic but its irregular accesses are expensive. Use contiguous byte phases or a pre-expanded bank when faster. Fuse the router with the normalization read when legal.

A first budget for 16 features, a 288-output anchor and 24 groups is `16×288 + 16×24 = 4,992` mixing products before the bank and any correction. An original FFN has `3×768×288 = 663,552` weight products per position. Two groups already require 55,296 products when evaluated conventionally, leaving only about 6,067 further products after the 4,992 to fit a tenfold arithmetic reduction. One 32-channel group is more realistic for that arithmetic budget. Multiplications are a screen, not elapsed time. Quantized products have different cost from scalar floating-point operations. The FFN is only part of the model.

### 9.3 Use the inverse problem to place the weights

A second mapping study should alternate three small, auditable steps on the calibration split.

- Fit even/odd amplitudes for fixed wave addresses, optimizing response error. Keep a direct solution for the unconstrained controls.
- For one feature, hold all others fixed. Calculate the residual correlation of each available input coordinate with the output error projected onto that feature's mixing vector. Use these correlations as the direction to align with the triangle. At equal coordinate norms and negligible correlation this is a useful assignment. With correlated inputs, evaluate the full loss and reject a worsening update.
- Recompute the best opposite partners in small compatible neighborhoods. Keep the previous map if the candidate costs more bytes or time than it saves. Run at most two passes before testing a separate validation set.

The compact objective is to minimize **measured complete time subject to an output contract**. Use calibration loss to generate candidates, then measure latency and accuracy separately. Do not optimize a weighted score on the final evaluation set. An optimizer that learns a different address for every weight has encoded the original problem in its map.

## 10. Exact route • certify a winner before omitting a score

If the original model must retain final authority, a useful approximation can order work even when it cannot replace a matrix. This route initially covers greedy selection only. It is a separate candidate from the FFN approximation.

### 10.1 First prove that a tight enough bound exists

Given a head row w and hidden state x, approximate w with an accessible anchor u and set r=w−u. In real arithmetic, `w·x ≤ u·x + ||r||₂ ||x||₂`. Sharing the anchor among a cluster amortizes its cost. A tighter bound may sum blockwise norms for each uncomputed region. A learned shortlist is a way to find a good incumbent, never sufficient proof to discard another token.

For the TT03 Q8 head, use the actual quantized x, including each block's original activation scale. Score a candidate exactly to obtain incumbent M. For a remaining block with integer codes a and b and signed scale product d, the magnitude of its contribution is bounded by `|d| sqrt(Σa² × Σb²)`. Precompute the weight norms or safe ceilings. Compute input norms once. Stop reading further blocks only if a conservative upper bound on the entire remaining score cannot win.

- An exact native floating-point bound must enclose the target's rounding, scaling and reduction order. In the first implementation reproduce each native scale product, round the absolute dot bound outward, then propagate an outward upper limit through each remaining add in native order. Validate with an independent wider reference. For ties prefer smaller original ID. Use the strict test `upper < M` initially. On a nonfinite value, unsafe interval, unsupported sampler, missing bound or uncertain tie, perform the complete native calculation.
- Evaluate blocks in native order unless an independent proof covers reassociation. Computing an out-of-order bound and then replaying surviving rows in native order is valid when both costs are charged.
- Record the number of eliminated full rows, omitted bytes, surviving dot products, bound cost, ordering cost and complete head timing. If bounds save few reads on the actual states, stop. A screen that reads all row metadata can cost more than the current AVX2 loop.
- Keep the baseline eight-row SIMD panel and a flat norm-bound control. Compare a frustum-derived incumbent order to previous-token reuse and a frequency shortlist. If all have the same pruning utility, retain the cheapest.
- If a position is unresolved, score it fully. Never replace uncertainty with a confidence threshold in the exact path. Full-score auditing belongs outside final performance timing, while all required fallbacks remain inside.

A powerful early rejection test uses the true winning score as a free incumbent offline. If even this unfair advantage fails to exclude enough rows to cover metadata access, stop before implementing a learned incumbent predictor. The original model's high-dimensional residual makes loose bounds a real risk.

### 10.2 Exact live reuse across positions

The next exact implementation priority after compatibility is a **joint output panel for several scored positions**. The current verifier shares body work but re-reads the entire output panel per position. For batches of four, read a 32-byte weight fragment once, update four independent integer accumulators, and preserve each position's nine-scale reduction order. Test that every position's score matches the scalar-in-position panel. Hoist scratch allocations and write the per-position greedy winners without materializing a full restored vocabulary unless the sampler requires it.

Retest m=16 first at both depths. Only extend to 8 and 32 if it improves. Measure V, head-only share, memory and timing with one deliberately forced mismatch. Recompute the budget at the actual product B and at the internal serial B. The fastest verifier on its own may still be too expensive. A proposed practical gate is a positive draft budget with at least 20% margin against variability. The 20% is a project planning choice.

### 10.3 How a field proposer could earn its place

When verification is affordable, compare a causal suffix-copy lookup, a small flat learned head, a frustum learned head, and a router. Use the same committed history, feature availability and candidate budget. The field's input may include a model state already computed at the previous verified boundary. Charge a new forward pass if one is needed. Any multi-step proposer must consume its own previous guesses until verified. Track survival by depth, stop at the first disagreement, and measure complete rounds. A high next-token hit rate alone is insufficient.

Greedy verification requires equality to the chosen target implementation. A later sampled version requires an actual distribution-preserving acceptance and correction algorithm, consistent tokenizer, complete transformed probabilities, sampler state and rollback. Identical seeded traces and equality in distribution are different contracts. Retain the unmodified sampler by default.

## 11. The longer-range 10× route

Three outcomes would change the project materially.

1. **A naturally shared operator.** Many live projections have identical or cheaply related coordinates, block signs or anchor contributions and share one activation. KUTRC06 shows the underlying pattern can occur. Measure it on the actual inference tensors. Keep separate scale functions. It is the only one of these outcomes that can give direct structural reuse without approximation or drafting.
2. **A cheap verifier with long accepted runs.** The model checks many positions per sweep. All scoring, drafting, repair, cache and latency costs fit the measured budget. Current TT03 fails the required 10× screen. A large, bandwidth-limited model might behave differently. It needs its own measurement.
3. **A model trained to use inexpensive fields.** If a faithful retrofit has little room, train only a small test operator first, using features and legal maps that are cheap by construction. This changes the model. It cannot be counted as an exact acceleration of a frozen GGUF. Treat it as a separate research objective requiring a quality decision before significant training.

### Field-native student design if authorized later

Use several local banks with fixed coordinate order, a cheap permutation between stages, and a low-dimensional anchor plus sparse corrections. A single 16-wave matrix has rank at most 16. Stacking linear layers through a narrow bank cannot restore lost rank on its own. Use residual identity paths, independent local groups and nonlinear mixing where capacity is needed. Train on the response of the teacher and its next-token distribution, with a deployment penalty for bytes, gathers and products. Test one block before an entire network.

An attractive new experiment is to **train perturbations around a known gradient law**. Fix a shared table of base slopes and offsets. Permit a small set of amplitude updates, periodic exceptions and a few learned bends per group. A bend changes every later coefficient along the arc but adds only one suffix-moment product. Learn the slope-change positions using calibration only. Prune to 0, 2 or 4 bends per arc. Charge the selected positions, signed amplitudes and fallback. Compare against a spline with no angular interpretation and an equally sized ordinary student. Never describe a learned one-dimensional spline as evidence for exclusive physical geometry.

If full-model 10× remains the goal, design the block **and** the vocabulary computation to fit the same measured time budget. A fast student still needs enough predictive quality to matter. A smaller model that answers a simpler task cannot win this benchmark.

### Scale ladder

| Model | What to do | What would stop transfer |
|---|---|---|
| TinyStories 15M Q4_0 | Develop kernels, prove the fixed-v1 contract and reproduce the three cases. | Treat as a lab fixture. Repeated rows and short context make it unusually favorable. |
| SmolLM2 135M Instruct Q4_K_M | Read the actual tensor inventory, run the native control, then port one high-cost type. | 49,141 unique out of 49,152 candidate embedding rows. A packed-plus-map estimate was 30,172,596 B vs 30,081,024 B. Disable that reuse by default. |
| Independent 0.5–1B instruct model fitting the machine | Freeze a fresh checkpoint and exact runtime after the 135M result. Separate code, prose, QA and copying. | Stop if paging, unsupported layout or changed quality dominates. Do not assume a model-size speed curve. |

The old 135M Q4_0 gate window came from a separate quantization. Its stride and scale rules cannot be substituted for the Q4_K_M model. Confirm whether an absent explicit head uses tied embeddings in the selected runtime. TT03 enforces the TinyStories file hash and cannot be pointed at arbitrary GGUF files.

## 12. Implementation order and promotion rules

| Order | Deliverable and owner-facing decision | Minimum evidence to proceed |
|---|---|---|
| 0. TT03 freeze | Keep the kit and the original decoder as separate checkpoints. | Source hashes, saved IDs, raw time rows and the recorded boy divergence. |
| 1. Native agreement | TT04A should expose a same-runtime reference that can compare both alternatives on identical prefix IDs, including the near tie. | First divergence isolated or comparison moved entirely inside one unchanged reference runtime. No matching-output claim while unresolved. |
| 2. Downstream diagnostic | TT04B measures group contributions after down projection on layers 0 and 5. | Report actual errors at 1/2/3/6 groups, weighted and unweighted controls, greedy ID changes and cost limits. |
| 3. Shared anchor | TT04C attempts a single compact anchor plus the best corrections. | Beat the strongest simpler control at equal paid bytes or time on disjoint prompts. Otherwise stop that mapping. |
| 4. Exact head | TT04D tests perfect-incumbent pruning and joint four-position output panels. | Prove exact scores for evaluated rows, exact winning IDs and a measured complete-path gain. |
| 5. Transfer | TT05 records the 135M native baseline and profiles the top two runtime costs. | One real model outside TinyStories, actual memory and native IDs. Re-evaluate both compressed access and speculative ceilings. |
| 6. Promote | Integrate only the surviving techniques and repeat the full comparison. | Same-target contract or separate changed-model quality report. A directly measured 10× is the only 10× success. |

The order avoids broad sweeps. One named hypothesis and one falsifying control per patch are enough to screen. Three repetitions are for development. Do not rerun the entire historical corpus. Repeat a promising change with five balanced pairs in a fresh process. A suggested engineering promotion threshold is at least 5% median complete-path gain on both launches, with the observed spread and no systematic workload regression. Small uncertain gains stay experimental.

### Evidence required for any headline

- Freeze the checkpoint, tokenizer, runtime, execution threads, hardware power state, context depth, cache policy, sampling configuration, prompts, generation length, EOS, stop handling and time boundaries. Preserve the stock no-tweak product test alongside a separately controlled comparison. Use the fastest stable applicable comparison. Declare which baseline supplies B.
- Keep a fresh holdout by document or task family. The nine development starts are now spent. For a larger model a starting suite is eight unseen prose, eight code and eight instruction/reasoning prompts with short and longer prefixes, plus four copy-heavy prompts reported separately. TinyStories cannot represent the larger workload.
- Run one active user. Report committed count divided by complete decode time, including proposal, checking, rollback, cache maintenance, sampling, routing and incomplete rounds. Separately record request-to-last-token rate, time to first token, p95 inter-token gap, prompt rate, cold startup, packing time, peak resident memory and swap. An API timer and an in-process timer must retain their labels.
- For exact greedy mode require identical IDs and stop conditions on every trial. Preserve native score bits wherever the patch claims bit equality. If only response bytes are available, report only that evidence. For an approximate student use the original tentative thresholds of at most 1% relative perplexity increase and one percentage point decline per adequately powered task. Include generated code that actually runs. Treat small tests as inconclusive.
- Compute aggregate ratio from total committed tokens divided by total time in each arm. Report median paired prompt ratio and variability. Require both aggregate and median ≥10×, repeat at a fresh launch, and restrict the claim to tested models and conditions. Do not combine unrelated gains, credit simultaneous users or include oracle tokens. A 10× burst is insufficient if the rest of the turn is slow.
- For a frustum-specific claim also beat the analytic ramp twin where distinct, shuffled order, sign-only and learned linear controls under matched resource budgets. When the twin is mathematically identical, explicitly credit the common operator. An equivalent implementation can be useful without proving unique geometry.

### Storage and reproducibility

Keep the source GGUF unchanged. Use a bounded sidecar containing a format version, source hash, tensor name, dimensions, block format, scale rule, fixed recipe version, legal phase list, map or zero markers, quantized amplitudes, calibration split hash, fallback descriptors and integrity check. Charge alignment and lookup tables. Require random access to each chosen tile without walking earlier tokens or decompressing a long stream. On an unsupported digest or shape refuse the candidate and select native execution in an integrated runner. The research harness intentionally stops on a mismatch. Never import model weights or private prompt histories into source control.

For each candidate record two different ledgers. The **storage ledger** covers every byte needed for decoding. The **execution ledger** covers hot state, setup, memory traffic, operations, indexing, routing, synchronization, runtime buffers and exceptions. A small sidecar added to a still-resident GGUF can increase RAM. A private lookup table baked into the program is still model data.

## 13. Run the experiments

The kit is already staged at `$HOME/Documents/ChatGPT/K8DNZ/TT03` on the Intel Mac. A portable copy is in `tensortot_TT03.zip`. The Rust tools use the local model and standard library, with no new Cargo packages. No source GGUFs, executables, private prompts or dependency trees are included. The four partitions use macOS dispatch. The machine must be Intel x86-64 with AVX2. A partition count is not a guarantee that four cores ran throughout.

**Review the existing data in seconds.** No inference is performed.

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TT03" &&
bash review.sh
```

**Repeat the exact decode comparison.** This is the first live command to run.

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TT03" &&
bash run.sh decode
```

**Repeat only the field experiment** when changing the coordinate law.

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TT03" &&
bash run.sh field
```

**Repeat the perfect-proposal check** when the verifier changes.

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TT03" &&
bash run.sh verify
```

**Repeat the separate stock comparison** with Ollama already running and the original local `tensortot-stock:latest` installed.

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TT03" &&
bash stock.sh
```

This uses only the local API, curl and jq. The model is checked against the original GGUF digest in its model definition. No pulls, model replacements or persistent option changes are performed. The three prompts and temperature are comparison settings. They do not reproduce the original out-of-box generation.

**Optional 135M native control.** The wrapper uses the locally bundled standalone server, offline on a temporary private Unix socket. The one-repeat control is a smoke test for stock versus n-gram lookup on the installed server. It does not use the Ollama API or TT03. During this session the bundled server could not bind that socket. No number has been inferred from this failure. No public listener or altered Ollama service is needed.

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TT03" &&
bash control.sh smol
```

If this fails, preserve the short failure description. Check the current server's socket support, local execution permissions and version. A second route is an in-process native adapter compiled against matching headers and library binaries in an independent checkout. Do not guess a C ABI or change system protections. The previous TT01 native verification adapter lives under `$HOME/Desktop/tensortot/native/tt01/verify.cpp`. The vendor checkout was empty during inspection. The TT03 panel was implemented in Rust to obtain a direct measurement without that dependency.

All live runners print a fresh temporary output folder. They leave the bundled `results` records intact. A normal rerun should preserve identities and may vary in speed. Record a short failure and stop that arm on a hash mismatch, invalid input, nonfinite score or incorrect output. The review script reads bundled results only.

## 14. File map and provenance

| File in TT03 | Responsibility |
|---|---|
| `run.sh`, `stock.sh`, `review.sh`, `control.sh` | Offline Rust runner, separate loopback product screen, saved results summary, optional native comparison |
| `baseline/model.rs` and `baseline/projection.rs` | Original TT02 decoder and Q8 projection included in the benchmark. `baseline/lab.rs` is the original driver retained for reference only. |
| `baseline/*.ids` and `ids.sha256` | Three frozen greedy responses. The timed loop generates new IDs and compares them afterward. |
| `src/gguf.rs`, `src/blocks.rs` | Bounded GGUF reader and quantized block helpers |
| `src/shared.rs` | Prompt IDs, four disjoint output partitions and synchronous dispatch |
| `src/main.rs` | Rotated exact comparison, response render, spot check of the near tie, independent phase profiling |
| `src/fused.rs`, `src/packed.rs` | Grouped projections, calibration tap and transposed Q8 panels |
| `src/vision.rs`, `src/paths.rs` | Fixed-v1 observer, legality and parity checks, phase twin and suffix-ramp proof |
| `src/fit.rs` | Numerical comparison adapter, calibration, matching, repair and routing diagnostics. No approximate generation. |
| `src/access.rs` | Integer phase, table, address, byte and expanded access kernels |
| `src/panel.rs`, `src/verify.rs` | Causal multi-position scoring, full vocabulary decision, greedy matching and rewind test |
| `results/initial/decode.tsv`, `results/decode.tsv` | Two launches of the three-way Rust comparison. Times in ns. |
| `results/stock.jsonl`, `results/stock2.jsonl` | Two Ollama API launches. Replicate zero is warmup. Response hashes and stopping reasons included. |
| `results/field.tsv`, `results/routing.tsv` | Per-layer vector errors and energy captured at three capacities. Exact same tables on the final rerun. |
| `results/access-final.tsv` | Final six-arm measurement with SIMD expanded comparison. Earlier `access.tsv` used a different expanded implementation. Never pool them. |
| `results/verify.tsv` | All 72 matched timing rows. Depth is the number of input tokens already cached. |
| `results/build*.txt`, `results/initial/build.txt` | Per-stage snapshots of source digests. Expect the field and driver hashes to evolve across the development builds. The final field build manifest covers the distributed Rust sources. |

The TT02 baseline sources were byte-identical between launches. Rust formatting changed the TT03 source hashes and new diagnostic modules changed the driver. Treat the runs as development replications of the same methods, not two timings of a single binary. Rust 1.96.1, edition 2021, optimization level 3, native CPU and overflow checks enabled. CPU power conditions were uncontrolled. The local bundled native helper reported commit `3ea58b123`. A local digest is the deciding input identity.

| Model | Bytes | SHA-256 |
|---|---:|---|
| `stories15M-q4_0.gguf` | 19,077,344 | `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04` |
| `SmolLM2-135M-Instruct-Q4_K_M.gguf` | 105,454,432 | `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` |

### Integration without disturbing the working projects

Keep this standalone package for reproduction. For an eventual integration into the independent tensortot repository, place it in `experiments/TT03` with its relative paths intact. Keep the original TT02 reference files read-only. Add a single script entry for each mode. Preserve the checksums and historical results separately from fresh runs. Do not commit generated model weights, executable binaries, caches, calibration dumps or prompt histories. The K8DNZ codebase is a read-only reference. Do not switch its checkout or restart archive, ApexTrace or timemap work. Any future K8DNZ change belongs on `vision/fixed-frustum-v1` with its own scope.

## 15. Evidence reviewed and limits

The review covered the current build plan in saved files, the local Desktop plan and the project evidence. The two local v1 plan copies have SHA-256 `857fbc47b0946666790454daa369d4187339859e984cbaa0d874fdf57ae8fad6`. Use the source tree for behavior and dated records for what was measured.

- **Vision** — the reference image `VISUAL.jpeg`, `UPDATED_BUILDPLAN.MD` sections 01, 04–08 and 12, the live `crates/k8dnz-core/src/vision` implementation and the independent tensortot observer. The historical README's branch narrative is not proof of the active checkout. The K8DNZ working tree was left alone.
- **Earlier project context** — archived `BLUEPRINT.MD`, `NOTES.MD`, `NOTES2.MD`, `TODO2.MD` and historic README from the local Astra context, plus the current Desktop notes and codebundle. Used to separate the original mechanism from later hypotheses about seeds and representations.
- **Compression** — `NOTES3.MD` around lines 88,704–88,740 for REF22/23, 89,602–89,618 for AGFC, 103,511–103,555 for the historical leaders, 103,613 onward for KGG, and 104,274 onward for column effects. Cross-checked the HCGF axis, shape, periodic and residual implementation, seed/snapshot report, tensor handoff sections 5–14 and local KUTRC records. Distinct fixture contracts stay separate.
- **Inference** — `NOTES4.MD`, earlier plan sections 3–14, TT01 docs and evidence, adapter source, pilot timings, scripts, native verifier, TT02 runner, model, packed head, case IDs, user's pasted runs and newly executed TT03 records. The TT03 calibration starts are “The sun was hot”, “A man had a small”, “It was time to go”, “My friend and I”, “There was a big red” and “The cat was very”.
- **Coverage** — project-wide inventory and targeted source review, including the live K8DNZ bundle listing 735 files. There was no line-by-line audit of every historical file or every duplicate archive and no attempt to re-run every prior compression experiment. All new numbers are scoped to the included evidence. A larger independent model and user-facing latency remain open.

### Primary technical references

[Ollama generate endpoint](https://docs.ollama.com/api/generate) describes the product API. [Leviathan, Kalman and Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html) provides the target-verification framework. [ASVD](https://arxiv.org/abs/2312.05821) and [SVD-LLM](https://arxiv.org/abs/2403.07378) motivate activation-aware and low-rank comparisons. The small power-iteration and ridge controls here are independent implementations of simpler methods. No published performance number has been transferred to this Mac.

## 16. Copy-ready next-session instructions

> Continue tensortot from the separate TT03 kit. Preserve K8DNZ, TT01, TT02, TT03 and both GGUFs. Read this plan and run only `bash review.sh` first. Maintain integer fixed-v1 dynamics and the legal landing contract. Keep all floating-point work inside comparison adapters. Use Rust and short, comment-free Bash commands. Never use Python.
>
> Start TT04A with the second decision after the boy prompt. Compare common prefix IDs, BOS, the pending token, logits and the original sampler. Preserve the discrepancy if native internals are unavailable. In parallel conceptually, TT04B is independent of that external check. On the frozen Rust decoder measure the actual effect of omitting 32-channel groups **after** the down matrix. Start with two groups and a perfect-hindsight comparison, then test the activation-aligned frustum, signed, static and PCA controls. Freeze the development rule before a new prompt or layer.
>
> Keep the live target original. A learned approximation may guide a certified shortcut or a verified proposal. Never count a teacher answer, unverified draft, hidden-state comparison or synthetic projection as committed output. Stop a path that cannot fit its measured time budget. Keep the first report to a short table with candidate, paid bytes, error, latency, ID agreement, decision and next action. The ultimate criterion remains at least 10× committed output on one active request against a matched stock baseline.
