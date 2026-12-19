# tensortot | Building a faster local language model with paired weight fields

**Research and implementation plan · 18 December 2026 · Rust · Intel macOS first**

**Target** — At least **10× as many committed output tokens per second** for one interactive user on the same computer, with the original model controlling what gets emitted. The strongest result so far is a faster *designed matrix operation*. An end-to-end speedup has yet to be measured.

## 1. The decision

Keep Rust. Build **tensortot** as an independent project. Keep the GGUF immutable and use a pinned, standalone build of llama.cpp as the reference and verifier. Leave Ollama and the K8DNZ repository alone.

My recommendation is to **teach a small draft model to work in the frustum’s coordinates**. Let it propose several likely next tokens. Have the existing model check the whole proposal in one batch. Only verified tokens reach the user. First measure whether verification is cheap enough on this Mac. In parallel, there is a small, exact optimization we can try on TinyStories by evaluating each distinct vocabulary row once.

The reason for this choice came from three experiments on this computer.

| What I tested | What happened | Engineering decision |
|---|---|---|
| A 768 × 128 matrix deliberately built out of 16 frustum waves | All 768 results matched. Direct evaluation took 3.156 µs at the median, versus 40.975 µs for dense signed 64-bit Rust. Median paired ratio **12.95×**. | A model constrained to share waves can be much cheaper to execute in this example. |
| The same operator with a simple shared bank of precomputed waves | 3.335 µs at the median. Evaluating just the slope changes bought **1.05×** over this stronger control. | Most of the advantage came from sharing the projections. Keep this control in every experiment. |
| The wave fit on ordinary TinyStories gate weights | On 1,024 confirmation codes, 901 needed corrections. Shuffling the coordinates actually lowered total absolute error from 2,798 to 2,786. | Stop this exact retrofitting method. Do not expand its frequency search. |
| Identical output rows in TinyStories | 15,072 distinct rows serve 32,000 scores. An integer Rust projection with expansion measured **2.12×** against the same kernel without reuse. | Test a reversible integration using the engine’s own optimized multiplication. |
| Transfer to SmolLM2 | Only 11 repeated rows among 49,152 in the possible tied output matrix. A two-byte map would cost more than it saves. | Disable this optimization there. No universal deduplication assumption. |

The timing results use synthetic integer inputs. The first two rows also use **synthetic weights**. The last two weight inventories use the actual frozen GGUF files. Neither timing compares to optimized llama.cpp inference. No language generation or quality improvement is implied.

### Reading order

- To run the lab or begin development, use sections 2 and 7.
- For the mathematical mechanism and the evidence, read sections 3–6.
- For the 10× decision, use sections 8–11.
- For integration, evaluation and handoff, use sections 12–15.

## 2. Start in an independent folder

The companion archive `tensortot_Starter.zip` contains one folder named `tensortot`. It includes this guide, all Rust sources, short Bash scripts and the measured results. No weights, executables, build caches, model prompts from your history or K8DNZ source tree are bundled.

The example destination is `$HOME/Desktop/tensortot`, a sibling of K8DNZ. It is a proposed location. Change the first directory if desired. Save the ZIP in Downloads and use the following once. The existence check protects an existing project.

```bash
cd "$HOME/Desktop" &&
test ! -e tensortot &&
unzip -q "$HOME/Downloads/tensortot_Starter.zip" &&
cd tensortot &&
shasum -a 256 -q -c SHA256SUMS &&
cargo run --quiet --release --offline --locked
```

If a browser has unpacked it already, open the extracted `tensortot` folder and run the Cargo command there. The lab has zero external Rust dependencies. The model-free command checks the original timing fixture and the designed operator. The signed fixed-point files were tested with Rust 1.96.1 on x86_64 macOS. Use a recent stable Rust toolchain with Cargo. No model runtime is required for these checks.

```bash
cd "$HOME/Desktop/tensortot" &&
bash run.sh &&
bash time-field.sh &&
bash time-head.sh
```

- `run.sh` checks the SHA-256 identities before opening either GGUF. It reads the optional Q4_0 window from the K8DNZ corpus if still available. A missing window skips only that last line. To supply custom locations, pass the two GGUF paths followed by the optional window as positional arguments.
- `time-field.sh` uses the bounded synthetic operator and no GGUF. `time-head.sh` accepts the TinyStories path as its optional argument. Exact times will vary. Neither script installs software.
- The pre-recorded lines are in `evidence/pilot.txt`, `evidence/field.txt` and `evidence/head.txt`. Compare integers and counts before comparing timing. There is no need to retime a working operator on every change.

| File in the new folder | Current responsibility |
|---|---|
| `src/vision.rs` | Fixed reference recipe, integer orbit, independent folded triangle check, landing, ordered RGB and numerical pair |
| `src/field.rs` | Compile 16 waves once, then apply a designed matrix via shared projections and suffix moments |
| `src/gguf.rs` | Bounded, little-endian GGUF v3 directory reader for the two development files |
| `src/blocks.rs` | Q4_0 unpacking, signed mask lookup, exact half-scale reference, Q8_0 dot product |
| `src/fit.rs` | Frozen paired fitting rule, ordinary controls, coordinate permutation, correction costs |
| `src/head.rs` | Packed rows, stable row IDs, expansion and timing for the TinyStories head |
| `src/main.rs` | Model inventory, focused comparisons and CLI |
| `baseline.sh` and `request.sh` | Stock engine and local HTTP screens once llama.cpp is installed |
| `AGENTS.md` | Project boundaries, integer rules and the preference for small checks and concise logs |

The reader deliberately caps files at 160 MiB and supports storage geometry for F32, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K. It reads the development file into memory. Numerical evaluation covers only Q4_0 and Q8_0. Do not use this analysis reader as the production model loader. Delegate production parsing, mapping and tensor ownership to the engine.

## 3. What carries over from K8DNZ

The most useful question is **which part of a calculation can be performed once and then reused by many outputs?** A small description of the bytes only helps generation when the work to use it is also small.

| Historical evidence from your notes | Transfer to inference |
|---|---|
| HCGF gradient, 16,384 → 90 bytes. KPR1 gradient, 16,384 → 37 bytes, on a separate fixture and format. | A compact mathematical rule can replace many samples when that rule truly generated the data. Compile the rule into a dot product. |
| Polynomial fixture, 1,024 → 33 bytes. Shuffled polynomial, 1,024 → 943. | Test coordinate order explicitly. Charge every learned permutation and the activation gather it requires. |
| TinyStories KGG04, 19,077,344 → 6,743,347 bytes. SmolLM2 KGG07, 105,454,432 → 94,807,523. | Different models offer radically different opportunities. Measure the workload actually read at each generated token. |
| KUTRC04 Q4_1/Q5_1 windows, 980,064 → 858,134 bytes. | Quantizer scale, origin and physical packing matter. Never treat raw nibbles as signed numerical weights. |
| KUTRC06 Q1_0 pair, 524,160 → 261,819 bytes combined. The 94.0713% number was conditional on an anchor. | A shared sign pattern permits one projection only when both outputs use the same input vector at the same positions. Keep separate amplitudes. |
| Related files helped in KUTRC05/07. Unrelated gate/up controls lost. | Different quantizations of one checkpoint usually do not coexist during inference. Same shape alone is weak evidence. |
| Earlier physical-frustum JPEG context controls failed to win. | Compare every wave method to the same computation with the frustum-specific part removed. |

A *spatial gradient* here is a regular change between neighboring coefficients. A *training gradient* is a derivative of a loss. The historical compression records concern the former. In ordinary inference the weights are stable, the activations change, and the key/value cache grows. That is why reusable input projections, memory traffic and batched verification matter.

### One subtle but important difference

The old TinyStories embedding and output were closely related. An embedding lookup reads one selected row near the start of inference. The output projection applies many rows to a different vector near the end. Sharing their stored bytes cannot usually share their live dot products. Repeated **output rows within one projection**, on the other hand, receive precisely the same vector. That is the reuse we measured.

## 4. From a stationary frustum to an executable matrix

### 4.1 Preserve the vision

The original features are equal-circumference A, B and C, a stationary frustum, free orbits at different speeds, simultaneous inward contact, opposite lockstep motion, a moving color field, and ordered emission at a valid upper landing. The exact speed, pitch, radii, starting phase, triangle basis, and assignment of columns to climb steps are modeling decisions.

For the fixed-v1 reference choose `Q = 2^32`, `H = Q/2` and `U = Q/256`. Store angular quantities as wrapping unsigned 32-bit turns. The reference radii are 128 and 256, with full height 640. A starts at H, C at zero. Advance by +5U and −7U. Equality at ticks 32 and 96 fails the contact test. Tick 128 reaches the inward endpoints (0,H). Changing centers puts the same physical points at (H,0) on B. No input is consumed at transfer.

On step `j = 1…128`, use `L = H + 3Uj mod Q` and `C = L + H mod Q`, radius `128+j`, height `5j`. Time is `128+j`. At tick 256 the ordered angles are (0,H). The start and final samples are unambiguous. A limit of 255 ticks or a step of `3U+1` emits no result for that attempt.

The reference in the kit is a separate fixed-recipe arithmetic observer. It reproduces the first landing and RGB pair. The complete simulator and visualization remain in K8DNZ. The time-dependent display color is separate from a numerical weight. Use a fixed relative clock for each weight tile. A repeated model evaluation must never acquire different parameters because a wall clock advanced.

### 4.2 Put a weight at a position

For an output pair `p` and a 128-column tile `g`, climb position `j` consumes `x[128g+j−1]`. Dot A maps to row `2p` and C to row `2p+1`. The tensor name, layer, pair and tile select a band of coefficients. Half a turn selects the opposite output. A row result is an intermediate number. A token only exists after the remaining layers, vocabulary projection and sampler.

A 288-column matrix takes two full tiles and 32 live columns of a final tile. The last 96 inputs may be zero-padded for the reference only. Time a 32-column tail or native tail rather than charging the real model for 96 unnecessary operations. An odd last row uses a single-row fallback. Apply every block scale to its own 32 inputs. Preserve row identities across attention heads, rotary pairs and the feed-forward gate.

### 4.3 Use the half-turn algebra

```text
height_phase = floor(j × Q / 128) mod Q
phase = (k × L + h × height_phase + v × t + offset) mod Q
q = phase >> 16
T(phase) = 2 × min(q, 65535 − q) − 32767
```

Adding H exchanges the two folded halves, so `T(phase+H) = −T(phase)` exactly. At the opposite dot the phase advances by `kH`. Even angular frequencies retain their sign and odd frequencies reverse it. For shared input x, compute each projection `z_b = Σ_j T_b(j)x_j` once. For each pair of rows combine the even and odd projections separately.

```text
E_p = Σ over even b of amplitude[p,b] × z_b
O_p = Σ over odd  b of amplitude[p,b] × z_b
y[2p] = E_p + O_p
y[2p+1] = E_p − O_p
```

The two-wave fixture uses `h=1`, `v=U`, zero offset, even k=2 amplitude 3 and odd k=1 amplitude −2. With `x[j−1] = (j mod 5)−2`, the measured totals were E=−9,228 and O=−4,096. The emitted numerical pair is **(−13,324, −5,132)**. The first visual pair was `00 A0 FF / FF 5F 00`. All 65,536 ramp values passed the half-turn identity.

A sum and difference can represent any two rows if enough coefficients are allowed. The saving comes from **a small common basis with few coefficients per pair**. A full bank per row removes the main advantage.

### 4.4 Execute a gradient without generating every weight

This is the direct connection to the gradient results. For a sampled wave `b[0…n−1]`, save the initial value, first slope and points where that slope changes. The following identity is exact over integers.

```text
s   = b[1] − b[0]
κ_i = b[i−1] − 2b[i] + b[i+1]         for i = 1…n−2
b[j] = b[0] + s j + Σ_i κ_i max(j−i, 0)

S   = Σ_j x[j]
R_i = Σ_{j>i} (j−i) x[j]
dot(b,x) = b[0] S + s R_0 + Σ_{i with κ_i ≠ 0} κ_i R_i
```

One backward pass builds the shared ramp sums. Start `tail=0` and `ramp=0`. Moving from the last column to the first, store `R_i=ramp`, add `x[i]` to tail, then add tail to ramp. At the end tail is S. The identity follows by summing the slope changes twice and exchanging finite sums. There is no floating-point approximation.

For a simple example use `b=[1,3,5,6]` and `x=[2,1,0,−1]`. The first slope is 2, the only bend is −1 at position 2, S=2, R₀=−2, R₂=−1. The result is `2 + 2(−2) + (−1)(−1) = −1`, equal to `2+3+0−6`. A slope change costs one product regardless of how many later coordinates it influences.

Compile the wave paths offline. The reference checks the legal path. The fast operator uses its compiled projections, without executing 128 idle orbit ticks per pair. Preserve a path/recipe digest and validate it against the observer. Time a literal simulation separately if it is ever required for a demonstration.

## 5. What the first experiments actually measured

### 5.1 A positive control built for this geometry

The designed 768 × 128 matrix uses 384 output pairs, 16 common waves and four signed coefficients per pair. Frequencies are 0–7 with offsets 0 or Q/4, `h=1` and `v=U`. The fixed xorshift32 seed `0x1a2b3c4d` generates coefficient magnitudes 1–63 and signs. Both dots have their own independently sampled dense reference. A compact form stores the same four terms once per pair, with a sign reversal for odd frequencies on C.

| Evaluation | Scalar weight/input or coefficient products | Median per projection |
|---|---:|---:|
| Dense, weights already materialized | 768 × 128 = 98,304 | 40.975 µs |
| Dense wave bank with paired mixing | 16 × 128 + 384 × 4 = 3,584 | 3.335 µs |
| Slope changes with the same mixing | 2 × 16 + 424 + 384 × 4 = 1,992 | 3.156 µs |

All three evaluated the same operator on eight deterministic integer inputs. Six batches covered the six possible orders. Each timed batch executed 128 projections. Dense weights, wave tables and slope changes were prepared outside the timer. Input-dependent work and output vector creation were included. The median of the paired dense/direct ratios was 12.95×, range 12.53–14.32×. Bank/direct gave 1.05×, range 1.04–1.09×. Ratios of separately rounded medians need not match paired ratios.

Each timed projection returns an allocated output vector. The two shared methods also allocate the 16-element intermediate vector. These are one-thread, hot-data, signed i64 Rust microbenchmarks. Stored dense weights alone occupy 786,432 bytes here. A packed Q4_0 matrix of this shape would occupy 55,296 bytes. This comparison favors a structured operator in several ways, including its much smaller working set. There is no claim that the designed matrix can be substituted for a Q4_0 model. The operation count excludes additions, indexing, loads and output handling. The wall time includes them.

The timing profile allows compiler optimization without runtime overflow checks only on the bounded model-free fixture. With `|x|≤127`, `|T|≤32,767`, and four amplitudes of magnitude at most 63, one output is bounded by `128 × 127 × 4 × 63 × 32,767 < 2^37`. Even a conservative sum of 126 bends of magnitude ≤131,068, each times a ramp ≤1,032,256, fits signed 64 bits, including the four amplitudes. The checked release profile remains the default. Re-establish bounds before changing these limits.

**Interpretation.** Every row lies in a space of dimension at most 16. A general 768 × 128 learned matrix can have rank 128. The control deliberately made the hard part easy. Its lesson is to learn how much quality survives this constraint, and to compare against a generic low-rank or structured matrix with the same budget.

### 5.2 The negative control on pretrained weights

The real fit follows the earlier KWFG rule. Decode each original Q4_0 block as 32 signed codes. A physical block has a two-byte half scale and sixteen bytes of codes. Byte j contributes its low nibble at position j and its high nibble at position j+16. Subtract eight from each. Preserve the scale bits, including the sign. The reconstructed weight is `d(q−8)` for unsigned nibble q. [Upstream layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) and [reference dequantizer](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) define the packing.

For adjacent rows a,c, fit `a+c` with even frequencies and `a−c` with odd frequencies. Use offsets zero and Q/4, height multiplier 1, **time multiplier zero** for this historical fit. Eliminate zero, duplicate and opposite basis vectors. At each step choose the unused term with the largest squared-error reduction. Its signed coefficient is `round(2^20 × dot(residual,b) / dot(b,b))`. Round ties away from zero. Try one, two and four terms per bank. Break ties by ascending frequency then offset. Stop on no improvement. Round each term, recombine with the half factor and keep signed corrections. Compare zero, rounded mean, fitted line and the identical fit after both rows read source column `(53j+17) mod 128`.

| Input, first 128 columns | Codes | Best simple L1 | Four-term bank L1 | Permuted L1 | Nonzero rounded repairs | Estimated repaired bytes / original |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories gate 0, rows 0–7 | 1,024 | 2,894 | 2,860 | 2,870 | 908 | 1,986 / 576 |
| TinyStories gate 0, rows 8–15 | 1,024 | 2,824 | 2,798 | **2,786** | 901 | 2,002 / 576 |
| TinyStories gate 5, rows 0–767 | 98,304 | 270,122 | 265,889 | 266,420 | 86,705 | 191,860 / 55,296 |
| SmolLM2 i1 Q4_0 gate 0, sample rows 0–767 | 98,304 | 268,250 | 264,530 | 264,689 | 86,306 | 190,707 / 55,296 |

L1 is total absolute code error before repair, lower is better. The small confirmation slice follows a previously specified split. The two larger slices are descriptive checks on known development data. No file is a new blind model holdout. The last row uses a different quantization from the full SmolLM2 benchmark.

The estimated repair layout uses 20 bytes per pair for mode, packed counts, two correction counts and eight original half scales, five bytes per term for ID and i32 coefficient, two per nonzero correction for index and signed byte. The kit verifies range and counts, without serializing an archive. Other correction layouts could have different costs.

**Rounding trap.** Moving rounded samples through a dot product is generally incorrect. With integer coefficient matrix C and sampled basis B, direct exact code execution would need `D=2×2^20`, `R=D W−CB`, and `y=(C(Bx)+Rx)/D`. Count R again. The direct numerator residual was nonzero at **1,024/1,024** confirmation positions, **98,274/98,304** in gate 5 and **98,278/98,304** in the SmolLM2 window. Dense corrections defeat this implementation. Full numerical execution must also incorporate each block scale.

Across all 42 TinyStories layer matrices, 5,332,470 of 5,598,720 internal second differences were nonzero, about 95.24%. With two bytes for scale, three for starting code, initial slope and count, and two per bend, zero of 186,624 blocks beat the native 18 bytes. Also, zero complete 16-byte Q4 code payloads repeated within a matrix at the same block-column index. These tests rule out two cheap shortcuts for this model. They leave open other learned coordinates, input-dependent approximations and shorter shared patterns.

### 5.3 Where exact reuse worked

| Item | TinyStories | SmolLM2 |
|---|---:|---:|
| Vocabulary matrix | Explicit Q8_0 output | Q8_0 token embedding, possible tied head |
| Rows × width | 32,000 × 288 | 49,152 × 576 |
| Byte-identical unique rows, with scales | 15,072 | 49,141 |
| Full matrix bytes | 9,792,000 | 30,081,024 |
| Unique bytes plus u16 row IDs | 4,676,032 | 30,172,596 |
| Repeated complete rows inside individual layer matrices | 0 across 42 | 0 across 210 |

The Rust probe chooses the first occurrence as the representative, compares complete bytes after hashing, and restores one value for every original token ID. The TinyStories timing used eight integer input vectors and five alternating dense/packed batches. It checked 256,000 output positions before timing. Median dense time was 9.248 ms and median packed time including expansion was 4.347 ms. Paired ratios ranged from 2.057× to 2.187×. The one-time pack took 15.930 ms, roughly four projections to amortize here. This includes no tokenizer, attention, actual model activations or sampling.

These sums use integer activations and exact binary16 scale units of `2^−24` with widened accumulators. A native engine can use a different activation quantizer and floating-point reduction order. The result establishes exact reuse for the tested mathematical operator, pending the native comparison. Hashes select candidates only. Equality includes scale bytes. A token bias, penalty, mask, grammar or stop decision must be applied **after** restoring original IDs.

If the original output matrix is still mapped and the compact copy is allocated too, memory can increase. An indicative layer-plus-head byte calculation is `(3,359,232+9,792,000)/(3,359,232+4,676,032) ≈ 1.64`. This ignores other traffic, caches, workspaces and computation. Measure bandwidth and wall time separately.

### 5.4 An exact alternative for irregular codes

The real weights did not have smooth slopes. Their bit planes still have an exploitable *algebraic* symmetry. For groups of four signed input integers, let `S=Σx_j` and `L(m)=Σ(2 bit_j(m)−1)x_j`. Every four-bit mask has an opposite mask satisfying `L(15−m)=−L(m)`. Eight entries determine all sixteen.

For the four unsigned nibbles q, make one mask `m_k` from bit k across those nibbles. The exact formula is

```text
2 Σ_j (q_j−8)x_j = Σ_{k=0..3} 2^k L(m_k) − S
```

Expand the right side to get `2Σ q_j x_j − 15S − S`. The offset term is essential. The kit checked every one of the **186,624** TinyStories layer blocks against direct integer multiplication using a deterministic input at each column, with zero mismatches. It builds masks during the check and makes no speed claim.

The next comparison is a full 16-entry table versus eight entries plus sign recovery versus native quantized SIMD. Prepack weights once, charge the layout, and rebuild the input table once per new activation vector. Signed sums of four i8 values can exceed i8. Use i16 entries or a proven split representation. A cheap shuffle with saturation can silently change a score. This symmetry resembles the opposing dots. It exists independently of the physical orbit. [T-MAC](https://arxiv.org/abs/2407.00088) is relevant prior work on CPU lookup kernels.

## 6. The architecture and the bridge

**GGUF is a file format.** An engine reads its directory, loads tensors, builds an execution graph and repeatedly runs operations. A transparent file reader can help startup or disk usage. Once the model is resident, a reader alone cannot eliminate the matrix multiplication performed for each token. A decoder that expands every weight before each use can add work.

| Boundary | What belongs there | Choice |
|---|---|---|
| Offline Rust compiler | Inspect tensors, learn reusable parameters, create row maps or masks, verify exactness and record costs | Keep in tensortot |
| Immutable GGUF | Original metadata, tokenizer and baseline tensors | Reuse unchanged |
| Optional compiled sidecar | Small typed mapping or packed weights bound to the exact model and recipe | Load once, reject stale data |
| Native graph adapter | Select an eligible matrix, dispatch a full tile or restore output IDs | Thin C/C++ in a separate pinned llama.cpp checkout |
| Rust numerical kernels | Packed lookup or direct frustum projections on contiguous buffers | Static library with a small C ABI if timing warrants it |
| Draft proposer | Predict likely continuations cheaply from the verified prefix | Rust, integrated in-process at the proposal boundary |
| Target and sampler | Verify proposal, manage KV state, decide committed tokens | Keep native and authoritative |

Two implementation routes serve different purposes.

1. **No foreign function calls in the first head trial.** Rust produces the packed Q8_0 rows and inverse map. The C++ adapter uses the existing native matrix operator on that smaller matrix and expands the resulting scores. The fast multiply remains optimized by the engine.
2. **Rust hot path only when necessary.** For field-native arithmetic or a new bit-plane layout, expose one call per complete tile or proposal block. Pass pointers, dimensions, strides, scratch length and a checked plan handle. Keep allocations, token-by-token HTTP requests, file access and Rust panics outside the kernel boundary.

Use a local server for black-box benchmarking. A normal completion API cannot replace a matrix inside the model graph. A Rust program can also call the public llama library through a narrow C adapter for verification experiments. Read the header of the pinned build. The upstream [public header](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) has evolved, including batch and processing APIs. Avoid manually duplicating a version-sensitive struct in Rust.

Leave `vision/fixed-frustum-v1` and the old experiments untouched. If a later project explicitly changes K8DNZ, do that on its prescribed branch. The new project has its own repository and its own history.

## 7. Establish the stock baseline first

The Rust probes ran locally. `llama-bench`, `llama-server` and `cmake` were unavailable on the command path during this work. No engine was installed, no server was started and no token rate has been recorded. The two stock scripts were syntax-checked. Their actual server behavior must be checked on the chosen engine revision.

### 7.1 Build or supply an unmodified reference

Use the same x86_64 Mac, plugged in, with steady power settings, no competing inference, and short alternating runs. Record OS, CPU, physical and logical core counts, RAM, compiler and engine commit once. Do not assume AVX2 or FMA from the model year. Check the backend’s startup report. CPU-only is the diagnostic baseline. A separate run against the fastest usable current configuration is the user-facing comparison.

If installed, use an existing compatible `llama-bench` by setting `BENCH` to its absolute path. Otherwise install CMake through your normal macOS tools, and use this one-time build from the new folder. Homebrew users with no CMake can run `brew install cmake`. Apple command-line developer tools, Git, CMake, Cargo, `curl`, `shasum` and `jq` cover these steps. There is no need to install Ollama.

```bash
cd "$HOME/Desktop/tensortot" &&
mkdir -p vendor build runs &&
test ! -e vendor/llama.cpp &&
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git vendor/llama.cpp &&
git -C vendor/llama.cpp rev-parse HEAD > runs/engine.commit &&
cmake -S vendor/llama.cpp -B build/native -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF &&
cmake --build build/native --config Release --target llama-bench llama-server -j 2
```

If the checkout exists, inspect its commit and start at configuration. Preserve the first successful commit and cache settings alongside promoted results. Compare changes against the same commit. Do not keep updating upstream during the trial. For changes, create a separate local worktree at that commit and use a second build directory. Keep the control runnable.

```bash
cd "$HOME/Desktop/tensortot" &&
bash baseline.sh
```

The script tests 1, 2 and 4 threads with three repetitions per configuration. It prints the build commit, thread count, prompt count, generation count and median sample rate. A single thread setting can be requested with `THREADS=2 bash baseline.sh`. Select the best stable generation setting for each model, freeze it, and compare candidate and baseline under the same resource budget. A candidate that benefits from different threads also needs a best-versus-best comparison.

| Development model | Declared context | Stock pp / tg | Application screen |
|---|---:|---:|---|
| TinyStories 15M | 128 | pp32 and tg64 | Short story with 64 generated tokens. Keep prompt, BOS and draft headroom within 128. |
| SmolLM2 135M Instruct Q4_K_M | 8,192 | pp128 and tg128 | Start with a 1,024-token allocation. Use general, code and copy separately. |

These `pp` and `tg` rows are independent engine tests. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) excludes tokenization and sampling. It cannot prove an interactive gain, especially under speculative decoding. Check the installed `--help` before applying options from another revision.

### 7.2 Screen actual completions

Start a loopback-only server for one model at a time. The example uses two threads until the baseline selects a setting. Run in the first Terminal window.

```bash
cd "$HOME/Desktop/tensortot" &&
build/native/bin/llama-server -m "$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf" -ngl 0 -t 2 -np 1 -c 1024 --host 127.0.0.1 --port 8181
```

When the server is ready, run in a second window.

```bash
cd "$HOME/Desktop/tensortot" &&
bash request.sh stock general &&
bash request.sh stock code &&
bash request.sh stock copy
```

For a TinyStories-only trial, stop the server, change the model path to `$HOME/Downloads/stories15M-q4_0.gguf`, use `-c 128`, and run only `bash request.sh tiny story`. Confirm the loaded architecture and context. If a backend rounds allocations up, still respect the model’s usable context.

The request helper makes one warmup and three local nonstreaming requests per prompt. It asks for greedy sampling, fixed output length, no prompt reuse and raw IDs. It rejects truncation, reuse reported by the server, unexpected counts or ID drift. It saves compact responses, IDs and wall seconds locally under `runs/`. It does not send prompts to a remote service. The server-reported rate is a screen. The total HTTP duration includes prompt work and transport. Neither is the final streaming measure.

For the cheapest control, restart the same SmolLM2 server with `--spec-type ngram-simple --spec-draft-n-max 8` appended if supported by that build. Run `bash request.sh ngram general`, then code and copy. Compare the paired `0.ids` files with `cmp` and verify identical request JSON. The point is to measure what simple prior-text matching can do before training anything. The copy prompt deliberately favors reuse. Report it separately.

The helper forces length with `ignore_eos`, which can produce meaningless text after a natural stop. Use it only as a fixed-work diagnostic. For quality and user-facing speed restore normal EOS, the actual chat template and normal stop behavior. Keep prompt and sampler contracts identical across candidates. If a server revision reports counts differently, inspect the saved response, reconcile the meaning of every field and record the change. Never count an uncommitted draft.

## 8. Turn 10× into a decision before training

### 8.1 Fixed target and timing rules

Let `B` be optimized baseline committed tokens per second. The target is `10B`. At a hypothetical 12 tokens/s this would require 120 tokens/s, or 8.33 ms per committed token. Substitute the actual B. The user-facing rate must come from one active sequence, same hardware, target GGUF, tokenizer, prompt, effective context, cache policy and sampler. Do not substitute prompt throughput, batched multi-user throughput, a smaller target or shortened output.

For streaming generation record request arrival, first committed token, final committed token and committed count N. Use `(N−1)/(t_last−t_first)` for the sustained rate when N>1 and the span is measurable. Also report `N/(t_last−t_request)`, time to first token and longest or p95 token gap. For speculative bursts, the primary engine measure is **total accepted output divided by elapsed decode-loop time over many complete rounds**, starting just after prompt prefill. Include the first proposal, all verification work, rollback, sampling and final incomplete round. This avoids giving a free first burst. Exclude prompt processing only from the explicitly labeled decode measure. Do not use a single burst to report infinite speed.

### 8.2 The single-kernel limit

If fraction f of baseline time speeds up by k, total speedup at best, before new overhead, is

```text
S = 1 / ((1−f) + f/k)
```

| Baseline share accelerated | Local factor | Overall factor |
|---:|---:|---:|
| 50% | 2.12× | 1.36× |
| 80% | 10× | 3.57× |
| 90% | 20× | 6.90× |
| 95% | 20× | 10.26× |

Even a 20× kernel must cover approximately 94.74% of original time to deliver 10×. An infinitely fast kernel covering exactly 90% would only approach the goal. Measure the whole decode path, including the vocabulary projection, FFN gate/up/down, attention projections, attention/KV traffic, normalization, sampler and synchronization. Use phase counters in a separate profiling build. Disable them for the final run.

For a bandwidth sanity check measure bytes actually streamed per step or explicitly label a model-based estimate. With 4 GB of compulsory reads and 25 GB/s sustained bandwidth, a single sequential pass would be bounded near 6.25 steps/s. The numbers are illustrative. Cache residency, repacking, batching and changing context invalidate a simple file-size estimate. Smaller model files can still decode more slowly.

### 8.3 The most important experiment — give the draft perfect answers

Before attempting a field drafter, measure the **best possible verification cost for the actual backend**. The same model may verify several positions cheaply, or its batched kernel and full vocabulary outputs may make the target impossible on this CPU.

Use a short recorded greedy continuation in a controlled benchmark only. Populate the same KV prefix for the serial and batched runs. Keep the first pending input token convention identical. Supply the next m known proposals and verify them in one call with logits requested at **every** scored position, including the position that supplies the extra token. A prompt-processing benchmark that outputs only the final logits understates the cost. Exclude offline trace collection. Charge all live target work. Record cache depth and actual batch length.

Let `T₁` be time for one normal committed token. Let `V_m` be the time to check m draft tokens and obtain the extra target decision. Let `D_m` include draft generation, with `H_m` for remaining live costs. Define A as the length of the matching prefix, stopping at the first disagreement. Away from EOS or length limits a round commits `A+1` tokens.

```text
Measured speedup = T₁ × Σ committed tokens / Σ round time
Perfect-proposal ceiling for this path = (m+1) T₁ / V_m
Necessary 10× condition = D_m + V_m + H_m ≤ E[committed] × T₁ / 10
E[committed] = 1 + Σ_{i=1..m} P(A ≥ i)
```

Use a measured average over matched positions. The ceiling assumes no drafting cost, no repair overhead and every prediction right. It applies to this verification path at the tested sizes and contexts. It is not a limit on all future architectures.

| Draft length m | Most tokens per full round | Largest V_m/T₁ still allowing 10× with free perfect proposals |
|---:|---:|---:|
| 2 | 3 | 0.30 |
| 4 | 5 | 0.50 |
| 8 | 9 | 0.90 |
| 16 | 17 | 1.70 |
| 32 | 33 | 3.30 |

Start with 4, 8 and 16. Try 32 only with adequate context and favorable scaling. If `m=16` and `V₁₆=1.5T₁`, even perfect proposals leave only `0.2T₁` for the entire draft and overhead. If each successive proposal independently matches with probability 0.95, expected progress is just 11.64 tokens. With an all-in cost of 1.5T₁ that is 7.76×. Real acceptance is correlated. Measure prefix survival directly.

**Decision.** If every feasible size falls below 10× even with perfect answers, stop treating speculative decoding alone as the 10× solution for that target. Keep any smaller practical gains. Evaluate verifier acceleration, a different native architecture, or a separately labeled quality-matched model. If a size clears the bound, use its measured time budget to design the drafter.

### 8.4 What counts as a match

For greedy decoding, draft from the committed prefix, then ask the target for the next-token choice at each proposed position using causal attention. Accept the longest matching prefix. On first disagreement emit the target choice, discard all later proposed tokens and remove their KV entries. If every proposal matches, take the extra target choice. Synchronize the draft state to the committed history. Stop immediately on EOS or a length limit. Track whether the newly emitted token is already in KV or is the pending input for the next call. Never feed it twice.

For a fixed greedy tie rule, agreement follows step by step if the verifier produces the same target argmax as ordinary serial decoding. Batched evaluation can change floating-point reductions. Log the first mismatch and compare serial and batched logits on the identical prefix before blaming the draft. If rejection requires rebuilding state, charge it. If the KV implementation cannot safely rewind, keep this route disabled until repaired.

For non-greedy sampling, simple greedy agreement will not preserve the distribution. Use the engine’s validated speculative sampler or implement the acceptance probability `min(1,p(token)/q(token))` and sample from the normalized positive remainder `max(p−q,0)` after a rejection. Use the actual processed distributions and identical sampling history. Cover zero probabilities and the all-accepted path. Statistical equivalence and identical seeded output are different contracts. Keep the first milestone greedy. See [Leviathan, Kalman and Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html).

## 9. Build the field-native proposer

Make the easiest useful prediction first. The proposer can be wrong without changing the final greedy answer, provided the original target verifies it correctly. This gives the frustum a chance to learn compact regularities without reproducing billions of exact codes.

### 9.1 Start with a competition among cheap proposals

| Proposal | Inputs available at the time of prediction | What it tests |
|---|---|---|
| Native n-gram lookup | Committed tokens in this context | Baseline for copying and repetitive code |
| Frequency and suffix counts | Training data and current prefix only | Whether a cheap non-neural predictor already captures the easy cases |
| Flat small projection | Same features and parameter budget as the field | Whether the geometry is helping |
| Frustum projection | Shared triangle bank, paired signs and sparse coefficients | Whether learned structure increases accepted tokens per millisecond |
| Hybrid | Select lookup or field by observed prefix matches and recent acceptance | Whether routing reduces wasted drafts |

At equal accepted progress, keep the cheaper method. At equal cost, keep the higher accepted progress. Optimize **committed tokens per unit of complete round time**. A proposal with excellent first-token accuracy can still lose if its second and third tokens almost always fail.

### 9.2 Prototype a bounded Rust learner

Use a small offline distillation experiment. Keep the target model frozen. Training a scratch LLM is unnecessary for the initial test.

1. **Freeze the data split first.** Create a few disjoint sets of public or user-owned text by document and topic. Include prose, code, question answering, and repeated text. Keep related continuations together. Start with about 4,096 training positions, 512 validation and 512 test positions. These are proposed screening sizes. Do not claim statistical generalization from them. Do not train on benchmark prompts, test continuations or future target logits from the same evaluated request.
2. **Collect labels cheaply.** On training prefixes store the target’s greedy next token, the prefix token IDs and optional top candidates. A target pass can label many positions. Keep only what is needed for the learner. No permanent hidden-state archive. Record the target digest, tokenizer and split hashes.
3. **Use truly available features.** First use the last four token IDs projected into 128 signed coordinates by a deterministic position-sensitive hash, with a fixed pad symbol before the start. One concrete mapping assigns each position 32 entries. A stable u32 mixer keyed by token ID, position, lane and a fixed seed produces ±1. This very small cold-start control may underfit. Compare it to a paid table of 32 signed-byte features per token. Keep identical features across flat and frustum methods. Later consider a projected target state already available at a verification boundary. Never run a fresh target pass merely to obtain drafter features.
4. **Constrain the vocabulary cost.** First propose from a fixed list of 256 frequent training tokens plus a separate suffix-copy candidate. Measure the fraction of ground-truth next IDs covered by the list. A miss limits acceptance, never the target’s final vocabulary. For a dynamic list allow only prefix-derived candidates with paid lookup. Avoid reading every original vocabulary row on each draft step. If coverage dominates, try 1,024 or a cheap hierarchical shortlist and charge the added cost.
5. **Fit the simplest head.** Give the 256 IDs a fixed order and pair adjacent channels. Build the 16-wave bank used by the designed operator. Learn even coefficients for shared logits and odd coefficients for differential logits. Include per-token bias. Report a dense bank control with independent row coefficients, a rank-matched non-wave baseline and a fixed shuffled bank. The synthetic fixture's four terms per pair are a starting budget.
6. **Use an integer update first.** For each training feature vector compute the wave projections. Choose a fixed power-of-two shift on training data to keep features inside a signed 16-bit range. Record the shift and reject overflow on the test set. Use widened integer scores. For training, skip labels outside the fixed shortlist and count them as misses in evaluation. On a wrong in-list prediction, add the true class feature vector and subtract the predicted class vector in the corresponding pair coordinates. Even components have sign +1 for either output. Odd components have sign +1 for A and −1 for C. Update the two biases likewise. Accumulate updates even if both IDs share a pair. Try two deterministic passes of an averaged multiclass perceptron. Keep the best four terms by magnitude per pair only as a separate pruned candidate with deterministic ties. Record saturation and active term count. Use this low-cost test to decide whether further training is justified.
7. **Measure free-running continuations.** During inference update features using the candidate’s own proposed IDs until verification. Do not feed it the correct future tokens. Calculate one-step accuracy, prefix survival by depth, median draft time, accepted length per call and complete tokens/s. Compare with lookup on each workload. A weak learned proposal is an informative stopping point.
8. **Scale only from a measured win.** If more predictive capacity is justified, train a small residual student with two structured blocks, feature mixing and a conventional normalization path in an isolated training adapter. Distill target logits or hidden projections. Keep the fixed-point execution reference. Larger training, different loss functions and a replacement target require a new quality report.

For each proposed depth m, calculate `T₁ × E[committed]/10 − V_m − H_m`. This is the maximum affordable total draft time for the 10× target. If negative, changing the draft code alone cannot meet the objective. Route directly to normal decoding when rolling accepted progress fails to cover the cost. Include the cost of that decision. Use a fixed policy on the final holdout.

### 9.3 Put the frustum to a fair test

After sampling along a fixed path, angular, height and time terms can collapse to a one-dimensional sequence. For this recipe, ignoring the constant phase, the increment per sample is `3Uk + 2Uh + v`. Several apparently different surfaces can therefore generate the same sampled vector. Deduplicate identical and sign-reversed vectors before training. Compare against a plain one-dimensional triangle sequence with the same slope and phase. If outputs and costs match, credit the shared sequence and describe the frustum as its construction.

| Control | What must stay fixed | What a win would establish |
|---|---|---|
| Full precomputed basis vs slope-change method | Same bank, coefficients, outputs and inputs | Incremental value of mathematical gradients |
| Pair-constrained vs unrestricted coefficient rows | Equal total coefficient bytes or matched runtime | Value of half-turn sharing after the expressiveness cost |
| Wave vs Walsh–Hadamard or a fixed random signed bank | Same feature map, rank, coefficient budget and evaluation data | Whether the wave family helps prediction |
| Physical order vs shared random column permutation | Apply consistent input mapping and charge gathers | Whether column order contains useful locality |
| Learned low rank or block-structured alternative | Match model bytes and time, disclose calibration | Whether a more general structured model is simply better |
| Drafter off, lookup only, field only, hybrid | Same target and prefix, all proposal costs charged | Increment attributable to tensortot itself |

A learned shortlist can be useful even if it only supplies good drafts on code. Label that outcome as code-specific. Keep general prompts separate.

## 10. Two exact paths worth building alongside the verifier

### 10.1 Output head — reuse complete vocabulary rows

1. In Rust, write a small compiler for the explicit TinyStories `output.weight`. Key rows by all 306 bytes. Verify equality, assign stable first-occurrence u16 IDs, write the 15,072 contiguous representatives and the 32,000-entry inverse map. Check that expansion reproduces the original bytes. Reject IDs outside the representative count.
2. In a disposable checkout, find the architecture's final normalized hidden vector and vocabulary projection. The upstream [Llama graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp) is a starting point. Confirm the actual graph used by the pinned model. Preserve its output, logits indexing and ownership.
3. Restrict the first path to CPU, one selected output column, explicit unmodified Q8_0 head, no adapters, no row-dependent transformation before expansion, no distributed split or mismatched tensor view. Use the same native quantized matmul against the smaller tensor. For unsupported shapes, multi-position verifier batches, tied heads, LoRA, custom masks at the wrong stage or any stale metadata, use the stock graph.
4. Expand `unique_logits[row_id[t]]` for every token t **before** penalties, token biases, softmax, sampling and any API returning logits. For a graph gather using `ggml_get_rows`, index the row dimension. A single native vector shaped `[U,1]` must become a valid contiguous `[1,U]` view for this operation, then reshape the gathered `[1,V]` output back to `[V,1]`. Check backend support and strides. A small contiguous CPU expansion is a valid first alternative.
5. Compare one full native projection on a captured hidden vector. Check every logit bit and the first differing position. The proof of repeated row equality says nothing about native reduction order after a shape change. Repeat on a second prefix only after the first passes. Then compare an actual greedy sequence.
6. Time the stock path and the packed path including gather, synchronization, memory and the full sampler. Retain only if the full application improves without quality drift. A proposed first promotion gate is ≥5% sustained decode gain, all greedy IDs equal, and no unexpected memory growth. A conditional model-specific improvement is useful even when smaller than 10×.

No net byte saving exists for the tested SmolLM2 map. Do not enable it there. When verification becomes the primary workload, add an explicit multi-column implementation and charge all expanded logits. Re-measure the combined system.

### 10.2 Bit masks — execute low-bit projections directly

The existing integer reference has already proved the block identity on these samples. The next question is speed versus the actual x86 kernel. Use a TinyStories gate of 768 × 288, an attention projection and one independent Q4_0 matrix before considering another family.

1. Pretranspose each group of four weight nibbles to four bit-plane masks. Keep exactly 16 mask bytes and the two-byte native scale per 32 weights. Separate any optional tile alignment cost. Do not unpack to a permanent 32-byte vector.
2. Capture the backend’s actual activation conversion and scales. The ordinary [CPU type traits](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c) pair Q4_0 with Q8_0 on the reference path. Verify the real dispatch, including repacking, in the pinned binary. Compare against the corresponding [x86 implementation](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c).
3. Generate the shared lookup tables once per activation block. Compare 16 values per group, eight plus sign, and the native multiply. For 288 columns there are 72 groups. With i16 values, the tables occupy 2,304 bytes or 1,152 bytes respectively, before auxiliary sums. The smaller table can still lose if sign handling costs more.
4. Compare integer block results, then scaled output bits. With external scales `d_w,d_x`, the block term is `d_w d_x Σ q_w q_x`. Preserve sign, conversion, FMA behavior and accumulation order. A finite half-scale reference can be formed from sign s, exponent e and fraction f as `(−1)^s × [f if e=0, else (1024+f)×2^(e−1)] × 2^−24`. Reject e=31 in the exact path. Use this formula as a correctness check outside the fast kernel.
5. Compare whole matrices on hot and larger-than-cache working sets. Pay for packing, the first use, scratch buffers, tail columns and table creation. Only add a runtime-dispatched AVX2 implementation after checking CPU features. Keep the safe scalar oracle. Measure one and the stable multithread setting. No per-block foreign calls.
6. Continue only if a full real matrix beats the best existing path after all live costs. A suggested gate is ≥1.15× at two representative shapes. Quantify what fraction of the chosen model it actually covers. The full SmolLM2 Q4_K_M file in this experiment has **no Q4_0 matrices**. A port to Q5_0, Q4_K or Q6_K needs separate packing and scale logic.

The first experiment intentionally uses a common quantization family. Expanding across dozens of tensor types before a native win would waste development time.

## 11. If the original model is too expensive to verify

Keep a second, explicitly approximate research track. This is where the idea of **designing weights to exist on the frustum** can be explored most directly. It changes the model and needs a separate success criterion.

### 11.1 Optimize outputs on real inputs

For a layer W and a matrix of captured input columns X, compare candidate P using

```text
relative output error = ||(W−P)X||² / ||WX||²
P = paired coefficients × shared wave bank + selected residual tiles
```

Report a zero-denominator case separately. Prefer a model whose errors occur on unimportant directions. Raw weight L1 alone can choose the wrong operator. Capture ordinary inputs from the original model at the exact operation, with matched layer normalization, and discard vectors after computing the sufficient statistics if storage matters. Keep calibration and evaluation prompts separate. Recheck the full changed network because upstream errors change downstream inputs.

**First fit.** Start with the 768 × 288 TinyStories layer-0 gate and one independent SmolLM2 gate. Take the actual numerical weights with all scales. For a 128-column tile X, form `Z = B X`. For paired target outputs `Y_A,Y_C`, fit `(Y_A+Y_C)/2` to even rows of Z and `(Y_A−Y_C)/2` to odd rows. Use regularized least squares in a separate offline numerical adapter, or a fixed-point coordinate update in Rust. Compare 8, 16 and 32 shared terms per tile. Quantize coefficients, remeasure error, account for all scale words and benchmark the deployed representation. Use the same rank and bytes for an ordinary factorization control. [ASVD](https://arxiv.org/abs/2312.05821) and [SVD-LLM](https://arxiv.org/abs/2403.07378) give relevant comparisons.

**Residuals.** Rank candidate correction tiles by held-out-on-calibration improvement per measured additional microsecond. Choose whole 32-column blocks or contiguous groups of output rows when irregular indices cost more than they save. Avoid a dense residual path that reads the entire original matrix anyway. For a replaced tile use its native result *instead of* the corresponding approximate contribution, or add only the genuine difference. Never double count the base. Freeze the layout before touching test prompts.

### 11.2 Find coordinates that can change without changing the network

One especially attractive experiment is a **legal permutation of the intermediate feed-forward channels**. For a gated FFN with `f(x)=D[SiLU(Gx) ⊙ Ux]`, any permutation matrix P gives

```text
G′ = PG     U′ = PU     D′ = D Pᵀ
D′ [SiLU(G′x) ⊙ U′x] = D [SiLU(Gx) ⊙ Ux]
```

This follows because the nonlinearity and product are elementwise. Apply the same permutation to associated biases or parameters where present. It lets the model choose better neighbors on the frustum. A useful pair has cheap shared **and** differential components after considering the actual activations.

Start with whole compatible blocks so down-projection scales stay attached to the correct codes. Unrestricted column shuffling across quantization blocks can require requantization and silently change the model. Permuting down columns can also change reduction order. Verify numerical results separately. An alternative uses only a row order for the paired kernel, restoring original order before later operations. Charge the gather. Do not independently reorder rotary pairs, attention heads, residual channels or cached key/value coordinates.

Use four controls on one layer. Compare adjacent rows, a frozen random pairing, a pairing based on weight similarity and a pairing based on response similarity on calibration inputs. Score pairs by the cost and error of both parity components, jointly for gate and up when they share an order. For example, choose pairs in a 32-row neighborhood, break ties by original row number and include any order map. A visually smooth heat map alone is insufficient.

### 11.3 Give the native architecture enough capacity

A single 16-wave bank caps rank even if it is repeated across many output rows. Build several small local banks, mix their outputs using a fixed permutation or learned block transform, add a residual connection where dimensions match, and train or distill the coefficients. Compare a generic block-structured operator such as [Monarch](https://arxiv.org/abs/2204.00595). A hierarchy of small banks can preserve more independent directions, at the price of additional data movement and mixing.

Start with the proposer. Only if it learns useful behavior at a measured cost advantage should we try replacing one FFN, then several, then training a tiny native target. Keep token embeddings, normalization, attention, cache handling and vocabulary mapping conventional until their cost is measured. Low-bit native training such as [BitNet b1.58](https://arxiv.org/abs/2402.17764) is a relevant comparator for the distinction between trained structure and post-hoc conversion. Published results on other hardware do not predict the performance of this laptop.

## 12. Implementation contract for a reversible integration

### 12.1 Suggested files to add after the stock measurements

| Proposed path | Smallest useful implementation |
|---|---|
| `src/plan.rs` | Versioned sidecar reader/writer, exact input identity, checked extents and fallback |
| `src/bin/compile_head.rs` | Pack eligible Q8_0 rows and verify byte expansion |
| `native/adapter.h` and `native/adapter.cpp` | Keep the engine-specific C++ types on the native side, expose narrow calls and errors |
| `native/verify.cpp` | Time serial versus multi-position verification with real KV state and full logits |
| `src/draft.rs` | Greedy prefix proposals, features, integer parameters and committed-history updates |
| `src/metrics.rs` | One summary row per run, first mismatch and paired timing analysis |
| `src/kernels/mask.rs` | Scalar and, if warranted, explicitly dispatched vectorized kernels |

Initially keep the crate as a binary. Extract a Rust library and `staticlib` only when a native function actually needs a Rust kernel. Build the library once with Cargo, link it into the experimental target and keep engine-specific headers pinned. The existing code does not require a foreign function interface.

### 12.2 Sidecar and ownership

- Use a binary version, endian marker, source GGUF byte length and SHA-256, tensor name, original type, dimensions, strides, payload offsets and lengths, recipe ID, expected mathematical mode, section checksums and representation version. Add tokenizer and feature version for a drafter. Record the engine commit and CPU requirements for backend-specific packing.
- Bound every count before allocation. Verify nonoverlap, row widths, map ranges and alignment with checked multiplication and addition. Verify the original GGUF first. Write a temporary sidecar, verify it, then atomically rename it. A mismatch cleanly selects the original path and reports one reason.
- The native adapter owns the model, graph, KV state and scratch lifetime. The Rust plan is immutable after construction. Do not hold a borrowed activation pointer after a call. Return explicit status codes, validate byte lengths, prevent unwinding across the C boundary, and use one worker pool. Splitting work across both Rust and the engine can oversubscribe the laptop.
- Keep a single off switch and individual modes for head, masks and drafting. First compare an unchanged build with the experimental build in off mode, then flip one feature at a time. A no-op adapter that already changes output is a stop condition.
- Separate disk footprint, resident model pages, peak process memory, workspace, KV, lookup tables and sidecars. If energy is measured, use the same measurement interval and report joules per committed token. If unavailable, leave it unreported.

## 13. The scorecard and promotion rules

### 13.1 Be explicit about correctness

| Label | Minimum evidence |
|---|---|
| Byte exact | Every reconstructed source byte, including scale words, is identical. |
| Integer exact | A separately expressed integer operator agrees within a proved arithmetic range. |
| Native bit exact | Actual backend output bits match at the operation boundary with identical inputs. |
| Greedy sequence matched | Every generated token ID including stop behavior matches on the stated suite. This is empirical. |
| Sampling distribution preserved | Correct probability rule with matching sampler transforms and cache state, plus distribution tests. |
| Quality matched, changed model | A different model passes a declared evaluation budget. Label separately from same-model acceleration. |

For an approximate target, a suggested initial quality gate is at most 1% relative perplexity increase on held-out text and at most one percentage point absolute reduction on each sufficiently sized task score. Include code that compiles and runs, factual QA with fixed references and instruction following. Treat these as provisional thresholds. Small samples incapable of resolving a one-point change remain inconclusive. Use equal tokenizers or compare normalized loss per byte. A verifier-backed draft that passes native greedy matching does not need a changed-model claim.

### 13.2 Keep the evidence small

Use one warmup and three repetitions to screen. Promote promising changes to five paired runs, alternating order. For a headline result freeze an independent prompt set before final tuning. A practical starting mix is eight general completions, eight code completions and eight reasoning/instruction prompts. Add four copy-heavy prompts as a separate diagnostic. Include short and longer prefixes within model limits. Use fresh request state unless testing cache reuse explicitly. Run only the winning configuration on the full set. A tiny story generator is a mechanism test. Before claiming broad local acceleration, repeat on an independently sourced, genuinely useful model that fits physical RAM without swapping.

Use one tabular summary per run. Record immutable configuration once in the run folder.

```text
model_digest engine_commit mode threads context prompt_id input_n committed_n
prefill_ms first_token_ms decode_ms total_ms peak_rss_bytes matched_ids
drafted accepted rounds draft_ms verify_ms repair_ms status
```

Keep raw IDs or their digest for reproducible comparisons, plus the first differing position when there is one. Record prompt and generation times separately. No per-weight or per-tick trace is needed.

**Headline rule proposed for this project.** On the frozen primary suite, calculate throughput as total committed tokens divided by total decode time for each configuration, then take the ratio. Also show median paired per-prompt speedup, tails and each workload category separately. Require at least 10× for the primary aggregate and median, matched greedy IDs on every exact run, no hidden cache advantage and a repeat after a fresh launch. Report variability and qualify any result whose range crosses the threshold. A 10× copy-only, synthetic or changed-model result must carry that narrower label. Never multiply separate speedups that were not measured together.

## 14. Work order and stopping points

| Priority | What to do | Evidence that changes the next step |
|---|---|---|
| Done | Reproduce the paired timing, develop a directly executable field and scan the real files | The mechanism works on designed weights. The exact pretrained wave fit failed. |
| 1 | Run stock `llama-bench` and one real greedy completion per workload | Establish B, the 10B target, stable thread count, time to first token and ID digest. |
| 2 | Run n-gram control and perfect-proposal verification screen | Calculate which m, if any, leaves a positive draft budget. This is the first 10× decision. |
| 3 | Integrate the TinyStories unique-row head using native multiplication | Keep only an actual application improvement. Skip this optimization on the present SmolLM2 file. |
| 4A | If verification has headroom, build and train the tiny field proposer | Beat n-gram and a matched flat proposer on real accepted tokens per second. |
| 4B | If verification is too expensive, profile the bottleneck and test the mask kernel or legal FFN ordering | Require a full-matrix win with meaningful coverage. Recompute the verification budget. |
| 5 | Test one combined configuration against stock | Compare output IDs, total generation time, memory, cache behavior and thermal repeatability. |
| 6 | If exact methods plateau, test a native structured student under explicit quality gates | State the changed-model trade-off and compare to another equally small model. |

Avoid another open-ended seed search, expanding every quantization family, decompression at every token, or rebuilding Ollama before a measured need. The most valuable next number is **how long the unchanged target takes to verify a 16-token proposal compared with taking one ordinary step**.

### Ready-to-use next session brief

> Work only in the independent tensortot folder. Read this plan and the three evidence files. Keep K8DNZ and both source GGUF files read-only. First establish the stock llama.cpp baseline and verify one greedy completion on the Intel Mac. Then measure matched-context serial and batched full-logit verification for draft lengths 4, 8 and 16. Include the required bonus-token decision, rollback costs and prefix accounting. Report the baseline, 10× target and remaining draft budget in one short table. Do not train a model until that budget is known. Preserve Rust, deterministic integer geometry, short Bash commands and focused checks.

## 15. Reproduction and references

### Input identities

| Read-only input | SHA-256 |
|---|---|
| `stories15M-q4_0.gguf`, 19,077,344 bytes | `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04` |
| `SmolLM2-135M-Instruct-Q4_K_M.gguf`, 105,454,432 bytes | `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` |
| SmolLM2 i1 Q4_0 gate window, 262,116 bytes | `f8eeb563363999118ec7202666648ce906248b4c37eaf37760d18eb220a884a2` |

The window is from `mradermacher/SmolLM2-135M-Instruct-i1-GGUF` at revision `dc91499c6f39cc4082b132cd734c46a1a9b9ab9f`, tensor `blk.0.ffn_gate.weight`, physical dimensions 576 × 1,536 in native order, file offset 33,040,172 and within-tensor offset 117,612. The row stride is 324 bytes. Its first row is source row 363. The test reads the first 128 columns of 768 window rows. TinyStories gate 0 starts at file byte 15,892,064 with row stride 162. All original files remain separate from this archive.

### Project records used

- `NOTES4.MD`, the two-row calculation, the weight-as-color, wave and computational-field alternatives, the original hypothesis and KWFG roadmap.
- `UPDATED_BUILDPLAN(20261218-192808).MD`, sections 01 and 04–08, fixed geometry, contact timing, landing and reference color bytes.
- `codebundle(20261218-192811).md`, the vision dynamics, field, recipe, cycle checks and selected universal tensor research modules. The starter is a standalone implementation.
- `NOTES3(20261218-192810).MD`, the synthetic controls, whole-GGUF records, physical tensor inventory and corpus provenance.
- `K8DNZ_KWFG-01_Build_Plan.md`, sections 2–7, and `K8DNZ_KUTRC_Weight_Field_Research_Handoff.md`, sections 1, 6 and 13–14, for the fixed fixture, fitting rule, evidence boundaries and failure controls.

Historical archive sizes were taken from the project evidence. The Rust operator checks, fit counts, row census and timings in sections 4–5 were performed for this plan. The n-gram, native matrix, verification, student and end-to-end studies remain proposed.

### Primary engineering references

- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) for alignment, metadata and tensor storage.
- [llama.cpp build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [build options](https://github.com/ggml-org/llama.cpp/blob/master/CMakeLists.txt), [GGML options](https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt), [benchmark documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) and [server interface](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
- [Speculative modes](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) and [the ICML speculative decoding paper](https://proceedings.mlr.press/v202/leviathan23a.html) for candidate generation, acceptance and verification.
- [GGML tensor operations](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h), [Llama graph construction](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp) and [the llama C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) for the integration boundary.

The source links follow upstream development. Pin the locally tested commit before making comparisons. No published speedup from another system is used as a tensortot measurement.

