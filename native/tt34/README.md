# TT34 | Computing with encoded weight differences

Run **bash scripts/tt34.sh micro** in TensorTot on the Intel Mac. This experiment uses the existing TT33 body, the pinned TinyStories 15M Q4_0 checkpoint, TT21 prompts, the TT33 calibration procedure and the existing AVX2/FMA adapter. The runner will call the existing teacher preparation script only if the TT21 cache pointer is missing. No new training data, external crates, Python, model downloads or Ollama service are required. The installer writes only native/tt34 and scripts/tt34.sh. It checks existing sources and declines conflicting files. No branch switch is involved.

## Which part should be compressed?

The TT32 rank-128 oracle chose 76 of 192 and 43 of 96 reference decisions. Even when given the projected true state, that ranking missed many decisions. The TT33 Three path matched 26 of 26 timed replies across 13 starts at 3716.1 tokens/s. Two reached 4021.5 but matched 20 of 26. Those are past measurements on a small workload. They explain why TT34 keeps the three activation digits, the nonlinearities, the cache and the winner selection intact.

The key idea from the K8DNZ paired construction is to evolve two related quantities together under exact integer rules. The useful idea from ARK4's field model is to separate a cheap shared term from the remaining point corrections and charge for both. These are engineering hypotheses. The row pairing, the 32-coordinate boundary and the choice of a constant temporal shift are TensorTot design choices. They do not follow from the geometry of the frustum. The existing fixed-v1 code and its verification remain untouched.

The compressed checkpoint is a storage format. Here the encoder builds a second representation in memory where each group has a direct product operation. It runs once per process before timing generation. This is neither a new GGUF file nor a claim of a smaller model. The useful question is how much work the CPU performs on each live activation.

## One pair of output rows

Each Q4_0 block supplies 32 integer coefficients and one scale. Each set of eight output rows is split into pairs (0,4), (1,5), (2,6), (3,7). This keeps one side in each AVX2 half. For each input coordinate, let a and b be the raw nibbles in 0 through 15. The centered coefficients are a−8 and b−8. Define d=b−a. For one signed activation digit vector x, the exact responses are

    A = sum((a_i − 8) x_i)
    G = sum(d_i x_i)
    B = A + G

The second row is recovered by adding two integer dot products. Its individual weights never need to be rebuilt in the product loop. This identity is applied separately to the high, low and tail digits of Three. Each row then receives its own scale in the same floating-point order used by Three. Taking a difference after applying just one row's scale would be incorrect.

For example, two coordinates with a=(10,5), b=(6,14) and x=(3,−2) give A=12 and G=−30. The second response is −18. Direct evaluation gives (−2)×3 + 6×(−2)=−18. Both the negative jump of −4 and the positive jump of 9 survive.

| Timed arm | What the operator reads | Body code bytes |
| --- | --- | ---: |
| Three | Existing TT33 packed Q4 kernel | 2,985,984 |
| Bytes | Direct unsigned codes, one byte per weight | 5,971,968 |
| Delta8 | One byte for a and one for 16+d per pair | 5,971,968 |
| Fold4 | One byte for a and the modular difference together | 2,985,984 |

For Fold4, r = (b−a) mod 16. The low nibble holds a and the high nibble holds r. If a+r exceeds 15, d=r−16. Otherwise d=r. Thus all 256 pairs fit exactly, including changes outside signed 4-bit range. The live kernel extracts the two fields and computes this carry in vector registers. Delta8 avoids that extraction but reads twice as many code bytes. Both layouts retain all 5,971,968 body coefficients. A separate inverse runs only during setup to verify every pair. Neither approach skips an operation merely because a difference is small.

The four sets of matrices per layer are the fused query/key/value projection, attention output, fused gate/up and feed-forward down projection. Six layers share the same scheme. All use the existing 746,496 bytes of floating-point block scales. Embedding lookup, normalization, rotary operations, attention, the first-layer table, the output head and the cache are outside this encoding. The usual first-layer QKV table may bypass that projection on a hit. The audit counts these hits. All variants coexist with the references in RAM for comparison. Layout sizes are logical payloads for one representation, excluding allocator overhead, other model data and trial copies.

## Why the integer operation is safe

The AVX2 multiply adds an unsigned code times a signed digit. Its pair result has magnitude at most 2×31×128 = 7936, below signed 16-bit saturation. The kernel starts each half dot with the negative code bias for its own 16 coordinates. Intermediate sums use arithmetic modulo 65,536. After centering, the largest possible half dot has magnitude 16×15×128 = 30,720, so its signed representative is unambiguous. The halves are widened and combined in 32 bits before adding A to G. The inverse, the carry, this integration and the temporal updates are integer operations. The inherited model adapter still has its original floating-point quantization, scales and nonlinear arithmetic.

## Can state be moved forward cheaply?

For each projection, input block and activation digit, compare consecutive positions within the same reply. Let c be the most common signed difference between the new vector and its previous value. Ties favor zero when possible and otherwise the earliest occurring value. For any fixed coefficient vector w, carry the previous integer product P and the fixed coefficient sum S. The next product is

    e_i = x_new,i − x_old,i − c
    P_new = P_old + c S + sum over e_i != 0 of w_i e_i

The same update works for both an anchor and a gradient. The new scale is applied after the integer response. A histogram over all 511 possible differences chooses c. Among all single constant shifts for that block, it minimizes the number of nonzero point corrections. The minimum need not minimize elapsed time or the number of four-coordinate groups.

The **Carry pilot** actually evolves the first row pair of every matrix across every eligible input block and all three digits on the untimed reference prefixes. It checks both results at every update against new direct integer dots with the original coefficients. It resets at new replies and at gaps such as layer-zero table hits. The residual counts depend on the inputs alone, so all output rows see the same count for a given input block. Their summary is weighted by row count. Only the sampled pair carries a live temporal product. The four timed arms use the regular attention history and do not use the pilot or its reference data.

Read **After best constant shift** first. A value near 32/32 points and 8/8 quartets means that almost all coefficient groups would still be needed under this rule. A small count suggests an opportunity, subject to the cost of finding the shift, storing previous values, indexing corrections and writing the new state. Caching three signed 32-bit responses for every body block and row alone would cost 2,239,488 bytes per sequence, before the input history or coefficient sums. A small residual does not establish a speedup. This pilot assumes the current input is available. It cannot skip the upstream nonlinear computation that produces it.

## Evidence and timing

The micro run uses the 13 TT33 cases plus three new hand-written in-domain prompts. The two mirrored passes give 32 timed replies per arm from 16 unique starts. The optional full mode uses the entire stored prompt list plus the hand-written sets. The model and calibration do not learn from the scored labels. Each timed run starts with an empty cache and sees only its prompt and its own outputs. Prompt processing uses the arm under test from position zero. TT33 used common prefill, so use the Three measurement in the same TT34 run for speed comparisons. EOS counts as an emitted ID. Complete agreement requires equal token IDs and length.

Dense and TeamDense must agree. In a separate audit on fixed Dense prefixes, each new kernel must match Three's final normalized hidden vector and every new key and value at every layer bit for bit. The bounded head must agree with the full packed head. Three is a three-digit numerical approximation to Dense. Matching Three internally is a separate requirement from matching Dense replies.

The timed totals include prompt preparation, body, head, cache and scheduling. The component times are per emitted ID and exclude some loop overhead. Setup, encoding, references and diagnostics are separate. The runner suppresses speed verdicts if any path diverges or fails to repeat. The pair of ratios for each arm is Three elapsed time divided by that arm's time in each pass. Both must exceed 1 to be labeled faster in this sample. Delta8 versus Bytes isolates the cost of the differential arithmetic at the same payload size. If Bytes alone wins, credit layout. Fold4 versus Three compares equal code sizes. The displayed break-even estimate amortizes one additional encoding over the observed net time saved per token. Two passes do not establish statistical significance. The 400× line compares generation throughput to the current serial Dense run only.

Results go to the printed runs/tt34 directory. The runner hashes each evidence file. The console output is in **summary.txt**. The per-case evidence is in **references.tsv**, **replies.tsv** and **audit.tsv**. **groups.tsv** records both pass times and encoding costs. **layouts.tsv** records sizes and jump counts by layer. **temporal.tsv** records exact input changes, point and quartet residuals, and how often at most eight point corrections suffice. **build.txt** records the compiler and input identities.

The synthetic fixtures in checks.rs require no checkpoint and are excluded from the experiment binary. They cover all 256 pairs, integer edge cases, scaled and gated projections, the time update, table hits and misses and six-layer KV writes through the attention dispatch boundary.
