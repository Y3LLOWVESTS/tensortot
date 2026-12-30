### BEGIN NOTES - DECEMBER 19 2026 - 12:10 CST

# TensorTot research notebook

**Entry 001 · 18–19 December 2026 · Pilot through TT10**

The objective is to make one local model finish one reply faster on the same computer while preserving the original model's decisions.
The research question is how much work can be shared, predicted or safely eliminated before a token becomes final.

**Resume here.** Keep TeamFine as the fast internal control and Front as the mixed-precision challenger.
Preserve TeamDense for the threaded dense comparison and Dense for historical continuity.
Use the original frozen model for every claim about unchanged output.
The immediate engineering question is where TeamFine spends its 305.7 microseconds per output.
The immediate research question is whether later transformations can be predicted cheaply enough to save work after verification.
The external compatibility question is where the first different activation enters the Rust and llama.cpp computations.

| Result on TinyStories 15M Q4_0 | Observed | Interpretation |
|---|---:|---|
| TeamFine, warm decode | 3,271.3 tok/s | 18/18, 1.714× TeamDense |
| Front, prompt included | 3,070.5 tok/s | 8/8, 1.76× TeamDense in that test |
| TeamFine and Front, extended | 66/66 each | Both reproduced the threaded Rust replies |
| Rapid, unguarded | 46,387.8 candidates/s | 0/18 complete replies |
| GuardRapid | 3,018.7 tok/s | 18/18, slower than TeamFine |
| Front against saved llama.cpp | 2/6 | External parity remains open |

The 10×, 20× and 50× objectives remain open for verified inference.
The 53.342× figure compares a draft generator with the single Rust Dense path.
The older 10× comparison against an early prototype mixes implementations, prompt sets and timing boundaries.
Neither ratio measures acceleration of a running Ollama service.
The 66 starts include the main 18.
Do not add them as independent observations.
The eight empty-cache cases answer a separate question about prompt processing.

### Reading routes

- [Reproduce the result](#1-reproduction) gives the shortest path to a comparable run.
- [Recover the project](#2-snapshot-and-provenance) explains which files were missing.
- [Understand the mathematics](#3-mechanism-and-measurement) separates the observer from inference.
- [Trace the experiments](#4-experiment-history) records decisions from the initial pilot through TT10.
- [Audit the latest run](#5-tt10-analysis) covers matched controls and failure cases.
- [Plan the next session](#6-next-session) gives decision rules and cost ceilings.
- Sections 7–12 contain the historical measurements, paired comparisons, first differences, implementation index and package inventory.

## 1. Reproduction

### Read the exact saved result without models

Use the extracted reproduction archive in a fresh directory.
All commands in this entry start at the extracted `tensortot` root unless the command changes directory.
No installer, remote repository, model download or Git checkout is needed to read archived observations.

```bash
shasum -a 256 -q -c RESEARCH.sha256
cat evidence/tt10/launch.fnZWD4/summary.txt
cat evidence/tt10/launch.fnZWD4/agreement.txt
(cd evidence/tt10/launch.fnZWD4 && shasum -a 256 -q -c results.sha256)
```

A silent checksum check with exit status zero means the listed bytes match.
The archive-wide manifest excludes its own bytes.
The original per-run manifest covers twelve payloads.
The older root SHA256SUMS and TT01.sha256 files have historical scopes.
Use the research manifest for this snapshot.

`bash scripts/tt10.sh review` follows the local latest pointer if present.
On a fresh extraction it reads `evidence/tt10/summary.txt`.
That file records a different measurement.
The explicit launch path above selects the session discussed in this entry.

### Hardware and software

- Original host reported by the researcher was a 2019 13-inch Intel i5 MacBook Pro with 8 GB RAM.
- Recorded target was x86_64-apple-darwin, macOS 15.7.7, rustc 1.96.1, LLVM 22.1.2.
- Match the Intel Mac with AVX2 requirement in the scripts. Native compilation specializes the executable for the machine.
- Use Bash, macOS Command Line Tools, Rust with Cargo, shasum and the usual macOS utilities.
- Use jq for JSON comparisons and curl for downloads or optional reference service calls.
- The later timed Rust paths use four workers as recorded in the build metadata.
- The main TT10 build uses Rust edition 2021, optimization level 3, native CPU and overflow checks.
- Match OS, compiler, power supply, power mode and competing workload where feasible.
- Thermal history and clock frequency were uncontrolled. Do not use exact throughput as a regression assertion.
- The saved data remain readable on other platforms. Portability of optimized execution is untested.

### Model inputs

Supply the original GGUF bytes. The ZIP excludes both checkpoints.
These revision URLs come from the earlier project reproduction record.
Use a new extraction for downloads to avoid replacing an existing model.
Existing verified files can instead be selected by exporting the two absolute environment paths.

```bash
set -e
mkdir -p models
curl --fail --location --output models/stories15M-q4_0.gguf 'https://huggingface.co/ggml-org/models-moved/resolve/aa8fd9b9b46c50f05dd4eac3ba4ea456e5cdafaa/tinyllamas/stories15M-q4_0.gguf'
printf '%s  %s\n' '6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04' 'models/stories15M-q4_0.gguf' | shasum -a 256 -c -
export TINY_GGUF="$PWD/models/stories15M-q4_0.gguf"
curl --fail --location --output models/SmolLM2-135M-Instruct-Q4_K_M.gguf 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/c6f2d396a5faa22c9722908d47e8da81a5d8cebc/SmolLM2-135M-Instruct-Q4_K_M.gguf'
printf '%s  %s\n' '2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d' 'models/SmolLM2-135M-Instruct-Q4_K_M.gguf' | shasum -a 256 -c -
export SMOL_GGUF="$PWD/models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
```

A filename match is insufficient. Check both digests before interpreting a missing comparison.
The TinyStories digest is mandatory for TT10.
A missing or different SmolLM2 file can silently turn the optional second model into a skipped case.
Explicit environment paths take precedence over automatic discovery.
For TT10 the default locations are models/ followed by Downloads.
TT04 can cache a model under models/ and prefer it on future invocations.

### Recreate the December 19 full measurement

```bash
bash scripts/tt10.sh full
out="$(cat runs/tt10/latest)"
(cd "$out" && shasum -a 256 -q -c results.sha256)
cat "$out/build.txt"
```

Expect a fresh launch suffix.
The full mode calibrates, freezes tables, performs old and fresh same-history audits, times two passes, extends validation and processes eight prompts from empty caches.
The adapter also exports token sequences for comparison with frozen server data.
The original install invocation used the TT10 shell installer with --full.
The installer placed 30 files on main and invoked the runner.
The supplied tree already contains those files. Running the script directly avoids a second installation.

| Mode | When to use | Interpretation |
|---|---|---|
| `check` | Validate model, prerequisites and compilation | No performance observation |
| `run` | Short investigation | One timing repetition, different coverage |
| `full` | Recreate this entry | Two passes plus extended and empty-cache coverage |
| `empty` | Investigate prompt cost | Independent prompt processing after calibration |
| `review` | Display existing summary | No generation |

### External arithmetic comparison

The TT10 optional bridge looks under `/Applications/Ollama.app/Contents/Resources`.
It checks FMA and F16C and two exact library hashes.

```text
0262b6bd04e1947c2e4e8d21979bd71814bf514367e4f572c0c2b2f011645047  /Applications/Ollama.app/Contents/Resources/libggml-base.1.dylib
492e891fdba647d0bd3f90de666559b523143a7b75560db2e905ff023c91a50b  /Applications/Ollama.app/Contents/Resources/libggml-cpu-haswell.so
```

The GGML bridge calls row operations and activation quantizers inside the Rust adapter.
The saved llama.cpp service was run separately in TT09.
A row comparison can help isolate rounding differences even when the full computation graphs still differ.
The primary TT10 benchmark requires neither a running Ollama service nor llama-server.
Set `TT10_ROWS=0` to skip the bridge deliberately.
Inspect `rows=`, `smol=`, the actual agreement groups and any skip message.
An enabled bridge can still fail at runtime.

To regenerate the saved comparison table using only archived outputs and jq, keep the destination separate.

```bash
base=evidence/tt10/launch.fnZWD4
dest="$(mktemp -d)"
bash scripts/tt10-agreement.sh "$dest" "$base/tiny.jsonl" "$base/native.jsonl"
diff -u "$base/agreement.txt" "$dest/agreement.txt"
```

To create fresh external evidence, follow the pinned engine requirements in docs/TT09.md and scripts/tt09-stock.sh.
The independent reference entry point is `bash scripts/tt09-reference.sh`.
Preserve its new results separately. TT10 reads the frozen origin files even after a new TT09 server measurement.
Do not overwrite the frozen origin files to make a discrepancy disappear.

### Historical reproduction menu

Each row is independent once prerequisites are in place.
Choose only the stage needed for the research question.
Do not run a historical suite as a prerequisite for every change.

| Stage | Command from package root | Primary check |
|---|---|---|
| Pilot | `bash scripts/check.sh` | Reference emission and Rust pilot |
| TT01 | `REPS=5 bash scripts/tt01.sh lab tiny` | Five alternating pairs on each of three starts |
| TT02 | `PARTS=1 bash history/tt02/run.sh "$TINY_GGUF"` | Serial comparison |
| TT02 | `PARTS=4 bash history/tt02/run.sh "$TINY_GGUF"` | Dispatch comparison |
| TT03 | `bash history/tt03/run.sh decode` | Fused body and packed projection |
| TT03 | `bash history/tt03/run.sh field` | Mapped basis and operator evidence |
| TT03 | `bash history/tt03/run.sh verify` | Perfect-proposal cost ceiling |
| TT04 | `TT04_NATIVE=0 bash scripts/tt04.sh` | Exact execution and field tests |
| TT05 | `bash scripts/tt05.sh` | Live replacement and verified draft |
| TT06 | `bash scripts/tt06.sh all` | Packed kernels, residuals and drafts |
| TT07 | `bash scripts/tt07.sh all` | Threading, precision and transfer |
| TT08 | `bash scripts/tt08.sh all` | Output bounds and exclusion audit |
| TT09 | `TT09_STOCK=0 bash scripts/tt09.sh full` | Larger Rust suite without a server |
| TT09 | `bash scripts/tt09.sh stock` | Compare a compatible fresh run with llama.cpp |
| TT10 | `bash scripts/tt10.sh full` | Main reproduction |

TT02 and TT03 print temporary output locations.
Save the desired results before temporary storage cleanup.
The TT02 single-partition record predates final dispatch changes.
The pilot and optional early integrations can have additional local data requirements.
See docs/TT01.md for external service and native build instructions.
Historical guides may refer to a developer branch, external installer or Downloads directory.
Use the root-relative commands above for the assembled tree.

## 2. Snapshot and provenance

The attachment was `codebundle-20261219-115237-moNB0b.md`.
Its header records main at 183ca13830fe96ec2b4f616fe4bcf327c6ac2eb1 plus working-tree files.
The commit alone predates the full TT10 working tree.
The Markdown attachment contains 132 source entries.
All 132 matched the corresponding checkout bytes after removing the exporter fence delimiters.
The audit covers 274 checkout files excluding the empty NOTES.MD placeholder.
The difference is 142 files, including documentation and prior evidence.
Only a subset are runtime dependencies.

The original scripts/codebundle.sh deliberately selects source extensions and excludes evidence and docs.
A successful source export therefore cannot establish reproducibility.
BUNDLE-AUDIT.tsv records the original coverage, length and SHA-256 for every audited checkout path.
The supplementary evidence, research manifest and new notes are outside that initial count.

### Critical omissions repaired in the package

- native/tt10/cases.tsv supplies model, case, cap and exact prompt IDs.
- native/tt10/reference.sha256 pins earlier shared implementations and input fixtures.
- evidence/tt10/origin/native.jsonl records the external server answers.
- evidence/tt10/origin/prior.jsonl preserves earlier Rust answers.
- scripts/tt10.jq compares identical prompts, repetitions, output IDs and termination.
- native/tt09/reference.sha256 and scripts/tt09-compare.jq support the previous stage.
- native/tt04/baseline/*.ids and native/tt04/ids.sha256 anchor earlier comparisons.
- history/tt03/baseline/*.ids and both history manifests preserve older checks.
- The reference licenses, notices, design documents and measurement tables provide attribution and context.

The package adds archived TT02 single and four-partition measurements, selected TT04–TT08 local launch tables and the complete TT10 launch.
Supplementary launch folders live under evidence, leaving runs available for new measurements.
The synthetic public benchmark cases are retained. The user's unrelated histories, binaries, .git directory, models and build caches are excluded.
The archived tree is a runnable snapshot, not a replacement for Git history.
The original README reflects an earlier stage.
Use this entry to interpret results after TT05.

## 3. Mechanism and measurement

### Original inspiration

The fixed frustum is stationary.
Circles A, B and C have equal circumference and B forms the lower rim.
During free orbit, A and C move oppositely at unequal steady speeds.
The proposed alignment rule uses simultaneous arrival at the inferred horizontal centerline.
In lockstep the two points rise in tandem, separated by half a turn.
The field changes deterministically with the recipe, position and time.
A simultaneous valid upper crossing yields a color pair.
Timing window, discretization, phase origin and field recipe are modeling choices.
Keep those separate from the original visual description.

The integer observer uses modular turns and deterministic clocks.
No floating point or pi belongs inside that observer.
The independent model adapter uses floating point where required by the model and comparisons.
The observer check has a frozen output.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
```

A matching vector confirms this fixture only.
It cannot certify the network, sampling behavior or geometric advantage.
Keep K8DNZ read-only during TensorTot work.
Any future authorized K8DNZ development belongs on vision/fixed-frustum-v1.

### What the model actually does

A token ID selects an embedding.
At each transformer block the present state supplies normalized inputs to the query, key and value projections.
Position-dependent rotation is applied where prescribed by the model.
Keys and values are retained for future positions.
Attention uses the causal history and the current query.
The output projection adds a residual update.
A second normalization supplies gate and up projections.
A nonlinear gate multiplies the up branch before a down projection adds another update.
The final normalized state supplies the vocabulary scores.
Greedy decoding chooses the maximum with deterministic tie handling.

A smaller error at the current output can coexist with a larger error in a stored key or value.
One wrong token changes the input to every later step.
An exact output search over an approximate state still inherits the state's error.
These facts motivate separate measurements at the operator, state, decision and reply levels.

### Evidence hierarchy

1. A designed matrix tests a mathematical identity with favorable structure.
2. An isolated real operator tests computational cost and local approximation error.
3. A same-history decision tests what would happen with the correct preceding tokens.
4. A live continuation tests feedback from the method's own tokens and cache.
5. Independent prefill tests prompt processing as well as continuation.
6. A matched external reference tests compatibility across engines.
7. A product comparison additionally needs identical work, timing boundaries and deployment conditions.

Only completed output tokens enter a verified throughput claim.
A rejected proposal incurs time and earns no output credit.
A hypothetical free perfect predictor gives a cost ceiling for a specific verifier.
It does not establish the speed of any measured proposer.
A failed approximate path can still identify where the missing information resides.

## 4. Experiment history

### Pilot · Separate mathematical structure from useful inference

The first controlled operator had 768 outputs, 128 inputs and 16 constructed waves.
It replaced 98,304 dense products with 1,992 direct products and counted 424 bends.
All 768 outputs agreed.
The recorded median changed from 40.975 μs to 3.156 μs.
A shared bank of precomputed waves required 3.335 μs.
The apparent 12.95× gain over a dense implementation became roughly 1.05× against that stronger baseline.
The most useful result was reuse of a common projection.

Real weight inspection challenged the assumption that every learned weight matrix has this structure.
The first gate confirmation sample needed 901 corrections in 1,024 codes.
The shuffled coordinate comparison had lower total absolute error, 2,786 versus 2,798.
The 42 TinyStories body matrices in the pilot had no repeated complete rows.
The output matrix was different.
Only 15,072 distinct rows represented all 32,000 possible vocabulary scores.
The analogous SmolLM2 inventory found 49,141 distinct rows out of 49,152.
Deduplication therefore depends on the checkpoint and tensor role.

Decision retained: exploit a measured structural property only where it occurs.
Use the ordinary shared projection as the control for any future frustum speed claim.
See evidence/pilot.txt, evidence/field.txt, evidence/head.txt and the original build plan.

### Early baselines and pilot reproduction

The initial Ollama observation produced 1,280 output tokens in 1.720322 seconds of decode, or 744.05 tok/s.
Total elapsed time including loading was 2.281630 seconds.
The original prompt differed in punctuation and ending from the later frozen story case.
The historical 7,440.5 tok/s objective used that first observation as its denominator.
The separate TT03 product screens measured 800.94 and 748.26 tok/s, pooled at 773.70.
The two corresponding Rust trials pooled at TT02 658.41, fused 792.74 and TT03 847.01 tok/s.
These are parallel historical observations with different execution boundaries.
The comparable Rust improvement comes from comparing the paired Rust arms.
See history/tt03/results/stock.jsonl, stock2.jsonl and docs/TT03-plan.md for the reference provenance.

The following commands reproduce the designed field timing, output-head timing and frozen tensor inventory respectively.
Run them after exporting both verified model paths.
The last invocation optionally accepts a third input containing a 262,116-byte historical corpus window.
That optional external corpus is excluded. It has no role in TT10.

```bash
cargo run --quiet --offline --locked --release -- --field
cargo run --quiet --offline --locked --release -- --head "$TINY_GGUF"
cargo run --quiet --offline --locked --release -- "$TINY_GGUF" "$SMOL_GGUF"
```

### TT01 · First live Rust decoder control

Hold the real hidden state, model, sampler and input fixed.
Evaluate each unique vocabulary row once and restore the corresponding token decisions.
Preserve the original ID order when equal scores compete.
The frozen story, forest and boy cases each reached 64 generated tokens.
Five pairs per prompt yielded 960 timed tokens per arm.
The warmup compared 6,144,000 vocabulary scores bit for bit.
The recorded single-thread comparison was 318.06 to 382.47 tok/s, or 1.203×.
Including the prefix reduced that ratio to 1.180×.
Mean first token latency moved only from 22.86 to 22.52 ms.
Earlier inner-loop scale decoding made the speed ratio look larger.
Moving shared work outside both paths produced the more useful comparison.
This was a vocabulary optimization, independent of the geometry observer.
Consult evidence/tt01/measurement.md for the historical timing protocol.

### TT02 · Packed work and dispatch

Use the TT01 row-reuse decoder as the paired control.
The single-partition archive measured 385.89 to 465.98 tok/s, or 1.208×.
The four-partition archive measured 389.51 to 647.75 tok/s, or 1.663×.
Both recorded 576 timed outputs per mode and 6,144,000 equal scores.
Setup took 24.74 ms and 20.25 ms respectively.
The archived serial version preceded dispatch support and storage cleanup.
The later PARTS=1 configuration is a reconstruction of that comparison.
The four partitions are work partitions scheduled by macOS.
Do not interpret the ratio as an isolated measurement of CPU scaling.
Consult history/tt02/native/tt02 and evidence/tt02.

### TT03 · Fusion, packing and the cost of verification

Q, K and V share their normalized input.
Gate and up also share a normalized input.
Fusing dispatches removes repeated setup while retaining the needed separate outputs.
Packing the output projection in groups of eight reduces repeated work over the unique rows.
In history/tt03/results/result.txt, TT02 measured 673.23, fusion 806.84 and the completed TT03 path 863.95 tok/s.
The report records 576 outputs per arm, 6,144,000 bit-equal scores and matching IDs.
A separate profile attributed 975.7 μs to the body and 173.6 μs to the head and winner.
Those timings belong to TT03.

The learned 48-projection gate/up approximation left substantial error after the nonlinear product.
A low cost to access a field could not compensate for a poor approximation of the update.
The perfect-proposal test supplied correct future tokens offline to measure the verifier alone.
Its best reported factor of about 1.85× left no path to 10× from better guesses alone under that implementation.
The test also established the need to preserve causal order and discard rejected cache entries.

The boy fixture became a sensitive numerical check.
The saved Rust was-minus-had logit gap at decision two was 0.0203438.
A small arithmetic change can reverse this decision and alter the entire continuation.
Preserve the exact prefix when investigating it.
Consult docs/TT03-plan.md for the broader pooled comparison and history/tt03/results for individual launches.

### TT04 · Bounds, repair and native controls

The local XEreoJ run paired the TT03 path at 807.7 with fast-pick at 831.2 and byte-body at 859.4 tok/s.
The exact comparison passed IDs and 6,144,000 scores.
The larger body layout cost 2,612,736 extra bytes.
A suffix proposer accepted 16 of 320 candidates across 44 rounds and reached 676.5 tok/s.
Joint ideal verification was 1.972× versus serial in this run.
The earlier packaged ideal screen recorded 1.871×.
Both missed the tenfold budget even with free correct guesses.

A bound supplied with the true winning score ruled out no rows before scoring any blocks.
After six blocks it could exclude 75.49%, and after eight it could exclude 99.96%.
Doing nearly all the work before exclusion limits the benefit.
The free winner is a diagnostic assumption unavailable in live operation.

Mapped updates with repairs still changed 16/48, 21/48 and 10/48 decisions in layers 0, 5 and 2 respectively.
The local isolated feed-forward timing fell from 84.27 to 17.38 μs.
The measured operator result justified a live test but carried no guarantee about generated text.
The local native boy check reported token 750 versus Rust 471 after 15 input IDs.
A separate SmolLM2 native n-gram check reported 155 versus 141 tok/s with matching IDs.
The earlier evidence summary records a blocked native screen. These are distinct launches.

### TT05 · Insert the learned approximation into live decoding

Project the normalized input into a small shared basis and predict the feed-forward update.
Partition 768 channels into 24 contiguous groups of 32.
A second fit estimates which exact group contributions would reduce error most.
For residual r and candidate correction v, the reduction in squared error is 2r·v − ‖v‖².
Subtract the group's predicted contribution before adding its actual contribution.
Otherwise the predicted portion is counted twice.
Group interactions can invalidate a ranking trained on individual benefits.

In local eFBLva the isolated six-layer feed-forward measurement was 87.09 versus 18.44 μs, or 4.72×.
The actual mapped2 decoder reached 1,153.0 versus 829.8 tok/s.
It selected 38/192 same-history IDs and matched 0/6 replies.
The PCA control also obtained 38/192.
One mapped reply was blank by the harness criterion and two triggered its loop check.
The four-token verifier restored 6/6 but accepted 114/1,797 proposals and fell to 183.5 tok/s.
That verifier counted the matching prefix and first correction without a bonus on all-accepted proposals.
Use the correct acceptance convention for each generation of the experiment.
Decision retained: an isolated operator gain must survive the full autoregressive feedback loop.

### TT06 · Spend additional digits where errors matter

The packed integer route represents activations with successively finer corrections.
One digit was fast but changed some choices.
A second residual digit improved agreement on the short prompts.
A third digit provided the Fine control for later work.
These digits describe the runtime activation representation. The GGUF file stayed unchanged.

The local GSvWEq original short set measured Dense 927.1 and Fine 1,343.8 tok/s.
The new set measured Dense 961.1 and Fine 1,336.2.
Both Fine comparisons matched all six replies per group.
The packaged long group exposed a residual failure at 511/512 decisions and 7/8 replies.
The guard in that comparison retried 35 times yet still missed one reply.
Fine matched the 512 decisions and eight replies.
Lower immediate error and a small observed score gap cannot certify earlier cache contents.

Scout and Flash tested earlier exits.
Short and Q8Short tested a limited vocabulary.
Lookup tested reuse of first-layer work.
Verified proposals demonstrated that a slow fallback can preserve replies while reducing throughput.
Keep those distinctions when interpreting the later Rapid experiment.

### TT07 · Threaded kernels and precision placement

The local fb5ecb overall table records TeamFine at 1,616.683 tok/s with 44/44 identical replies.
The separate packaged overall table records 1,729.359 on the same named mode.
The local table counts 3,456 timed outputs and 2,688 agreement positions.
The timing and agreement denominators are different because some groups repeat.
TeamPair failed on long1 despite its attractive short result.
Do not promote a candidate from the short group alone.

TeamFlash reached 15,354.8 candidates/s versus 754.4 Dense in the local short group.
That was the 20.353× observation.
It produced 123/384 teacher-history matches, zero complete matches and eight loops.
TeamVerify accepted 366/2,208 proposals and delivered 604.6 tok/s with 12/12 replies.
This identified the difference between producing plausible candidates and completing verified generation.

The transfer work also checked decoded SmolLM2 weights against native reference functions.
Agreement of decoded weights leaves attention, cache arithmetic, normalization and reduction order unresolved.
The final model-level comparison remains necessary.

### TT08 · A useful exact search optimization

Group duplicate rows and choose a shared reference direction p from a frequently repeated row.
Write each distinct vocabulary row as w = a p + e.
Round a to the selected grid before measuring the residual norm.
Score the 256 seed rows selected from calibration frequencies.
The exact best score among those rows supplies a lower bound.
Order remaining rows by residual size and summarize suffixes at 32-row boundaries.
For z = p·x, bound the best remaining score by max(a_min z, a_max z) + max‖e‖ ‖x‖ plus numerical padding.
Use the quantized input that the scorer actually receives.
Prune only when the conservative upper bound is strictly smaller than the current winner.
An equality can still affect the smallest winning token ID.
Disable pruning on unsafe numerical inputs.
Consult native/tt08/bound.rs and docs/TT08.md before altering the rounding margin.

The local jMcyjf combined set had 52 starts.
The method omitted 41.5% of rows and checked 44,868,608 omitted rows within 108,036,096 row comparisons.
The combined BoundFine rate was 1,827.1 versus 1,588.4 tok/s, with 52/52 replies.
The 1,955.2 figure belongs to the 44-start subset.
The eight longer cases have a different cost profile.
The guard protects the head given its input. It cannot repair the hidden state.

### TT09 · Shift attention work and check transfer

The 60-start TinyStories evidence compares BoundFine at 1,722.3 with TeamStripeFine at 3,108.9 and TeamDirectFine at 3,096.9.
All three matched 60/60 internal replies.
Striped keys required another 884,736 bytes at the tested capacity.
Direct attention was within about 0.4% of the best aggregate without the second key layout.
Loop structure, synchronization and scratch usage changed together.
The evidence cannot assign the whole improvement to a single change.

On 12 SmolLM2 starts TeamBase measured 96.5, SymByte 100.2 and SplitFive 94.6 tok/s.
Reducing bytes did not always offset unpacking cost.
The separate four-start long test recorded LongSymByte 78.4, GroupSerial 92.8 and GroupTeam 100.6 tok/s.
All agreed with their Rust controls.
Use `bash scripts/tt09-long.sh` for that separate comparison.
The learned and spiral projection screens could exclude zero rows under the tested optimistic bound.
Capturing substantial query energy did not prove that any remaining row would lose.

The independent service comparison used CPU-only execution, four threads, a 128-token context and zero temperature.
Saved service answers disagreed with otherwise matching Rust implementations.
The session-server file records first differences and service throughput.
Do not divide a TT10 Rust rate by a TT09 server rate to claim product acceleration.

### TT10 · Isolate the failure and retain working controls

The final experiment revisited the TT07 short result using the original prefixes.
It separated limited-vocabulary error from hidden-state error, then checked precision placement and trajectory recovery.
It also tested whether a cheap proposal can guide the exact output search.
The complete session evidence is in evidence/tt10/launch.fnZWD4.
The earlier development numbers in docs/TT10.md remain useful as a second observation.
They are deliberately kept separate in the following analysis.

## 5. TT10 analysis

### Experimental design

The model is the 15M TinyStories Q4_0 checkpoint.
The generator is single-stream, batch one and greedy.
Six blocks perform the network computation.
The teacher generated 1,024 calibration positions from 16 starts.
The tables were frozen before scoring evaluation cases.
The recorded setup took 3.34 seconds after loading.
A user making one short request would experience startup costs that the steady-state timer excludes.

The old audit has 12 starts of 32 decisions.
The fresh audit has six starts of 64 decisions.
Each contributes 384 positions.
The same-history audit conditions every predictor on the dense preceding tokens.
The timed continuation instead follows each method's own generated history.
Two passes rotate the order and then reverse it.
The main timer includes worker activation, drafting, verification and replay where applicable.
Dense prompt preparation and cache copying are outside that timer.
The eight independent prompts include cache allocation and prompt processing but still exclude calibration and model loading.

### Why the early exit failed

Flash computes the first attention sublayer and estimates the final state through a fitted transform.
It bypasses the first feed-forward update and the following five blocks.
A 1,024-row shortlist contains the true winner 715 times out of 768 when the final state is correct.
With Flash's estimate it succeeds only 231 times.
Searching all rows raises this to 235.
A perfect reranker confined to Flash's top eight could recover at most 498 decisions.
That leaves 270 outside the available choices.
The deeper Late fit recovers 347 with the full vocabulary, still below half.
Wave beats Shuffle by only one combined full-head hit.
This evidence gives no reliable geometry-specific advantage.

Rapid folds the learned map and intercept into 256 frequent output rows.
It maps first-attention features directly into candidate scores.
It avoids intermediate head quantization and costs about 21.56 μs per unguarded candidate.
Its same-history winner count is 115 + 104 = 219 of 768.
GuardRapid finishes the model, scores the hint on the actual final state and searches contenders.
Its single hint required 7,044,448 inspected rows versus 6,735,072 with 256 seeds.
That is 309,376 extra row evaluations, roughly 4.59%.
The measured guard replaced 1,098 proposals across 1,536 timed decisions.
The remaining 438 matches are individual decisions and do not describe multi-token prefix lengths.

### Precision and state

Pair missed long1 at one-based decision 3, choosing 23407 instead of 24173.
It also missed fresh4 at decision 21, choosing 1074 instead of 679.
Replay uses a top-two gap below 0.125 to trigger recomputation from a dense checkpoint.
It rebuilds pending cache history using tokens already emitted.
It cannot retract an earlier externally committed token.
It avoided both observed mismatches at a substantial throughput cost.

Front preserves three digits for attention and the first three feed-forward layers.
The last three feed-forward layers receive two digits.
Stable protects attention and the final feed-forward layer but misses fresh4.
This supports studying where precision is applied.
It does not identify an individual causal weight.
A smaller future change should retain long1 and fresh4 as targeted checks.

### Validation performed during assembly

The 132 fenced code entries were compared with disk and the recovered files were copied from the same working tree.
TT05 through TT10 passed their check modes in the staged snapshot with locally supplied models.
The optional TT10 row adapter was enabled.
The TT10 source hashes listed in the original build record matched.
The saved result manifest verified.
Replaying the jq comparison from archived inputs reproduced agreement.txt.
The tables below recompute totals from the archived trials.
The assembly checks did not rerun the historical training or performance suites.

### Old measurements

Rates pool elapsed nanoseconds. Match counts use distinct starts. Corrections and replay count timed work.

| Mode | Output | μs/output | tok/s | × Dense | × TeamDense | Matched | Corrections | Replayed |
|---|---|---|---|---|---|---|---|---|
| Dense | 768 | 1165.38 | 858.1 | 1.0000 | 0.4881 | 12/12 | 0 | 0 |
| TeamDense | 768 | 568.83 | 1758.0 | 2.0487 | 1.0000 | 12/12 | 0 | 0 |
| TeamFine | 768 | 307.67 | 3250.3 | 3.7878 | 1.8489 | 12/12 | 0 | 0 |
| Flash | 768 | 63.3 | 15796.9 | 18.4093 | 8.9857 | 0/12 | 0 | 0 |
| Stage1 | 768 | 67.05 | 14914.0 | 17.3804 | 8.4835 | 0/12 | 0 | 0 |
| Stage2 | 768 | 71.24 | 14037.3 | 16.3587 | 7.9848 | 0/12 | 0 | 0 |
| Wave | 768 | 68.73 | 14548.7 | 16.9548 | 8.2757 | 0/12 | 0 | 0 |
| Shuffle | 768 | 67.24 | 14872.0 | 17.3315 | 8.4596 | 0/12 | 0 | 0 |
| Recover | 768 | 69.52 | 14384.5 | 16.7634 | 8.1823 | 0/12 | 0 | 0 |
| Memory | 768 | 81.23 | 12310.6 | 14.3465 | 7.0026 | 0/12 | 0 | 0 |
| Scout | 768 | 90.85 | 11006.8 | 12.8271 | 6.2610 | 0/12 | 0 | 0 |
| Anchor | 768 | 147.59 | 6775.4 | 7.8959 | 3.8540 | 0/12 | 0 | 0 |
| Late | 768 | 256.94 | 3892.0 | 4.5357 | 2.2139 | 0/12 | 0 | 0 |
| GuardFlash | 768 | 528.9 | 1890.7 | 2.2034 | 1.0755 | 12/12 | 522 | 0 |
| GuardMemory | 768 | 578.31 | 1729.2 | 2.0151 | 0.9836 | 12/12 | 508 | 0 |
| Q8 | 768 | 289.57 | 3453.4 | 4.0245 | 1.9644 | 7/12 | 0 | 0 |
| Pair | 768 | 307.23 | 3254.9 | 3.7932 | 1.8515 | 12/12 | 0 | 0 |
| Hybrid | 768 | 291.14 | 3434.8 | 4.0028 | 1.9538 | 9/12 | 0 | 0 |
| Replay | 768 | 720.94 | 1387.1 | 1.6165 | 0.7890 | 12/12 | 0 | 428 |
| Stable | 768 | 298.04 | 3355.3 | 3.9102 | 1.9086 | 12/12 | 0 | 0 |
| Front | 768 | 302.42 | 3306.7 | 3.8536 | 1.8809 | 12/12 | 0 | 0 |
| Rapid | 768 | 23.37 | 42792.4 | 49.8693 | 24.3416 | 0/12 | 0 | 0 |
| GuardRapid | 768 | 342.11 | 2923.0 | 3.4064 | 1.6627 | 12/12 | 538 | 0 |
| ShortOnly | 768 | 488.14 | 2048.6 | 2.3874 | 1.1653 | 0/12 | 0 | 0 |
| Q8Short | 768 | 232.95 | 4292.8 | 5.0027 | 2.4419 | 0/12 | 0 | 0 |


### Fresh measurements

Rates pool elapsed nanoseconds. Match counts use distinct starts. Corrections and replay count timed work.

| Mode | Output | μs/output | tok/s | × Dense | × TeamDense | Matched | Corrections | Replayed |
|---|---|---|---|---|---|---|---|---|
| Dense | 768 | 1134.46 | 881.5 | 1.0000 | 0.4223 | 6/6 | 0 | 0 |
| TeamDense | 768 | 479.11 | 2087.2 | 2.3678 | 1.0000 | 6/6 | 0 | 0 |
| TeamFine | 768 | 303.71 | 3292.6 | 3.7354 | 1.5775 | 6/6 | 0 | 0 |
| Flash | 768 | 78.22 | 12785.1 | 14.5042 | 6.1255 | 0/6 | 0 | 0 |
| Stage1 | 768 | 78.27 | 12776.7 | 14.4946 | 6.1214 | 0/6 | 0 | 0 |
| Stage2 | 768 | 85.15 | 11744.4 | 13.3235 | 5.6269 | 0/6 | 0 | 0 |
| Wave | 768 | 79.3 | 12610.8 | 14.3064 | 6.0419 | 0/6 | 0 | 0 |
| Shuffle | 768 | 77.86 | 12844.4 | 14.5714 | 6.1539 | 0/6 | 0 | 0 |
| Recover | 768 | 87.01 | 11492.6 | 13.0379 | 5.5062 | 0/6 | 0 | 0 |
| Memory | 768 | 84.86 | 11784.5 | 13.3690 | 5.6461 | 0/6 | 0 | 0 |
| Scout | 768 | 103.61 | 9651.9 | 10.9497 | 4.6243 | 0/6 | 0 | 0 |
| Anchor | 768 | 178.74 | 5594.8 | 6.3471 | 2.6805 | 0/6 | 0 | 0 |
| Late | 768 | 317.26 | 3152.0 | 3.5758 | 1.5101 | 0/6 | 0 | 0 |
| GuardFlash | 768 | 571.24 | 1750.6 | 1.9859 | 0.8387 | 6/6 | 552 | 0 |
| GuardMemory | 768 | 565.8 | 1767.4 | 2.0050 | 0.8468 | 6/6 | 542 | 0 |
| Q8 | 768 | 301.29 | 3319.1 | 3.7654 | 1.5902 | 0/6 | 0 | 0 |
| Pair | 768 | 320.67 | 3118.4 | 3.5377 | 1.4941 | 5/6 | 0 | 0 |
| Hybrid | 768 | 324.38 | 3082.8 | 3.4973 | 1.4770 | 3/6 | 0 | 0 |
| Replay | 768 | 779.85 | 1282.3 | 1.4547 | 0.6144 | 6/6 | 0 | 506 |
| Stable | 768 | 312.58 | 3199.2 | 3.6294 | 1.5328 | 5/6 | 0 | 0 |
| Front | 768 | 324.94 | 3077.5 | 3.4913 | 1.4744 | 6/6 | 0 | 0 |
| Rapid | 768 | 19.75 | 50642.7 | 57.4520 | 24.2634 | 0/6 | 0 | 0 |
| GuardRapid | 768 | 320.42 | 3120.9 | 3.5405 | 1.4952 | 6/6 | 560 | 0 |
| ShortOnly | 768 | 445.46 | 2244.9 | 2.5467 | 1.0755 | 0/6 | 0 | 0 |
| Q8Short | 768 | 229.13 | 4364.3 | 4.9511 | 2.0910 | 0/6 | 0 | 0 |


### Pooled measurements

Rates pool elapsed nanoseconds. Match counts use distinct starts. Corrections and replay count timed work.

| Mode | Output | μs/output | tok/s | × Dense | × TeamDense | Matched | Corrections | Replayed |
|---|---|---|---|---|---|---|---|---|
| Dense | 1536 | 1149.92 | 869.6 | 1.0000 | 0.4557 | 18/18 | 0 | 0 |
| TeamDense | 1536 | 523.97 | 1908.5 | 2.1946 | 1.0000 | 18/18 | 0 | 0 |
| TeamFine | 1536 | 305.69 | 3271.3 | 3.7618 | 1.7141 | 18/18 | 0 | 0 |
| Flash | 1536 | 70.76 | 14132.3 | 16.2510 | 7.4049 | 0/18 | 0 | 0 |
| Stage1 | 1536 | 72.66 | 13762.9 | 15.8262 | 7.2113 | 0/18 | 0 | 0 |
| Stage2 | 1536 | 78.19 | 12788.9 | 14.7062 | 6.7010 | 0/18 | 0 | 0 |
| Wave | 1536 | 74.02 | 13510.6 | 15.5361 | 7.0791 | 0/18 | 0 | 0 |
| Shuffle | 1536 | 72.55 | 13784.0 | 15.8505 | 7.2224 | 0/18 | 0 | 0 |
| Recover | 1536 | 78.27 | 12777.0 | 14.6925 | 6.6947 | 0/18 | 0 | 0 |
| Memory | 1536 | 83.04 | 12041.8 | 13.8471 | 6.3095 | 0/18 | 0 | 0 |
| Scout | 1536 | 97.23 | 10284.9 | 11.8268 | 5.3890 | 0/18 | 0 | 0 |
| Anchor | 1536 | 163.17 | 6128.8 | 7.0476 | 3.2113 | 0/18 | 0 | 0 |
| Late | 1536 | 287.1 | 3483.1 | 4.0053 | 1.8250 | 0/18 | 0 | 0 |
| GuardFlash | 1536 | 550.07 | 1817.9 | 2.0905 | 0.9525 | 18/18 | 1074 | 0 |
| GuardMemory | 1536 | 572.06 | 1748.1 | 2.0101 | 0.9159 | 18/18 | 1050 | 0 |
| Q8 | 1536 | 295.43 | 3384.9 | 3.8924 | 1.7736 | 7/18 | 0 | 0 |
| Pair | 1536 | 313.95 | 3185.2 | 3.6627 | 1.6690 | 17/18 | 0 | 0 |
| Hybrid | 1536 | 307.76 | 3249.3 | 3.7364 | 1.7025 | 12/18 | 0 | 0 |
| Replay | 1536 | 750.39 | 1332.6 | 1.5324 | 0.6983 | 18/18 | 0 | 934 |
| Stable | 1536 | 305.31 | 3275.4 | 3.7664 | 1.7162 | 17/18 | 0 | 0 |
| Front | 1536 | 313.68 | 3188.0 | 3.6659 | 1.6704 | 18/18 | 0 | 0 |
| Rapid | 1536 | 21.56 | 46387.8 | 53.3421 | 24.3058 | 0/18 | 0 | 0 |
| GuardRapid | 1536 | 331.27 | 3018.7 | 3.4713 | 1.5817 | 18/18 | 1098 | 0 |
| ShortOnly | 1536 | 466.8 | 2142.2 | 2.4634 | 1.1225 | 0/18 | 0 | 0 |
| Q8Short | 1536 | 231.04 | 4328.3 | 4.9771 | 2.2679 | 0/18 | 0 | 0 |

### Combined same-history diagnostics

| Method | Short | Full | Top 8 | Gained | Lost | Guarded |
|---|---|---|---|---|---|---|
| Flash | 231 | 235 | 498 | 4 | 0 | 768 |
| Stage1 | 238 | 242 | 502 | 4 | 0 | 768 |
| Stage2 | 238 | 242 | 503 | 4 | 0 | 768 |
| Wave | 244 | 248 | 502 | 4 | 0 | 768 |
| Shuffle | 243 | 247 | 498 | 4 | 0 | 768 |
| Recover | 248 | 252 | 512 | 4 | 0 | 768 |
| Memory | 243 | 247 | 511 | 4 | 0 | 768 |
| Scout | 254 | 258 | 525 | 4 | 0 | 768 |
| Anchor | 261 | 266 | 537 | 5 | 0 | 768 |
| Late | 338 | 347 | 611 | 9 | 0 | 768 |

Each row spans 768 positions. Gained and lost compare full vocabulary to the shortlist on that same estimated state. Guarded counts use the completed state.

### Extended agreement

The fixed order makes these timing numbers descriptive. Compare the primary rotated runs when ranking speed.

| Mode | Starts | Steps | Matched | tok/s | Failures |
|---|---|---|---|---|---|
| TeamDense | 66 | 4736 | 66 | 1975.2 |  |
| TeamFine | 66 | 4736 | 66 | 3199.9 |  |
| GuardRapid | 66 | 4736 | 66 | 2942.9 |  |
| Pair | 66 | 4736 | 64 | 3112.1 | long1, fresh4 |
| Front | 66 | 4736 | 66 | 3165.8 |  |
| Replay | 66 | 4736 | 66 | 1203.6 |  |

### Independent prompt processing

| Mode | Input IDs | Outputs | ms total | tok/s | Matches |
|---|---|---|---|---|---|
| TeamDense | 82 | 512 | 293.659 | 1743.5 | 8 |
| TeamFine | 82 | 512 | 178.327 | 2871.1 | 8 |
| Front | 82 | 512 | 166.751 | 3070.5 | 8 |
| GuardRapid | 82 | 512 | 183.152 | 2795.5 | 8 |

The numerator includes generated tokens only.
Front leads the session's eight-prompt aggregate.
The development archive reports 2,866.3 for Front and 2,812.9 for TeamFine.
The timing order has changed in other measurements.
Retain both pending a stronger comparison.

## 6. Next session

### Keep the budgets explicit

Use B = 869.6 tok/s for the TT10 Dense target math.
The paired threaded baseline is 1,908.5 tok/s.
A target factor F gives a time allowance of 1,000,000/(B F) microseconds per committed token.
The last column below assumes one sequential Rapid proposal per output at the unguarded measured rate.
It illustrates the budget pressure. Shared or overlapped execution changes that accounting.

| Goal | Dense target tok/s | Threaded target tok/s | Dense budget μs | Further × TeamFine | μs after Rapid |
|---|---|---|---|---|---|
| 10× | 8696 | 19085.0 | 115.0 | 2.66 | 93.44 |
| 20× | 17392 | 38170.0 | 57.5 | 5.32 | 35.94 |
| 50× | 43480 | 95425.0 | 23.0 | 13.29 | 1.44 |

### 10× · Preserve full model decisions

Reprice the TT10 attention, projection, feed-forward, head, synchronization and cache costs.
Earlier TT03 and TT08 profiles cannot be substituted for this timing.
The required reduction from TeamFine is about 62.4%.
If a component occupies less than this share, eliminating it alone cannot reach the target.
Prioritize reuse of common inputs, fewer synchronization points and lower packing overhead.
Do not assume fewer stored bytes make a kernel faster.
Compare with the existing fused and threaded controls.
Protect long1 and fresh4 when precision changes affect the cache.
Keep setup time and working memory beside steady-state rates.

### 20× · Price the verifier before training a better draft

For each round let C be the number of committed outputs.
Let D, V and R measure drafting, verification and rejection or bookkeeping time respectively.
Throughput is the sum of C divided by the sum of D + V + R in seconds.
An accepted prefix can be followed by a correction or a bonus only when the implementation actually emits it.
Stop at EOS and the remaining output cap.
Do not infer contiguous acceptance lengths from independent next-token percentages.

For illustration, four sequential Rapid proposals cost approximately 86.23 μs.
At the 20× Dense target, a round committing five outputs permits 287.49 μs total.
That leaves about 201.26 μs for validation and maintenance.
If only three outputs commit, about 86.26 μs remain.
This example assumes the bonus convention and ignores termination.
A verifier that already exceeds the budget with free perfect drafts cannot be rescued by a better predictor alone.
The older TT03 and TT04 measurements ruled out their own implementations.
They are not ceilings on all possible future kernels.

If sharing weight loads across positions, preserve causal attention within each proposed block.
Verify each position against the correct earlier proposed inputs.
Accept only the matching prefix.
Discard cache entries generated after the first wrong input.
Keep a correction pending until its cache representation is valid.
Record accepted prefix lengths and total elapsed time.
A prediction that reaches the right token with a corrupted cache is insufficient.

### 50× · Treat structure as a hypothesis

A possible representation is W = Σ aᵢ Bᵢ + R with reusable basis operations Bᵢ and correction R.
Count the cost of computing Bᵢx, combining results, applying Rx and reading extra data.
The residual must be sufficiently cheap on real tensors.
A small norm alone does not imply a cheap exact representation.
Compare a constrained frustum basis with a shuffled control, an unconstrained learned basis and a shared dense implementation.
Hold fit budget, number of coefficients and evaluation prompts constant.
Earlier K8DNZ conditional storage reductions relied on related source data.
Inference can use only information available before the next decision.
A stored residual against a future teacher answer would leak the answer.

A sufficient winner test is a lower bound for one score strictly greater than all competing upper bounds.
For estimated scores s and certified errors e, require s[w] − e[w] > max over j ≠ w of s[j] + e[j].
A learned confidence estimate alone is insufficient.
Preserve the scorer's tie rule and deterministic fallback.
The open challenge is propagating useful bounds across layers and future cache state without spending more than dense evaluation.
The current Rapid per-candidate cost leaves only about 1.44 μs for a sequential check at 50×.
There is no evidence that this requirement is achievable on the tested laptop.

### External compatibility

Hold tokenizer, input IDs, weights, precision, context, prompt processing and stop policy fixed.
Find the first unequal ID and replay its last common prefix.
Inspect the final top-two gap before collecting any larger trace.
If needed compare one layer boundary at a time, then isolate the first differing projection, normalization or cache write.
Distinguish rounding stored keys and values from changing the weight format.
Compare RawFloat and RawHalf within their shared adapter.
The TinyStories improvement from 1/6 to 4/6 belongs to that comparison.
The fast Rust path's 2/6 has a different arithmetic implementation.
SmolLM2 remained 3/6 on standard cases and 0/4 on long cases.
Resist tuning specifically to the known near ties.

### Promotion rules

- Record the exact model digest, compiler, worker count, source hash and target engine.
- Define the unit as operator, proposed token or committed output before reporting any speedup.
- Freeze all calibration artifacts before evaluating new prompts.
- Include every repair and rejected proposal in the measured time.
- Report decode separately from prefill and from startup.
- Keep full IDs and stop reasons for synthetic fixtures.
- Use an independent prompt set for confirmation after selecting a method.
- Retain only a small targeted regression for the behavior changed.
- Report a mismatch even if decoded text looks equivalent.
- Require a new matched external comparison before claiming an Ollama or llama.cpp speedup.
- Keep empirical agreement distinct from numerical proof.
- Do not claim generalization to sampled decoding, large models, GPUs or multi-user throughput.

### Suggested entry format for later sessions

Record the question, one controlled change, source revision, paired baseline and configuration.
Record the frozen evidence path and explicit denominator for each aggregate.
Report the first discrepancy, its prefix and whether the cache was rebuilt.
State the numerical result, what it establishes and what remains unknown.
Close with a keep, revise or retire decision and the cheapest observation that could change it.

## 7. Historical measurement ledger

These are selected original records for checking the narrative against the archived data.
The run name matters. Earlier packaged measurements and local installer launches use different timing samples.
Legacy output labels and units are retained verbatim.

### 

Recorded in `evidence/pilot.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
designed_field shape=768x128 waves=16 bends=424 dense_products=98304 direct_products=1992 scores_equal=768
vocab output.weight role=explicit shape=32000x288 offset=5912288 unique=15072 raw=9792000 packed_plus_map=4676032 dot_checks=32000
layers matrices=42 bytes=3359232 repeat_rows=0
q4_0 blocks=186624 mask_checks=186624 dyadic_sum=94920954032 same_col_code_repeats=0 knots=5332470/5598720 sparse_winners=0
fit gate0_dev codes=1024 simple=[2898, 2898, 2894] wave=[2877, 2865, 2860] perm=[2908, 2891, 2870] k4_nz=908 k4_max=9 k4_num_nz=1024 k4_terms=18 k4_bytes_est=1986 raw=576
fit gate0_check codes=1024 simple=[2831, 2843, 2824] wave=[2816, 2815, 2798] perm=[2798, 2771, 2786] k4_nz=901 k4_max=10 k4_num_nz=1024 k4_terms=24 k4_bytes_est=2002 raw=576
fit gate5 codes=98304 simple=[271266, 270986, 270122] wave=[268697, 267146, 265889] perm=[269001, 267388, 266420] k4_nz=86705 k4_max=10 k4_num_nz=98274 k4_terms=2154 k4_bytes_est=191860 raw=55296
vocab token_embd.weight role=possible_tied shape=49152x576 offset=1785952 unique=49141 raw=30081024 packed_plus_map=30172596 dot_checks=49152
layers matrices=210 bytes=73446912 repeat_rows=0
fit smol_gate0_window codes=98304 simple=[269537, 269105, 268250] wave=[267376, 265749, 264530] perm=[267215, 265538, 264689] k4_nz=86306 k4_max=11 k4_num_nz=98278 k4_terms=2083 k4_bytes_est=190707 raw=55296
```


### tt01

Recorded in `evidence/tt01/result.txt`.

```text
TinyStories | Rust CPU, 1 thread | 960 tokens per mode | 6144000 scores bit-equal | IDs and stops PASS
full 318.06 tok/s | reuse 382.47 tok/s | 1.203x | 10x goal 3180.62 tok/s | head setup 25.09 ms
```


### tt02 · single

Recorded in `evidence/tt02/single/result.txt`.

```text
TinyStories | Rust CPU, 1 thread | 576 tokens per mode | 6144000 scores bit-equal | IDs and stops PASS
TT01 385.89 tok/s | TT02 465.98 tok/s | 1.208x | head setup 24.74 ms
```


### tt02 · four

Recorded in `evidence/tt02/four/result.txt`.

```text
TinyStories | Rust CPU, TT01 serial vs TT02 4 partitions | 576 tokens per mode | 6144000 scores bit-equal | IDs and stops PASS
TT01 389.51 tok/s | TT02 647.75 tok/s | 1.663x | head setup 20.25 ms
```


### tt03 · results

Recorded in `history/tt03/results/result.txt`.

```text
TT03 setup including second decoder 15.05 ms
story TT02 672.21 fused 830.99 TT03 878.31
forest TT02 672.42 fused 780.07 TT03 882.64
boy decision 2 | logit(was)-logit(had) = 0.0203438
boy TT02 675.07 fused 811.10 TT03 832.70
576 tokens/arm | TT02 673.23 fused 806.84 TT03 863.95 tok/s | 1.283x | 6144000 scores bit-equal + IDs PASS
Separate TT03 profile (us/token) body 975.7 head+pick 173.6
```


### tt04 · launch.XEreoJ

Recorded in `evidence/tt04/launch.XEreoJ/summary.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
Exact 768 tokens/arm | TT03 807.7 fast-pick 831.2 byte-body 859.4 suffix 676.5 tok/s | 6144000 bit-equal scores + IDs PASS
Paired median vs TT03 1.014x / 1.048x / 0.817x | suffix accepted 16/320 in 44 rounds | boy gap 0.020344
Body +2612736 bytes, setup 16.2 ms | free incumbent rows excludable after 0/6/8 blocks 0.00% / 75.49% / 99.96%
Ideal m=16 only | previous 1.818x joint 1.972x vs serial | joint 10x budget -8.53 ms | rollback PASS
Field | 384 calibration positions | fresh two-group update error and changed IDs
L0 | best pair 75.8% 10/48 | mapped+repair 72.9% 16/48 | PCA+repair 73.0% 19/48
L5 | best pair 74.3% 15/48 | mapped+repair 55.5% 21/48 | PCA+repair 55.2% 20/48
L2 | best pair 82.9% 10/48 | mapped+repair 83.5% 10/48 | PCA+repair 83.5% 10/48
tiny | row savings estimate with map 42.52% of matrix bytes | aligned duplicate body codes 0/186624
smol | row savings estimate with map 0.00% of matrix bytes | aligned duplicate body codes 0/2592000
FFN operator only | dense 84.27 vs mapped+2 17.38 us | approximate, excluded from decode
Native boy after 15 IDs | next 750 vs Rust 471
SmolLM2 native screen | ngram 155 / stock 141 tok/s, IDs match
```


### tt05 · launch.eFBLva

Recorded in `evidence/tt05/launch.eFBLva/summary.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
FFN alone, 6 layers | dense 87.09 mapped+2 18.44 us | 4.72x | extra arrays 8066616 B for five banks
Calibration + fits + operator screen 2.56s
Mode         tok/s  pooled  median  same-prefix IDs  identical replies   blank  loop
dense        829.8  1.000x  1.000x  192/192          6/6                 0      0
mapped2      1153.0  1.389x  1.405x  38/192           0/6                 1      2
mapped0      1369.0  1.650x  1.702x  25/192           0/6                 0      4
mapped6      882.0  1.063x  1.071x  50/192           0/6                 0      1
middle2      997.0  1.202x  1.214x  65/192           0/6                 0      0
last2        803.6  0.968x  1.024x  131/192          0/6                 0      2
orbit2       996.1  1.200x  1.424x  18/192           0/6                 0      5
shuffle2     983.1  1.185x  1.367x  19/192           0/6                 0      6
signed2      934.5  1.126x  1.347x  36/192           0/6                 0      4
pca2         1057.2  1.274x  1.396x  38/192           0/6                 0      3
verified4    183.5  0.221x  0.241x  draft 114/1797   6/6                 0      0
Dense and verified4 IDs PASS | all other arms approximate
```


### tt06 · launch.GSvWEq

Recorded in `evidence/tt06/launch.GSvWEq/summary.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
Q4 panel roundtrip PASS | 3732480 B | setup 14.6 ms | calibration 1024 decisions in 2.10s
TT05 | dense profile body 979.6 head 177.5 us/decision | 5x 4636 13x 12053 tok/s
mode         tok/s  ratio  median   IDs or accepted   replies blank loop
dense        927.1 1.000x 1.000x   192/192           6/6     0     0
tile        1003.3 1.082x 1.053x   192/192           6/6     0     0
q8          1431.3 1.544x 1.531x   190/192           4/6     0     0
residual    1382.8 1.491x 1.445x   192/192           6/6     0     0
short       1087.9 1.173x 1.168x   179/192           0/6     0     0
q8short     1828.8 1.973x 1.941x   177/192           0/6     0     0
scout       8288.5 8.940x 8.685x   62/192            0/6     0     3
guard       1108.8 1.196x 1.163x   192/192           6/6     0     0
lookup      1033.1 1.114x 1.096x   192/192           6/6     0     0
flash      13635.5 14.707x 14.588x   62/192            0/6     0     4
fine        1343.8 1.449x 1.406x   192/192           6/6     0     0
suffix       740.6 0.799x 0.770x   draft 72/471      6/6     0     0
field        782.0 0.843x 0.804x   draft 84/417      6/6     0     0
scoutVerify   512.4 0.553x 0.531x   draft 171/1140    6/6     0     0
flashVerify   537.8 0.580x 0.574x   draft 174/1140    6/6     0     0
new | dense profile body 970.2 head 172.8 us/decision | 5x 4806 13x 12494 tok/s
mode         tok/s  ratio  median   IDs or accepted   replies blank loop
dense        961.1 1.000x 1.000x   192/192           6/6     0     0
tile         998.7 1.039x 1.038x   192/192           6/6     0     0
q8          1436.0 1.494x 1.495x   189/192           3/6     0     0
residual    1404.3 1.461x 1.435x   192/192           6/6     0     0
short       1079.1 1.123x 1.148x   171/192           0/6     0     0
q8short     1887.4 1.964x 1.933x   168/192           0/6     0     0
scout       8432.3 8.774x 8.568x   60/192            0/6     0     4
guard       1126.3 1.172x 1.187x   192/192           6/6     0     0
lookup      1008.2 1.049x 1.079x   192/192           6/6     0     0
flash      14087.1 14.657x 14.498x   61/192            0/6     0     4
fine        1336.2 1.390x 1.384x   192/192           6/6     0     0
suffix       763.4 0.794x 0.798x   draft 75/426      6/6     0     0
field        826.3 0.860x 0.857x   draft 90/333      6/6     0     0
scoutVerify   525.1 0.546x 0.549x   draft 171/1119    6/6     0     0
flashVerify   568.7 0.592x 0.575x   draft 174/1122    6/6     0     0
long | dense 772.4 residual 1155.2 tok/s 1.496x | 511/512 IDs | 7/8 replies | 0 retries
long | dense 772.4 guard 995.4 tok/s 1.289x | 511/512 IDs | 7/8 replies | 35 retries
long | dense 772.4 fine 1174.8 tok/s 1.521x | 512/512 IDs | 8/8 replies | 0 retries
extra | dense 860.8 residual 1206.1 tok/s 1.401x | 512/512 IDs | 8/8 replies | 0 retries
extra | dense 860.8 guard 1026.0 tok/s 1.192x | 512/512 IDs | 8/8 replies | 43 retries
extra | dense 860.8 fine 1192.5 tok/s 1.385x | 512/512 IDs | 8/8 replies | 0 retries
final | dense 877.0 residual 1231.8 tok/s 1.405x | 512/512 IDs | 8/8 replies | 0 retries
final | dense 877.0 guard 842.2 tok/s 0.960x | 512/512 IDs | 8/8 replies | 42 retries
final | dense 877.0 fine 1220.4 tok/s 1.391x | 512/512 IDs | 8/8 replies | 0 retries
TT06 ID checks PASS | dense, tile, lookup and verified paths | all other modes approximate
```


### tt07 · launch.fb5ecb

Recorded in `evidence/tt07/launch.fb5ecb/summary.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
Teacher calibration 1024 steps | 16 starts | tables frozen
TinyStories | 3732480 B packed | setup and calibration 2.87s
short | 12 starts | 384 decisions | 5x 3772 13x 9808 tok/s
mode           tok/s   pooled median    IDs or drafts   replies loops
Dense          754.4  1.000x 1.000x   384/384         12/12   0
Fine          1217.0  1.613x 1.444x   384/384         12/12   0
Reuse         1166.6  1.546x 1.364x   384/384         12/12   0
Hierarchy     1179.6  1.564x 1.395x   384/384         12/12   0
Adaptive      1167.3  1.547x 1.373x   384/384         12/12   0
TeamBase      1131.1  1.499x 1.354x   384/384         12/12   0
TeamTile      1226.5  1.626x 1.479x   384/384         12/12   0
TeamDense     1303.6  1.728x 1.582x   384/384         12/12   0
TeamFine      1770.0  2.346x 2.132x   384/384         12/12   0
TeamPair      1988.6  2.636x 2.321x   384/384         12/12   0
TeamQ8        2105.4  2.791x 2.517x   379/384         7/12   0
Cert           723.2  0.959x 0.855x   384/384         12/12   0
Lookup         902.1  1.196x 1.069x   384/384         12/12   0
Flash        13160.7  17.445x 15.819x   123/384         0/12   8
Stage1       12002.3  15.909x 14.264x   126/384         0/12   8
Stage2       11794.9  15.634x 13.501x   124/384         0/12   8
Anchor        4228.2  5.604x 4.929x   133/384         0/12   1
Wave         12409.7  16.449x 14.239x   124/384         0/12   9
Shuffle      12406.3  16.445x 14.539x   126/384         0/12   7
Recover      11843.2  15.698x 13.628x   127/384         0/12   8
Verified       527.1  0.699x 0.604x   366/2208        12/12   0
TeamVerify     604.6  0.801x 0.708x   366/2208        12/12   0
TeamFlash    15354.8  20.353x 18.277x   123/384         0/12   8
Cert | 16.78% of head blocks omitted including fallback work
Long includes long, extra and final
long | 24 starts | 1536 decisions | 5x 4355 13x 11324 tok/s
mode           tok/s   pooled median    IDs or drafts   replies loops
Dense          871.0  1.000x 1.000x   1536/1536       24/24   2
Fine          1189.2  1.365x 1.361x   1536/1536       24/24   2
Reuse         1133.7  1.302x 1.303x   1536/1536       24/24   2
Hierarchy     1160.4  1.332x 1.315x   1535/1536       23/24   3
Adaptive      1138.2  1.307x 1.297x   1535/1536       23/24   3
TeamBase      1122.4  1.289x 1.306x   1536/1536       24/24   2
TeamTile      1248.8  1.434x 1.514x   1536/1536       24/24   2
TeamDense     1359.5  1.561x 1.561x   1536/1536       24/24   2
TeamFine      1654.2  1.899x 1.941x   1536/1536       24/24   2
TeamPair      1827.9  2.099x 2.098x   1535/1536       23/24   2
TeamQ8        1898.5  2.180x 2.192x   1508/1536       6/24   0
fresh | 8 starts | 768 decisions | 5x 3678 13x 9562 tok/s
mode           tok/s   pooled median    IDs or drafts   replies loops
Dense          735.5  1.000x 1.000x   768/768         8/8   1
Fine           951.3  1.293x 1.396x   768/768         8/8   1
Reuse          934.7  1.271x 1.305x   768/768         8/8   1
Hierarchy      931.2  1.266x 1.273x   768/768         8/8   1
Adaptive       970.8  1.320x 1.341x   768/768         8/8   1
TeamBase       924.9  1.257x 1.263x   768/768         8/8   1
TeamTile       994.6  1.352x 1.459x   768/768         8/8   1
TeamDense     1045.0  1.421x 1.444x   768/768         8/8   1
TeamFine      1375.5  1.870x 1.887x   768/768         8/8   1
TeamPair      1405.6  1.911x 1.893x   768/768         8/8   1
TeamQ8        1412.6  1.921x 1.941x   759/768         2/8   2
Overall | 44 starts | 2688 positions | Dense 797.3 | TT06 Fine 1134.8 tok/s
Dense arithmetic | TeamDense 1257.5 tok/s | 1.577x dense | 1.108x TT06 Fine
All replies and IDs matched | TeamFine 1616.7 tok/s | 2.028x dense | 1.425x TT06 Fine
H SmolLM2-135M | 30 layers | raw completions | setup and checks 0.99s
H Dense     61.82 tok/s 1.000x | 64 outputs | 4/4 replies
H Residual  65.11 tok/s 1.053x | 64 outputs | 4/4 replies
H Fine      62.45 tok/s 1.010x | 64 outputs | 4/4 replies
H TeamBase  92.98 tok/s 1.504x | 64 outputs | 4/4 replies
H TeamPair  96.19 tok/s 1.556x | 64 outputs | 4/4 replies
H TeamQ8    98.49 tok/s 1.593x | 64 outputs | 1/4 replies
TT07 complete | dense controls and verified replies passed | approximate modes are empirical
```


### tt08 · launch.jMcyjf

Recorded in `evidence/tt08/launch.jMcyjf/summary.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
Frozen tables | 1.31s setup including 45.7ms bound construction
TT07 suite | 44 prompts | tok/s | vs paired control | head us/step | rows skipped | dense replies
TeamDense    1278.3   1.000x (median 1.000x)    147.5      0.0%     44/44
BoundDense   1459.5   1.142x (median 1.129x)     72.5     41.6%     44/44
TeamFine     1697.9   1.000x (median 1.000x)    133.4      0.0%     44/44
BoundFine    1955.2   1.152x (median 1.147x)     68.3     41.6%     44/44
New 112-token cap | 8 prompts | tok/s | vs paired control | head us/step | rows skipped | dense replies
TeamDense    1117.9   1.000x (median 1.000x)    145.3      0.0%     8/8
BoundDense   1232.5   1.102x (median 1.095x)     73.2     41.4%     8/8
TeamFine     1330.9   1.000x (median 1.000x)    143.1      0.0%     8/8
BoundFine    1526.8   1.147x (median 1.128x)     71.4     41.4%     8/8
Combined | 52 prompts | tok/s | vs paired control | head us/step | rows skipped | dense replies
TeamDense    1234.0   1.000x (median 1.000x)    146.9      0.0%     52/52
BoundDense   1395.3   1.131x (median 1.126x)     72.7     41.5%     52/52
TeamFine     1588.4   1.000x (median 1.000x)    135.8      0.0%     52/52
BoundFine    1827.1   1.150x (median 1.145x)     69.1     41.5%     52/52
PASS | 7168 paired decisions across both bodies | 108036096 row checks | 44868608 omitted rows audited
```


### tt09

Recorded in `evidence/tt09/summary.txt`.

```text
fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard
Tiny | 1.24s setup | 60 starts | 884736 B extra striped keys
BoundDense       1319.6 tok/s | control | dense 60/60
StripeDense      1694.8 tok/s | 1.284x median 1.311x faster 54/60 | dense 60/60
BoundFine        1722.3 tok/s | control | dense 60/60
StripeFine       2866.5 tok/s | 1.664x median 1.612x faster 60/60 | dense 60/60
TeamStripeFine   3108.9 tok/s | 1.805x median 1.750x faster 59/60 | dense 60/60
TeamDirectFine   3096.9 tok/s | 1.798x median 1.693x faster 59/60 | dense 60/60
TeamStripeDense  1812.8 tok/s | 1.374x median 1.346x faster 56/60 | dense 60/60
Tiny | 1200 state + new KV + full head audits, 3 frozen prefixes
tiny | optimistic row exclusions | norm=0.00% spiral=0.00% shuffled=0.00% mean=0.00% paired=0.00% learned=0.00% (0.07s probe)
Smol | 1.25s setup (386 ms layouts) | matrix bytes 184909824 / 157925376 / 128646144 | 107937792 symmetric weights
TeamBase           96.5 tok/s | control | dense 12/12
SymByte           100.2 tok/s | 1.039x median 1.037x faster 10/12 | dense 12/12
SplitFive          94.6 tok/s | 0.980x median 0.973x faster 4/12 | dense 12/12
Smol | 196608 score positions checked bitwise per candidate + KV + hidden
smol | optimistic row exclusions | norm=0.00% spiral=0.00% shuffled=0.00% mean=0.00% paired=0.00% learned=0.00% (0.43s probe)
```


### tt09 · long

Recorded in `evidence/tt09/long/summary.txt`.

```text
LongSymByte        78.4 tok/s | control | dense 4/4
GroupSerial        92.8 tok/s | 1.184x median 1.155x faster 4/4 | dense 4/4
GroupTeam         100.6 tok/s | 1.283x median 1.245x faster 4/4 | dense 4/4
Long | 8 final state audits | reference column uses the extended SymByte control
```


### tt09

Recorded in `evidence/tt09/session-server.txt`.

```text
llama.cpp smol standard | 6 starts | 107.8 server tok/s | SplitFive 3/6, SymByte 3/6, TeamBase 3/6 | first mismatch {"case":"smol0","mode":"TeamBase","matched":false,"first":{"position":15,"native":4147,"rust":4957}}
llama.cpp smol long | 4 starts | 128.7 server tok/s | GroupSerial 0/4, GroupTeam 0/4, LongSymByte 0/4 | first mismatch {"case":"long0","mode":"LongSymByte","matched":false,"first":{"position":15,"native":4147,"rust":4957}}
llama.cpp tiny standard | 6 starts | 1007 server tok/s | BoundDense 2/6, BoundFine 2/6, StripeDense 2/6, StripeFine 2/6, TeamDirectFine 2/6, TeamStripeDense 2/6, TeamStripeFine 2/6 | first mismatch {"case":"boy","mode":"BoundDense","matched":false,"first":{"position":2,"native":750,"rust":471}}
```


## 8. Paired timing and divergence atlas

Each table combines two timed trials for each prompt.
The two rate columns expose order sensitivity.
The pooled rate uses total outputs over total time.
The last column is the first changed position against Dense, numbered from one.
A dash means IDs and stop agreed.
A fast row with an early mismatch describes a different continuation.
A timing comparison on such a row is a draft diagnostic only.

### story · old · 12 input IDs · 32 cap

Input IDs `1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 849.0 | 957.1 | 899.8 | 0 | 0 | — |
| TeamDense | 1997.9 | 2068.1 | 2032.4 | 0 | 0 | — |
| TeamFine | 3424.1 | 3299.8 | 3360.8 | 0 | 0 | — |
| Flash | 14214.9 | 15816.3 | 14972.9 | 0 | 0 | 3 |
| Stage1 | 14770.5 | 15000.6 | 14884.7 | 0 | 0 | 1 |
| Stage2 | 13799.1 | 13927.7 | 13863.1 | 0 | 0 | 3 |
| Wave | 14841.9 | 14813.7 | 14827.8 | 0 | 0 | 1 |
| Shuffle | 11768.0 | 14802.6 | 13112.0 | 0 | 0 | 3 |
| Recover | 13855.7 | 13672.0 | 13763.2 | 0 | 0 | 3 |
| Memory | 9917.9 | 13541.7 | 11449.9 | 0 | 0 | 3 |
| Scout | 10466.2 | 11322.2 | 10877.4 | 0 | 0 | 1 |
| Anchor | 6404.4 | 6474.7 | 6439.4 | 0 | 0 | 3 |
| Late | 3546.0 | 3697.0 | 3619.9 | 0 | 0 | 3 |
| GuardFlash | 1903.1 | 1939.0 | 1920.9 | 42 | 0 | — |
| GuardMemory | 1823.0 | 1831.2 | 1827.1 | 40 | 0 | — |
| Q8 | 3536.9 | 3679.7 | 3606.9 | 0 | 0 | — |
| Pair | 3417.6 | 3391.1 | 3404.3 | 0 | 0 | — |
| Hybrid | 3411.9 | 3547.8 | 3478.5 | 0 | 0 | — |
| Replay | 2122.5 | 2088.4 | 2105.3 | 0 | 0 | — |
| Stable | 3465.7 | 3545.3 | 3505.0 | 0 | 0 | — |
| Front | 3351.0 | 3482.1 | 3415.3 | 0 | 0 | — |
| Rapid | 48153.9 | 51687.9 | 49858.3 | 0 | 0 | 2 |
| GuardRapid | 3165.5 | 2957.1 | 3057.7 | 46 | 0 | — |
| ShortOnly | 2288.6 | 2241.8 | 2265.0 | 0 | 0 | 12 |
| Q8Short | 4275.1 | 4274.9 | 4275.0 | 0 | 0 | 12 |


### forest · old · 11 input IDs · 32 cap

Input IDs `1, 3118, 2462, 29892, 297, 278, 13569, 29892, 263, 2217, 11203`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 903.5 | 957.2 | 929.5 | 0 | 0 | — |
| TeamDense | 2035.2 | 2132.5 | 2082.7 | 0 | 0 | — |
| TeamFine | 3443.5 | 3329.4 | 3385.5 | 0 | 0 | — |
| Flash | 15876.8 | 16206.4 | 16039.9 | 0 | 0 | 1 |
| Stage1 | 14555.4 | 15162.1 | 14852.6 | 0 | 0 | 2 |
| Stage2 | 14154.1 | 14115.6 | 14134.8 | 0 | 0 | 1 |
| Wave | 15015.1 | 15121.8 | 15068.3 | 0 | 0 | 2 |
| Shuffle | 14903.8 | 10422.3 | 12266.5 | 0 | 0 | 2 |
| Recover | 14185.2 | 12698.2 | 13400.6 | 0 | 0 | 1 |
| Memory | 14318.1 | 14088.6 | 14202.4 | 0 | 0 | 1 |
| Scout | 10635.0 | 10720.2 | 10677.4 | 0 | 0 | 2 |
| Anchor | 6641.0 | 6561.0 | 6600.8 | 0 | 0 | 1 |
| Late | 3762.2 | 3816.5 | 3789.2 | 0 | 0 | 2 |
| GuardFlash | 1847.3 | 1905.2 | 1875.8 | 42 | 0 | — |
| GuardMemory | 1876.4 | 1801.7 | 1838.3 | 44 | 0 | — |
| Q8 | 3726.1 | 3594.8 | 3659.2 | 0 | 0 | — |
| Pair | 3500.7 | 3521.8 | 3511.2 | 0 | 0 | — |
| Hybrid | 3275.6 | 3544.9 | 3404.9 | 0 | 0 | — |
| Replay | 1019.1 | 1210.0 | 1106.4 | 0 | 44 | — |
| Stable | 2485.5 | 3573.7 | 2931.9 | 0 | 0 | — |
| Front | 2135.3 | 3196.0 | 2560.1 | 0 | 0 | — |
| Rapid | 45469.5 | 52335.6 | 48661.6 | 0 | 0 | 1 |
| GuardRapid | 2084.8 | 3097.9 | 2492.3 | 42 | 0 | — |
| ShortOnly | 1442.1 | 2307.2 | 1774.8 | 0 | 0 | 3 |
| Q8Short | 3511.0 | 4333.2 | 3879.0 | 0 | 0 | 3 |


### boy · old · 14 input IDs · 32 cap

Input IDs `1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 8023, 4257, 4335, 29889`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 344.9 | 902.2 | 499.0 | 0 | 0 | — |
| TeamDense | 441.3 | 2088.9 | 728.7 | 0 | 0 | — |
| TeamFine | 2534.6 | 2781.2 | 2652.2 | 0 | 0 | — |
| Flash | 13547.9 | 13274.5 | 13409.8 | 0 | 0 | 1 |
| Stage1 | 10452.7 | 13080.2 | 11619.8 | 0 | 0 | 1 |
| Stage2 | 10780.4 | 10216.1 | 10490.7 | 0 | 0 | 1 |
| Wave | 9181.9 | 11083.6 | 10043.5 | 0 | 0 | 1 |
| Shuffle | 12975.3 | 12983.6 | 12979.4 | 0 | 0 | 1 |
| Recover | 13420.1 | 10541.9 | 11808.1 | 0 | 0 | 1 |
| Memory | 13328.3 | 4505.7 | 6734.7 | 0 | 0 | 1 |
| Scout | 10144.5 | 7506.6 | 8628.4 | 0 | 0 | 1 |
| Anchor | 5954.2 | 5897.4 | 5925.6 | 0 | 0 | 1 |
| Late | 3622.6 | 3621.0 | 3621.8 | 0 | 0 | 1 |
| GuardFlash | 1909.0 | 1937.1 | 1922.9 | 46 | 0 | — |
| GuardMemory | 1774.1 | 1817.0 | 1795.3 | 48 | 0 | — |
| Q8 | 2145.2 | 3583.5 | 2683.8 | 0 | 0 | 2 |
| Pair | 3083.2 | 3480.0 | 3269.6 | 0 | 0 | — |
| Hybrid | 3489.2 | 3510.6 | 3499.8 | 0 | 0 | — |
| Replay | 1969.3 | 2047.9 | 2007.8 | 0 | 4 | — |
| Stable | 3442.4 | 3505.4 | 3473.6 | 0 | 0 | — |
| Front | 3475.0 | 3355.3 | 3414.1 | 0 | 0 | — |
| Rapid | 49927.6 | 47990.0 | 48939.6 | 0 | 0 | 1 |
| GuardRapid | 2724.5 | 2983.8 | 2848.3 | 48 | 0 | — |
| ShortOnly | 1201.9 | 2280.4 | 1574.1 | 0 | 0 | 12 |
| Q8Short | 3073.2 | 4293.8 | 3582.4 | 0 | 0 | 2 |


### dog · old · 7 input IDs · 32 cap

Input IDs `1, 450, 11203, 3512, 304, 278, 4094`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 972.8 | 967.0 | 969.9 | 0 | 0 | — |
| TeamDense | 2124.9 | 1993.8 | 2057.2 | 0 | 0 | — |
| TeamFine | 3183.3 | 2516.1 | 2810.7 | 0 | 0 | — |
| Flash | 9133.3 | 16351.7 | 11720.3 | 0 | 0 | 1 |
| Stage1 | 12068.7 | 12048.6 | 12058.6 | 0 | 0 | 1 |
| Stage2 | 12246.4 | 11032.2 | 11607.6 | 0 | 0 | 1 |
| Wave | 11542.5 | 9991.2 | 10711.0 | 0 | 0 | 1 |
| Shuffle | 15573.8 | 16349.2 | 15952.1 | 0 | 0 | 1 |
| Recover | 14857.9 | 15251.3 | 15052.0 | 0 | 0 | 1 |
| Memory | 14696.3 | 14922.8 | 14808.6 | 0 | 0 | 1 |
| Scout | 11708.8 | 11950.1 | 11828.2 | 0 | 0 | 1 |
| Anchor | 6576.8 | 6904.6 | 6736.7 | 0 | 0 | 1 |
| Late | 3813.6 | 3857.2 | 3835.3 | 0 | 0 | 1 |
| GuardFlash | 1860.0 | 1898.7 | 1879.2 | 46 | 0 | — |
| GuardMemory | 1823.6 | 1806.1 | 1814.8 | 46 | 0 | — |
| Q8 | 3370.1 | 3596.6 | 3479.7 | 0 | 0 | — |
| Pair | 3537.6 | 3469.8 | 3503.4 | 0 | 0 | — |
| Hybrid | 3584.7 | 3568.5 | 3576.6 | 0 | 0 | 1 |
| Replay | 1274.8 | 1275.3 | 1275.0 | 0 | 46 | — |
| Stable | 3444.7 | 3443.4 | 3444.0 | 0 | 0 | — |
| Front | 3477.7 | 3493.3 | 3485.5 | 0 | 0 | — |
| Rapid | 53688.9 | 50689.9 | 52146.3 | 0 | 0 | 1 |
| GuardRapid | 3210.7 | 3200.0 | 3205.4 | 46 | 0 | — |
| ShortOnly | 2341.5 | 1929.8 | 2115.8 | 0 | 0 | 28 |
| Q8Short | 4468.1 | 4477.1 | 4472.6 | 0 | 0 | 28 |


### friend · old · 7 input IDs · 32 cap

Input IDs `1, 1619, 2217, 5121, 750, 263, 2654`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 988.5 | 980.9 | 984.7 | 0 | 0 | — |
| TeamDense | 2152.7 | 2086.6 | 2119.2 | 0 | 0 | — |
| TeamFine | 3386.5 | 3492.5 | 3438.7 | 0 | 0 | — |
| Flash | 16250.2 | 16746.8 | 16494.8 | 0 | 0 | 1 |
| Stage1 | 15974.7 | 16145.6 | 16059.7 | 0 | 0 | 1 |
| Stage2 | 14728.4 | 14865.9 | 14796.8 | 0 | 0 | 1 |
| Wave | 16119.9 | 15990.9 | 16055.2 | 0 | 0 | 1 |
| Shuffle | 15464.5 | 15746.2 | 15604.1 | 0 | 0 | 1 |
| Recover | 15292.0 | 14832.4 | 15058.7 | 0 | 0 | 1 |
| Memory | 15064.3 | 14501.6 | 14777.6 | 0 | 0 | 1 |
| Scout | 11022.6 | 11297.0 | 11158.1 | 0 | 0 | 1 |
| Anchor | 7050.9 | 7088.6 | 7069.7 | 0 | 0 | 1 |
| Late | 3942.6 | 4075.2 | 4007.8 | 0 | 0 | 1 |
| GuardFlash | 1904.7 | 1878.8 | 1891.7 | 50 | 0 | — |
| GuardMemory | 1874.7 | 1732.8 | 1801.0 | 44 | 0 | — |
| Q8 | 3498.2 | 3650.1 | 3572.6 | 0 | 0 | 20 |
| Pair | 3481.7 | 3484.7 | 3483.2 | 0 | 0 | — |
| Hybrid | 3656.7 | 3566.5 | 3611.0 | 0 | 0 | 20 |
| Replay | 1146.0 | 1158.9 | 1152.4 | 0 | 60 | — |
| Stable | 3387.9 | 3558.5 | 3471.1 | 0 | 0 | — |
| Front | 3304.1 | 3427.2 | 3364.5 | 0 | 0 | — |
| Rapid | 52084.9 | 51181.6 | 51629.3 | 0 | 0 | 1 |
| GuardRapid | 3163.2 | 3193.3 | 3178.2 | 50 | 0 | — |
| ShortOnly | 2335.8 | 2314.6 | 2325.1 | 0 | 0 | 21 |
| Q8Short | 4545.7 | 4482.2 | 4513.7 | 0 | 0 | 20 |


### night · old · 7 input IDs · 32 cap

Input IDs `1, 3118, 11220, 4646, 278, 6635, 471`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 661.2 | 969.6 | 786.2 | 0 | 0 | — |
| TeamDense | 1384.5 | 2082.3 | 1663.2 | 0 | 0 | — |
| TeamFine | 3438.6 | 3407.1 | 3422.8 | 0 | 0 | — |
| Flash | 16004.0 | 17754.2 | 16833.8 | 0 | 0 | 1 |
| Stage1 | 12971.8 | 16543.6 | 14541.6 | 0 | 0 | 1 |
| Stage2 | 14912.4 | 15490.5 | 15196.0 | 0 | 0 | 1 |
| Wave | 15373.5 | 16733.2 | 16024.5 | 0 | 0 | 1 |
| Shuffle | 15698.3 | 16350.2 | 16017.6 | 0 | 0 | 1 |
| Recover | 14823.2 | 14646.6 | 14734.4 | 0 | 0 | 1 |
| Memory | 14742.7 | 14369.2 | 14553.6 | 0 | 0 | 1 |
| Scout | 11570.2 | 10927.9 | 11239.9 | 0 | 0 | 1 |
| Anchor | 7055.6 | 6900.9 | 6977.4 | 0 | 0 | 1 |
| Late | 4049.2 | 3894.4 | 3970.3 | 0 | 0 | 3 |
| GuardFlash | 1915.5 | 1628.4 | 1760.3 | 34 | 0 | — |
| GuardMemory | 1824.4 | 1108.3 | 1378.9 | 32 | 0 | — |
| Q8 | 3728.9 | 2618.9 | 3076.9 | 0 | 0 | — |
| Pair | 3486.3 | 1803.3 | 2377.0 | 0 | 0 | — |
| Hybrid | 3568.8 | 2928.4 | 3217.1 | 0 | 0 | — |
| Replay | 1479.9 | 1104.3 | 1264.8 | 0 | 34 | — |
| Stable | 3485.9 | 2316.2 | 2783.2 | 0 | 0 | — |
| Front | 3468.5 | 3165.7 | 3310.2 | 0 | 0 | — |
| Rapid | 48859.1 | 50751.8 | 49787.5 | 0 | 0 | 1 |
| GuardRapid | 2981.9 | 3090.0 | 3035.0 | 36 | 0 | — |
| ShortOnly | 1507.0 | 2336.2 | 1832.1 | 0 | 0 | 13 |
| Q8Short | 4091.8 | 4515.5 | 4293.2 | 0 | 0 | 13 |


### morning · old · 7 input IDs · 32 cap

Input IDs `1, 450, 6635, 322, 278, 11203, 3512`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 966.4 | 976.2 | 971.3 | 0 | 0 | — |
| TeamDense | 2139.2 | 2117.9 | 2128.5 | 0 | 0 | — |
| TeamFine | 3471.2 | 3199.9 | 3330.0 | 0 | 0 | — |
| Flash | 17602.3 | 17282.2 | 17440.8 | 0 | 0 | 1 |
| Stage1 | 15592.8 | 16513.4 | 16039.9 | 0 | 0 | 1 |
| Stage2 | 14965.6 | 15334.7 | 15147.9 | 0 | 0 | 1 |
| Wave | 16046.4 | 16072.1 | 16059.3 | 0 | 0 | 1 |
| Shuffle | 15681.7 | 16400.5 | 16033.0 | 0 | 0 | 1 |
| Recover | 14878.7 | 15226.7 | 15050.7 | 0 | 0 | 1 |
| Memory | 13304.5 | 14920.7 | 14066.3 | 0 | 0 | 1 |
| Scout | 10148.6 | 12413.6 | 11167.4 | 0 | 0 | 1 |
| Anchor | 6823.0 | 7092.4 | 6955.1 | 0 | 0 | 1 |
| Late | 4020.2 | 4014.4 | 4017.3 | 0 | 0 | 1 |
| GuardFlash | 1920.0 | 1938.4 | 1929.1 | 36 | 0 | — |
| GuardMemory | 1886.4 | 1810.4 | 1847.6 | 36 | 0 | — |
| Q8 | 3659.7 | 3624.3 | 3641.9 | 0 | 0 | 9 |
| Pair | 3384.1 | 3509.6 | 3445.7 | 0 | 0 | — |
| Hybrid | 3223.0 | 3517.9 | 3364.0 | 0 | 0 | — |
| Replay | 1164.2 | 1189.7 | 1176.8 | 0 | 62 | — |
| Stable | 3405.0 | 3582.7 | 3491.6 | 0 | 0 | — |
| Front | 3533.6 | 3454.8 | 3493.8 | 0 | 0 | — |
| Rapid | 51400.1 | 52059.4 | 51727.7 | 0 | 0 | 1 |
| GuardRapid | 3152.4 | 3061.8 | 3106.4 | 40 | 0 | — |
| ShortOnly | 2148.0 | 2331.5 | 2236.0 | 0 | 0 | 16 |
| Q8Short | 4525.4 | 4578.4 | 4551.8 | 0 | 0 | 9 |


### river · old · 7 input IDs · 32 cap

Input IDs `1, 3118, 2462, 590, 5121, 322, 306`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 977.9 | 759.1 | 854.7 | 0 | 0 | — |
| TeamDense | 2010.7 | 1717.6 | 1852.6 | 0 | 0 | — |
| TeamFine | 3285.8 | 3378.7 | 3331.6 | 0 | 0 | — |
| Flash | 17335.1 | 17347.1 | 17341.1 | 0 | 0 | 1 |
| Stage1 | 16384.2 | 15957.3 | 16167.9 | 0 | 0 | 2 |
| Stage2 | 15359.5 | 14915.0 | 15134.0 | 0 | 0 | 2 |
| Wave | 16400.1 | 16030.2 | 16213.0 | 0 | 0 | 2 |
| Shuffle | 15903.8 | 15006.3 | 15442.0 | 0 | 0 | 1 |
| Recover | 15318.6 | 14191.1 | 14733.3 | 0 | 0 | 2 |
| Memory | 14840.0 | 5478.5 | 8002.7 | 0 | 0 | 1 |
| Scout | 10983.5 | 11714.3 | 11337.1 | 0 | 0 | 1 |
| Anchor | 7111.8 | 7078.1 | 7094.9 | 0 | 0 | 1 |
| Late | 4024.0 | 4025.0 | 4024.5 | 0 | 0 | 1 |
| GuardFlash | 1917.6 | 1843.8 | 1880.0 | 48 | 0 | — |
| GuardMemory | 1780.5 | 1829.8 | 1804.8 | 50 | 0 | — |
| Q8 | 3616.8 | 3607.5 | 3612.2 | 0 | 0 | 6 |
| Pair | 3334.5 | 3226.3 | 3279.5 | 0 | 0 | — |
| Hybrid | 3516.6 | 3238.9 | 3372.0 | 0 | 0 | 6 |
| Replay | 1229.4 | 1257.2 | 1243.1 | 0 | 50 | — |
| Stable | 3417.7 | 3487.7 | 3452.3 | 0 | 0 | — |
| Front | 3444.3 | 3239.4 | 3338.7 | 0 | 0 | — |
| Rapid | 52414.3 | 47683.5 | 49937.1 | 0 | 0 | 1 |
| GuardRapid | 3086.7 | 2871.2 | 2975.1 | 48 | 0 | — |
| ShortOnly | 2325.5 | 2254.9 | 2289.6 | 0 | 0 | 7 |
| Q8Short | 4420.5 | 4452.7 | 4436.5 | 0 | 0 | 6 |


### color · old · 8 input IDs · 32 cap

Input IDs `1, 450, 2217, 8023, 750, 263, 4802, 2654`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 974.2 | 968.6 | 971.4 | 0 | 0 | — |
| TeamDense | 2138.5 | 2137.8 | 2138.2 | 0 | 0 | — |
| TeamFine | 3420.3 | 3430.9 | 3425.6 | 0 | 0 | — |
| Flash | 16804.3 | 16776.1 | 16790.2 | 0 | 0 | 1 |
| Stage1 | 16344.8 | 16060.1 | 16201.2 | 0 | 0 | 1 |
| Stage2 | 14995.7 | 15261.8 | 15127.6 | 0 | 0 | 1 |
| Wave | 15706.9 | 16172.8 | 15936.4 | 0 | 0 | 1 |
| Shuffle | 16135.2 | 16185.2 | 16160.1 | 0 | 0 | 1 |
| Recover | 14894.7 | 15066.1 | 14979.9 | 0 | 0 | 1 |
| Memory | 14937.7 | 14715.6 | 14825.8 | 0 | 0 | 1 |
| Scout | 12046.1 | 11255.3 | 11637.3 | 0 | 0 | 1 |
| Anchor | 6844.5 | 6831.2 | 6837.8 | 0 | 0 | 1 |
| Late | 3870.0 | 3877.0 | 3873.5 | 0 | 0 | 1 |
| GuardFlash | 1776.5 | 1914.6 | 1843.0 | 42 | 0 | — |
| GuardMemory | 1386.1 | 1832.6 | 1578.4 | 36 | 0 | — |
| Q8 | 3633.9 | 3557.4 | 3595.3 | 0 | 0 | — |
| Pair | 3421.7 | 3452.1 | 3436.8 | 0 | 0 | — |
| Hybrid | 3656.6 | 3366.1 | 3505.3 | 0 | 0 | — |
| Replay | 1354.5 | 1367.9 | 1361.2 | 0 | 42 | — |
| Stable | 3534.9 | 3548.8 | 3541.9 | 0 | 0 | — |
| Front | 3578.3 | 3508.5 | 3543.0 | 0 | 0 | — |
| Rapid | 51433.1 | 35194.7 | 41792.0 | 0 | 0 | 1 |
| GuardRapid | 3134.2 | 3213.6 | 3173.4 | 44 | 0 | — |
| ShortOnly | 2335.5 | 2316.8 | 2326.1 | 0 | 0 | 20 |
| Q8Short | 4443.7 | 4557.9 | 4500.1 | 0 | 0 | 20 |


### game · old · 7 input IDs · 32 cap

Input IDs `1, 739, 471, 931, 363, 278, 2217`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 992.7 | 697.6 | 819.4 | 0 | 0 | — |
| TeamDense | 1977.2 | 2109.0 | 2041.0 | 0 | 0 | — |
| TeamFine | 3547.9 | 3090.7 | 3303.6 | 0 | 0 | — |
| Flash | 17220.6 | 17915.4 | 17561.1 | 0 | 0 | 1 |
| Stage1 | 16061.9 | 16520.3 | 16287.8 | 0 | 0 | 1 |
| Stage2 | 15358.5 | 15138.2 | 15247.6 | 0 | 0 | 1 |
| Wave | 16004.2 | 16363.2 | 16181.7 | 0 | 0 | 1 |
| Shuffle | 16395.8 | 15948.2 | 16168.9 | 0 | 0 | 1 |
| Recover | 15348.4 | 15234.9 | 15291.4 | 0 | 0 | 1 |
| Memory | 15169.0 | 15100.6 | 15134.7 | 0 | 0 | 1 |
| Scout | 10998.8 | 12238.3 | 11585.5 | 0 | 0 | 1 |
| Anchor | 6728.9 | 7049.9 | 6885.7 | 0 | 0 | 1 |
| Late | 3894.5 | 4000.0 | 3946.5 | 0 | 0 | 2 |
| GuardFlash | 1939.3 | 1943.7 | 1941.5 | 44 | 0 | — |
| GuardMemory | 1854.5 | 1747.1 | 1799.2 | 40 | 0 | — |
| Q8 | 3631.6 | 3686.9 | 3659.1 | 0 | 0 | 14 |
| Pair | 3147.5 | 3238.7 | 3192.5 | 0 | 0 | — |
| Hybrid | 3421.6 | 3462.5 | 3441.9 | 0 | 0 | — |
| Replay | 1572.0 | 1546.9 | 1559.4 | 0 | 28 | — |
| Stable | 3507.7 | 3522.1 | 3514.9 | 0 | 0 | — |
| Front | 3173.9 | 3192.9 | 3183.4 | 0 | 0 | — |
| Rapid | 51071.5 | 10435.8 | 17330.4 | 0 | 0 | 1 |
| GuardRapid | 3166.7 | 1649.3 | 2169.0 | 44 | 0 | — |
| ShortOnly | 2343.8 | 1434.0 | 1779.4 | 0 | 0 | 27 |
| Q8Short | 4433.3 | 4053.4 | 4234.8 | 0 | 0 | 14 |


### rain · old · 6 input IDs · 32 cap

Input IDs `1, 1670, 471, 4094, 297, 278`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 999.9 | 982.5 | 991.1 | 0 | 0 | — |
| TeamDense | 2125.1 | 2113.8 | 2119.4 | 0 | 0 | — |
| TeamFine | 3422.4 | 3341.3 | 3381.4 | 0 | 0 | — |
| Flash | 15026.9 | 18071.5 | 16409.2 | 0 | 0 | 1 |
| Stage1 | 16239.4 | 16754.3 | 16492.8 | 0 | 0 | 1 |
| Stage2 | 15167.3 | 15296.8 | 15231.8 | 0 | 0 | 1 |
| Wave | 15467.5 | 16738.8 | 16078.1 | 0 | 0 | 1 |
| Shuffle | 16257.5 | 16541.8 | 16398.4 | 0 | 0 | 1 |
| Recover | 13949.3 | 15430.2 | 14652.4 | 0 | 0 | 1 |
| Memory | 14510.1 | 15162.3 | 14829.0 | 0 | 0 | 1 |
| Scout | 10957.7 | 11303.7 | 11128.0 | 0 | 0 | 1 |
| Anchor | 6974.3 | 6974.7 | 6974.5 | 0 | 0 | 1 |
| Late | 4076.1 | 4046.3 | 4061.2 | 0 | 0 | 1 |
| GuardFlash | 1911.2 | 1924.8 | 1918.0 | 48 | 0 | — |
| GuardMemory | 1372.7 | 1809.3 | 1561.0 | 46 | 0 | — |
| Q8 | 3484.5 | 3607.5 | 3544.9 | 0 | 0 | — |
| Pair | 2883.0 | 3427.2 | 3131.7 | 0 | 0 | — |
| Hybrid | 3121.3 | 3368.5 | 3240.2 | 0 | 0 | — |
| Replay | 2118.9 | 2216.6 | 2166.6 | 0 | 0 | — |
| Stable | 3301.0 | 3465.8 | 3381.4 | 0 | 0 | — |
| Front | 3331.4 | 3367.5 | 3349.3 | 0 | 0 | — |
| Rapid | 50046.5 | 51145.7 | 50590.2 | 0 | 0 | 1 |
| GuardRapid | 3190.2 | 3150.8 | 3170.4 | 50 | 0 | — |
| ShortOnly | 2174.5 | 2172.0 | 2173.3 | 0 | 0 | 2 |
| Q8Short | 4534.5 | 4438.0 | 4485.7 | 0 | 0 | 2 |


### home · old · 7 input IDs · 32 cap

Input IDs `1, 319, 2217, 7826, 3512, 304, 278`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 989.3 | 978.2 | 983.7 | 0 | 0 | — |
| TeamDense | 2030.7 | 2109.5 | 2069.3 | 0 | 0 | — |
| TeamFine | 3443.3 | 3395.9 | 3419.5 | 0 | 0 | — |
| Flash | 16976.0 | 17429.6 | 17199.8 | 0 | 0 | 1 |
| Stage1 | 16080.2 | 16109.3 | 16094.8 | 0 | 0 | 2 |
| Stage2 | 14650.6 | 14897.3 | 14772.9 | 0 | 0 | 2 |
| Wave | 16051.8 | 15848.8 | 15949.6 | 0 | 0 | 2 |
| Shuffle | 15936.1 | 12615.4 | 14082.6 | 0 | 0 | 1 |
| Recover | 14676.3 | 15259.8 | 14962.4 | 0 | 0 | 2 |
| Memory | 14662.8 | 14915.3 | 14788.0 | 0 | 0 | 1 |
| Scout | 11001.1 | 12405.6 | 11661.2 | 0 | 0 | 2 |
| Anchor | 6926.0 | 7083.0 | 7003.6 | 0 | 0 | 2 |
| Late | 4002.6 | 4008.9 | 4005.7 | 0 | 0 | 1 |
| GuardFlash | 1925.9 | 1958.7 | 1942.2 | 44 | 0 | — |
| GuardMemory | 1891.9 | 1848.8 | 1870.1 | 46 | 0 | — |
| Q8 | 3648.0 | 3639.9 | 3644.0 | 0 | 0 | — |
| Pair | 3432.4 | 3453.8 | 3443.1 | 0 | 0 | — |
| Hybrid | 3583.3 | 3531.4 | 3557.2 | 0 | 0 | — |
| Replay | 1194.1 | 1186.8 | 1190.5 | 0 | 58 | — |
| Stable | 3477.5 | 3521.2 | 3499.2 | 0 | 0 | — |
| Front | 3477.0 | 3521.7 | 3499.2 | 0 | 0 | — |
| Rapid | 50052.5 | 49956.6 | 50004.5 | 0 | 0 | 1 |
| GuardRapid | 3174.6 | 3071.7 | 3122.3 | 44 | 0 | — |
| ShortOnly | 2286.0 | 2334.2 | 2309.9 | 0 | 0 | 23 |
| Q8Short | 4521.9 | 4565.8 | 4543.8 | 0 | 0 | 23 |


### fresh0 · fresh · 9 input IDs · 64 cap

Input IDs `1, 3118, 2462, 278, 11199, 3512, 304, 278, 5447`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 874.1 | 899.2 | 886.5 | 0 | 0 | — |
| TeamDense | 2121.2 | 2074.5 | 2097.6 | 0 | 0 | — |
| TeamFine | 3414.4 | 3284.6 | 3348.3 | 0 | 0 | — |
| Flash | 13303.8 | 13314.6 | 13309.2 | 0 | 0 | 1 |
| Stage1 | 12596.5 | 12745.3 | 12670.4 | 0 | 0 | 1 |
| Stage2 | 12027.7 | 11940.1 | 11983.7 | 0 | 0 | 1 |
| Wave | 12617.9 | 12621.4 | 12619.6 | 0 | 0 | 1 |
| Shuffle | 12623.9 | 12618.1 | 12621.0 | 0 | 0 | 1 |
| Recover | 11920.5 | 11981.1 | 11950.7 | 0 | 0 | 1 |
| Memory | 11031.8 | 11969.6 | 11481.6 | 0 | 0 | 1 |
| Scout | 10025.8 | 9278.0 | 9637.4 | 0 | 0 | 1 |
| Anchor | 5651.4 | 5560.2 | 5605.4 | 0 | 0 | 1 |
| Late | 3178.6 | 3170.6 | 3174.6 | 0 | 0 | 1 |
| GuardFlash | 1912.4 | 1928.9 | 1920.6 | 92 | 0 | — |
| GuardMemory | 1760.3 | 1818.1 | 1788.8 | 92 | 0 | — |
| Q8 | 3469.3 | 3553.5 | 3510.9 | 0 | 0 | 57 |
| Pair | 3080.0 | 3335.1 | 3202.5 | 0 | 0 | — |
| Hybrid | 3465.9 | 3468.9 | 3467.4 | 0 | 0 | 57 |
| Replay | 1150.3 | 1170.6 | 1160.4 | 0 | 114 | — |
| Stable | 3459.2 | 3489.9 | 3474.4 | 0 | 0 | — |
| Front | 2373.7 | 3419.6 | 2802.3 | 0 | 0 | — |
| Rapid | 52132.9 | 50856.7 | 51486.9 | 0 | 0 | 1 |
| GuardRapid | 2985.1 | 3091.6 | 3037.4 | 92 | 0 | — |
| ShortOnly | 2262.0 | 2287.1 | 2274.5 | 0 | 0 | 29 |
| Q8Short | 4291.5 | 4319.8 | 4305.6 | 0 | 0 | 29 |


### fresh1 · fresh · 8 input IDs · 64 cap

Input IDs `1, 319, 4796, 11203, 3290, 491, 278, 4094`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 793.6 | 891.2 | 839.6 | 0 | 0 | — |
| TeamDense | 1967.2 | 2099.3 | 2031.1 | 0 | 0 | — |
| TeamFine | 3239.0 | 3423.5 | 3328.7 | 0 | 0 | — |
| Flash | 13569.0 | 13704.8 | 13636.6 | 0 | 0 | 1 |
| Stage1 | 12948.6 | 12797.9 | 12872.8 | 0 | 0 | 1 |
| Stage2 | 12405.7 | 12089.7 | 12245.6 | 0 | 0 | 1 |
| Wave | 12999.1 | 12568.9 | 12780.4 | 0 | 0 | 1 |
| Shuffle | 13014.0 | 12871.2 | 12942.2 | 0 | 0 | 1 |
| Recover | 12250.5 | 7714.8 | 9467.4 | 0 | 0 | 1 |
| Memory | 12251.5 | 11726.4 | 11983.2 | 0 | 0 | 1 |
| Scout | 9457.6 | 9514.5 | 9486.0 | 0 | 0 | 1 |
| Anchor | 5641.5 | 5715.4 | 5678.2 | 0 | 0 | 2 |
| Late | 3235.7 | 3222.3 | 3229.0 | 0 | 0 | 2 |
| GuardFlash | 1939.7 | 1812.3 | 1873.8 | 80 | 0 | — |
| GuardMemory | 1886.5 | 1850.9 | 1868.6 | 80 | 0 | — |
| Q8 | 3546.9 | 3495.4 | 3521.0 | 0 | 0 | 61 |
| Pair | 2757.5 | 3326.1 | 3015.2 | 0 | 0 | — |
| Hybrid | 2656.5 | 3504.2 | 3022.0 | 0 | 0 | — |
| Replay | 1240.6 | 1677.8 | 1426.4 | 0 | 44 | — |
| Stable | 2543.3 | 3347.1 | 2890.4 | 0 | 0 | — |
| Front | 2569.5 | 3454.4 | 2946.9 | 0 | 0 | — |
| Rapid | 52583.0 | 50997.2 | 51777.9 | 0 | 0 | 1 |
| GuardRapid | 3210.8 | 3122.6 | 3166.1 | 84 | 0 | — |
| ShortOnly | 2250.3 | 2136.6 | 2192.0 | 0 | 0 | 21 |
| Q8Short | 4302.8 | 4407.2 | 4354.4 | 0 | 0 | 21 |


### fresh2 · fresh · 8 input IDs · 64 cap

Input IDs `1, 1619, 2217, 5121, 4446, 263, 7933, 13006`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 891.6 | 894.3 | 892.9 | 0 | 0 | — |
| TeamDense | 2109.5 | 2033.3 | 2070.7 | 0 | 0 | — |
| TeamFine | 2937.2 | 3170.6 | 3049.5 | 0 | 0 | — |
| Flash | 8255.6 | 13139.2 | 10140.0 | 0 | 0 | 1 |
| Stage1 | 12545.4 | 12730.4 | 12637.2 | 0 | 0 | 1 |
| Stage2 | 11361.1 | 12043.8 | 11692.5 | 0 | 0 | 1 |
| Wave | 12334.8 | 12452.9 | 12393.6 | 0 | 0 | 1 |
| Shuffle | 12987.8 | 13103.1 | 13045.2 | 0 | 0 | 1 |
| Recover | 12186.0 | 12314.2 | 12249.8 | 0 | 0 | 1 |
| Memory | 11874.8 | 11993.5 | 11933.8 | 0 | 0 | 1 |
| Scout | 9973.7 | 10281.9 | 10125.5 | 0 | 0 | 1 |
| Anchor | 5494.5 | 5759.6 | 5623.9 | 0 | 0 | 1 |
| Late | 3195.6 | 3243.4 | 3219.3 | 0 | 0 | 1 |
| GuardFlash | 1622.1 | 1882.8 | 1742.8 | 98 | 0 | — |
| GuardMemory | 1476.4 | 1830.6 | 1634.5 | 96 | 0 | — |
| Q8 | 3024.7 | 3511.3 | 3249.9 | 0 | 0 | 42 |
| Pair | 3114.9 | 3421.1 | 3260.8 | 0 | 0 | — |
| Hybrid | 3378.5 | 3432.7 | 3405.4 | 0 | 0 | 54 |
| Replay | 1156.5 | 1192.4 | 1174.2 | 0 | 110 | — |
| Stable | 2964.8 | 3489.5 | 3205.8 | 0 | 0 | — |
| Front | 3349.5 | 3377.3 | 3363.3 | 0 | 0 | — |
| Rapid | 47975.6 | 52562.5 | 50164.4 | 0 | 0 | 1 |
| GuardRapid | 3174.2 | 3174.8 | 3174.5 | 96 | 0 | — |
| ShortOnly | 2262.9 | 2177.2 | 2219.2 | 0 | 0 | 4 |
| Q8Short | 4355.8 | 4406.1 | 4380.8 | 0 | 0 | 4 |


### fresh3 · fresh · 8 input IDs · 64 cap

Input IDs `1, 450, 4628, 6635, 471, 1090, 278, 5447`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 897.5 | 898.9 | 898.2 | 0 | 0 | — |
| TeamDense | 2088.9 | 2119.7 | 2104.1 | 0 | 0 | — |
| TeamFine | 3398.0 | 3408.4 | 3403.2 | 0 | 0 | — |
| Flash | 13559.5 | 13532.5 | 13546.0 | 0 | 0 | 1 |
| Stage1 | 12757.6 | 12825.4 | 12791.4 | 0 | 0 | 1 |
| Stage2 | 11846.3 | 12111.1 | 11977.3 | 0 | 0 | 1 |
| Wave | 12584.0 | 12792.0 | 12687.2 | 0 | 0 | 1 |
| Shuffle | 13053.3 | 12783.3 | 12916.8 | 0 | 0 | 1 |
| Recover | 12384.0 | 12025.2 | 12202.0 | 0 | 0 | 1 |
| Memory | 11949.1 | 11886.6 | 11917.8 | 0 | 0 | 1 |
| Scout | 10177.1 | 10117.1 | 10147.0 | 0 | 0 | 1 |
| Anchor | 5612.4 | 5747.8 | 5679.3 | 0 | 0 | 1 |
| Late | 3184.3 | 3195.3 | 3189.8 | 0 | 0 | 1 |
| GuardFlash | 1925.8 | 1723.1 | 1818.8 | 94 | 0 | — |
| GuardMemory | 1759.6 | 1849.0 | 1803.2 | 86 | 0 | — |
| Q8 | 2501.3 | 3441.9 | 2897.1 | 0 | 0 | 49 |
| Pair | 2698.7 | 3305.3 | 2971.4 | 0 | 0 | — |
| Hybrid | 2316.6 | 3391.3 | 2752.8 | 0 | 0 | — |
| Replay | 1053.0 | 1262.7 | 1148.3 | 0 | 98 | — |
| Stable | 3358.2 | 3377.8 | 3368.0 | 0 | 0 | — |
| Front | 3001.2 | 3326.8 | 3155.6 | 0 | 0 | — |
| Rapid | 48764.4 | 51076.2 | 49893.5 | 0 | 0 | 1 |
| GuardRapid | 3172.1 | 3123.2 | 3147.4 | 96 | 0 | — |
| ShortOnly | 2284.9 | 2258.1 | 2271.4 | 0 | 0 | 6 |
| Q8Short | 4403.1 | 4400.7 | 4401.9 | 0 | 0 | 6 |


### fresh4 · fresh · 9 input IDs · 64 cap

Input IDs `1, 1619, 4783, 322, 306, 4446, 263, 2217, 9427`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 882.6 | 890.9 | 886.7 | 0 | 0 | — |
| TeamDense | 2107.4 | 2104.4 | 2105.9 | 0 | 0 | — |
| TeamFine | 3268.6 | 3346.9 | 3307.3 | 0 | 0 | — |
| Flash | 13475.2 | 13105.0 | 13287.5 | 0 | 0 | 1 |
| Stage1 | 12867.6 | 12639.5 | 12752.5 | 0 | 0 | 1 |
| Stage2 | 12223.5 | 11006.3 | 11583.0 | 0 | 0 | 1 |
| Wave | 12802.3 | 11716.2 | 12235.2 | 0 | 0 | 1 |
| Shuffle | 12609.2 | 12878.4 | 12742.4 | 0 | 0 | 1 |
| Recover | 12199.6 | 12188.6 | 12194.1 | 0 | 0 | 1 |
| Memory | 12006.4 | 12067.6 | 12036.9 | 0 | 0 | 1 |
| Scout | 10220.8 | 9455.7 | 9823.4 | 0 | 0 | 1 |
| Anchor | 5695.7 | 5707.6 | 5701.6 | 0 | 0 | 1 |
| Late | 3189.0 | 3176.5 | 3182.8 | 0 | 0 | 3 |
| GuardFlash | 1826.1 | 1886.9 | 1856.0 | 106 | 0 | — |
| GuardMemory | 1814.1 | 1845.9 | 1829.9 | 100 | 0 | — |
| Q8 | 3272.9 | 3517.0 | 3390.6 | 0 | 0 | 7 |
| Pair | 3349.7 | 3319.7 | 3334.7 | 0 | 0 | 21 |
| Hybrid | 3342.5 | 3295.5 | 3318.8 | 0 | 0 | 7 |
| Replay | 1241.1 | 1247.6 | 1244.4 | 0 | 102 | — |
| Stable | 2605.8 | 3434.4 | 2963.2 | 0 | 0 | 21 |
| Front | 2630.9 | 3234.2 | 2901.5 | 0 | 0 | — |
| Rapid | 48694.4 | 48298.8 | 48495.8 | 0 | 0 | 1 |
| GuardRapid | 3046.7 | 3161.2 | 3102.9 | 106 | 0 | — |
| ShortOnly | 2288.7 | 2289.3 | 2289.0 | 0 | 0 | 4 |
| Q8Short | 4371.3 | 4319.1 | 4345.0 | 0 | 0 | 4 |


### fresh5 · fresh · 8 input IDs · 64 cap

Input IDs `1, 450, 2030, 767, 3512, 304, 278, 25695`

| Path | Pass 1 tok/s | Pass 2 tok/s | Pooled | Corrections | Replay | First change |
|---|---|---|---|---|---|---|
| Dense | 888.5 | 886.7 | 887.6 | 0 | 0 | — |
| TeamDense | 2133.3 | 2099.3 | 2116.2 | 0 | 0 | — |
| TeamFine | 3409.7 | 3280.9 | 3344.1 | 0 | 0 | — |
| Flash | 13576.9 | 13773.8 | 13674.7 | 0 | 0 | 2 |
| Stage1 | 12895.3 | 12987.5 | 12941.2 | 0 | 0 | 2 |
| Stage2 | 10015.1 | 12345.9 | 11059.0 | 0 | 0 | 2 |
| Wave | 12893.8 | 13061.6 | 12977.1 | 0 | 0 | 2 |
| Shuffle | 12619.7 | 13001.6 | 12807.8 | 0 | 0 | 2 |
| Recover | 10773.2 | 12264.9 | 11470.8 | 0 | 0 | 3 |
| Memory | 10660.0 | 12221.6 | 11387.5 | 0 | 0 | 2 |
| Scout | 7706.3 | 10316.4 | 8822.4 | 0 | 0 | 3 |
| Anchor | 4962.1 | 5690.7 | 5301.5 | 0 | 0 | 3 |
| Late | 2695.4 | 3224.3 | 2936.3 | 0 | 0 | 3 |
| GuardFlash | 1114.0 | 1909.3 | 1407.0 | 82 | 0 | — |
| GuardMemory | 1571.8 | 1854.1 | 1701.4 | 88 | 0 | — |
| Q8 | 3425.5 | 3445.6 | 3435.6 | 0 | 0 | 18 |
| Pair | 3381.0 | 2643.4 | 2967.0 | 0 | 0 | — |
| Hybrid | 3286.9 | 2308.0 | 2711.8 | 0 | 0 | — |
| Replay | 1738.4 | 1652.6 | 1694.4 | 0 | 38 | — |
| Stable | 3315.2 | 3459.6 | 3385.9 | 0 | 0 | — |
| Front | 3427.9 | 3361.5 | 3394.4 | 0 | 0 | — |
| Rapid | 52076.9 | 52395.1 | 52235.5 | 0 | 0 | 2 |
| GuardRapid | 3097.7 | 3104.7 | 3101.2 | 86 | 0 | — |
| ShortOnly | 2174.4 | 2281.1 | 2226.5 | 0 | 0 | 9 |
| Q8Short | 4403.7 | 4395.3 | 4399.5 | 0 | 0 | 9 |


## 9. Extended cases and prompt costs

The extended matrix reports microseconds per decision. Each row uses its own reported steps. A dagger marks an unequal reply. The fixed mode order can bias these rates.

| Start | Steps | TeamDense | TeamFine | GuardRapid | Pair | Front | Replay |
|---|---|---|---|---|---|---|---|
| long0 | 64 | 496.3 | 299.6 | 314.7 | 417.1 | 317.7 | 776.5 |
| long1 | 64 | 473.9 | 299.5 | 323.0 | 297.7† | 293.6 | 784.2 |
| long2 | 64 | 470.6 | 297.8 | 322.5 | 296.4 | 297.7 | 885.9 |
| long3 | 64 | 477.0 | 297.3 | 312.3 | 301.5 | 354.3 | 869.6 |
| long4 | 64 | 486.3 | 296.2 | 318.6 | 297.7 | 315.5 | 813.8 |
| long5 | 64 | 513.9 | 297.5 | 351.1 | 294.0 | 291.4 | 770.5 |
| long6 | 64 | 482.1 | 302.3 | 399.5 | 375.5 | 322.2 | 656.2 |
| long7 | 64 | 471.4 | 291.3 | 323.4 | 295.3 | 293.1 | 818.7 |
| extra0 | 64 | 471.7 | 310.4 | 323.0 | 317.2 | 298.5 | 853.3 |
| extra1 | 64 | 480.6 | 290.8 | 311.6 | 308.9 | 372.1 | 974.0 |
| extra2 | 64 | 490.2 | 296.9 | 305.7 | 307.5 | 288.1 | 824.5 |
| extra3 | 64 | 488.0 | 408.6 | 419.7 | 406.4 | 389.5 | 1144.2 |
| extra4 | 64 | 756.3 | 389.0 | 474.5 | 351.6 | 292.7 | 769.5 |
| extra5 | 64 | 475.7 | 292.0 | 310.1 | 288.4 | 283.9 | 814.1 |
| extra6 | 64 | 505.4 | 293.6 | 315.2 | 298.4 | 303.9 | 636.5 |
| extra7 | 64 | 489.1 | 311.1 | 316.2 | 354.3 | 351.7 | 833.2 |
| final0 | 64 | 479.7 | 290.1 | 332.9 | 316.6 | 286.0 | 843.1 |
| final1 | 64 | 475.3 | 294.4 | 311.8 | 296.4 | 290.2 | 532.2 |
| final2 | 64 | 471.3 | 309.1 | 317.6 | 306.4 | 311.1 | 638.7 |
| final3 | 64 | 481.3 | 293.4 | 314.6 | 300.1 | 293.7 | 814.7 |
| final4 | 64 | 470.5 | 320.6 | 325.6 | 302.6 | 290.9 | 881.4 |
| final5 | 64 | 480.6 | 291.8 | 362.5 | 349.7 | 332.1 | 606.8 |
| final6 | 64 | 484.5 | 331.9 | 308.3 | 294.5 | 298.0 | 882.8 |
| final7 | 64 | 477.8 | 289.6 | 309.9 | 290.1 | 292.1 | 874.7 |
| tt09-fresh0 | 96 | 482.3 | 311.7 | 377.2 | 414.8 | 448.3 | 920.4 |
| tt09-fresh1 | 96 | 486.4 | 308.1 | 329.4 | 299.5 | 320.2 | 1036.8 |
| tt09-fresh2 | 96 | 613.8 | 352.8 | 373.3 | 326.6 | 299.9 | 832.9 |
| tt09-fresh3 | 96 | 515.4 | 317.4 | 324.6 | 304.9 | 302.3 | 749.7 |
| tt09-fresh4 | 96 | 540.6 | 310.9 | 332.5 | 312.4 | 308.8 | 904.5 |
| tt09-fresh5 | 96 | 496.6 | 317.1 | 336.4 | 324.4 | 308.6 | 844.5 |
| tt09-fresh6 | 96 | 529.6 | 305.7 | 330.5 | 320.3 | 307.6 | 892.0 |
| tt09-fresh7 | 96 | 492.5 | 302.0 | 324.8 | 303.7 | 297.1 | 722.6 |
| new0 | 112 | 494.5 | 338.7 | 464.3 | 421.7 | 334.2 | 852.2 |
| new1 | 112 | 607.3 | 322.7 | 369.4 | 332.3 | 313.5 | 899.4 |
| new2 | 112 | 499.0 | 314.8 | 340.9 | 315.5 | 322.9 | 887.1 |
| new3 | 112 | 497.1 | 311.0 | 336.4 | 317.0 | 311.0 | 924.0 |
| new4 | 112 | 501.3 | 314.5 | 394.1 | 340.1 | 317.2 | 909.5 |
| new5 | 112 | 497.9 | 313.7 | 355.2 | 308.2 | 317.2 | 842.3 |
| new6 | 112 | 514.8 | 310.1 | 356.4 | 317.0 | 309.6 | 783.0 |
| new7 | 112 | 765.4 | 387.3 | 343.8 | 319.9 | 384.2 | 894.5 |
| hold0 | 96 | 482.9 | 318.7 | 321.7 | 351.2 | 313.5 | 763.3 |
| hold1 | 96 | 502.4 | 311.0 | 331.0 | 307.4 | 308.9 | 857.6 |
| hold2 | 96 | 492.7 | 304.4 | 333.1 | 320.6 | 299.5 | 826.6 |
| hold3 | 96 | 501.1 | 313.9 | 346.4 | 373.1 | 377.0 | 938.8 |
| hold4 | 96 | 485.4 | 303.9 | 339.4 | 306.3 | 298.9 | 902.8 |
| hold5 | 96 | 483.6 | 301.3 | 338.0 | 309.5 | 301.1 | 860.1 |
| hold6 | 96 | 486.8 | 303.8 | 345.1 | 315.0 | 304.0 | 1218.3 |
| hold7 | 96 | 526.6 | 385.1 | 341.7 | 316.4 | 301.0 | 687.3 |
| story | 32 | 469.8 | 294.2 | 306.9 | 289.9 | 283.2 | 448.2 |
| forest | 32 | 465.4 | 285.9 | 313.9 | 286.8 | 283.5 | 754.6 |
| boy | 32 | 469.7 | 293.2 | 303.2 | 293.3 | 290.5 | 477.6 |
| dog | 32 | 515.4 | 287.8 | 306.0 | 287.6 | 288.6 | 879.6 |
| friend | 32 | 475.0 | 288.1 | 308.1 | 287.0 | 284.4 | 852.8 |
| night | 32 | 460.6 | 298.8 | 306.0 | 432.5 | 281.9 | 673.2 |
| morning | 32 | 463.1 | 287.8 | 301.7 | 289.0 | 284.1 | 877.1 |
| river | 32 | 466.2 | 296.1 | 352.7 | 294.7 | 313.3 | 799.0 |
| color | 32 | 458.3 | 285.4 | 310.2 | 284.4 | 284.0 | 730.8 |
| game | 32 | 481.5 | 292.1 | 306.3 | 331.4 | 389.0 | 687.3 |
| rain | 32 | 476.6 | 298.5 | 323.2 | 292.5 | 304.6 | 456.5 |
| home | 32 | 460.3 | 300.4 | 314.2 | 289.0 | 283.6 | 828.0 |
| fresh0 | 64 | 487.8 | 295.3 | 313.4 | 295.2 | 291.3 | 821.8 |
| fresh1 | 64 | 474.2 | 312.1 | 307.6 | 300.8 | 290.6 | 623.3 |
| fresh2 | 64 | 475.7 | 293.3 | 310.8 | 292.5 | 296.3 | 819.9 |
| fresh3 | 64 | 468.8 | 297.7 | 323.2 | 303.3 | 292.2 | 780.3 |
| fresh4 | 64 | 561.6 | 308.4 | 329.3 | 306.4† | 440.7 | 1158.4 |
| fresh5 | 64 | 477.1 | 295.7 | 341.6 | 302.0 | 305.9 | 575.5 |

### Empty-cache latency by prompt

Milliseconds include prefill and generation. Each path emits 64 tokens on each start.

| Case | Input IDs | TeamDense | TeamFine | Front | GuardRapid |
|---|---|---|---|---|---|
| empty0 | 11 | 57.838 | 21.668 | 22.229 | 23.161 |
| empty1 | 11 | 33.807 | 21.899 | 20.393 | 22.454 |
| empty2 | 9 | 33.858 | 21.102 | 20.383 | 22.652 |
| empty3 | 9 | 32.73 | 19.711 | 20.239 | 23.031 |
| empty4 | 11 | 33.948 | 23.117 | 21.725 | 23.171 |
| empty5 | 10 | 32.806 | 28.202 | 21.192 | 22.637 |
| empty6 | 9 | 34.496 | 21.425 | 19.763 | 22.721 |
| empty7 | 12 | 34.176 | 21.203 | 20.826 | 23.325 |


## 10. External first differences

The reference is the saved llama.cpp answer. A dash indicates no differing token recorded. Check both stop columns independently.

### tiny · standard

| Case | Mode | Match | First | Server ID | Rust ID | Server stop | Rust stop |
|---|---|---|---|---|---|---|---|
| story | Dense | true | — | — | — | limit | limit |
| story | GuardFlash | true | — | — | — | limit | limit |
| story | Pair | true | — | — | — | limit | limit |
| story | Replay | true | — | — | — | limit | limit |
| story | Front | true | — | — | — | limit | limit |
| story | GuardRapid | true | — | — | — | limit | limit |
| forest | Dense | true | — | — | — | limit | limit |
| forest | GuardFlash | true | — | — | — | limit | limit |
| forest | Pair | true | — | — | — | limit | limit |
| forest | Replay | true | — | — | — | limit | limit |
| forest | Front | true | — | — | — | limit | limit |
| forest | GuardRapid | true | — | — | — | limit | limit |
| boy | Dense | false | 2 | 750 | 471 | limit | limit |
| boy | GuardFlash | false | 2 | 750 | 471 | limit | limit |
| boy | Pair | false | 2 | 750 | 471 | limit | limit |
| boy | Replay | false | 2 | 750 | 471 | limit | limit |
| boy | Front | false | 2 | 750 | 471 | limit | limit |
| boy | GuardRapid | false | 2 | 750 | 471 | limit | limit |
| new0 | Dense | false | 34 | 694 | 1016 | limit | limit |
| new0 | GuardFlash | false | 34 | 694 | 1016 | limit | limit |
| new0 | Pair | false | 34 | 694 | 1016 | limit | limit |
| new0 | Replay | false | 34 | 694 | 1016 | limit | limit |
| new0 | Front | false | 34 | 694 | 1016 | limit | limit |
| new0 | GuardRapid | false | 34 | 694 | 1016 | limit | limit |
| hold0 | Dense | false | 13 | 6496 | 12500 | limit | limit |
| hold0 | GuardFlash | false | 13 | 6496 | 12500 | limit | limit |
| hold0 | Pair | false | 13 | 6496 | 12500 | limit | limit |
| hold0 | Replay | false | 13 | 6496 | 12500 | limit | limit |
| hold0 | Front | false | 13 | 6496 | 12500 | limit | limit |
| hold0 | GuardRapid | false | 13 | 6496 | 12500 | limit | limit |
| hold6 | Dense | false | 26 | 322 | 297 | limit | limit |
| hold6 | GuardFlash | false | 26 | 322 | 297 | limit | limit |
| hold6 | Pair | false | 26 | 322 | 297 | limit | limit |
| hold6 | Replay | false | 26 | 322 | 297 | limit | limit |
| hold6 | Front | false | 26 | 322 | 297 | limit | limit |
| hold6 | GuardRapid | false | 26 | 322 | 297 | limit | limit |
| story | RawHalf | true | — | — | — | limit | limit |
| story | RawFloat | true | — | — | — | limit | limit |
| forest | RawHalf | true | — | — | — | limit | limit |
| forest | RawFloat | false | 22 | 29892 | 278 | limit | limit |
| boy | RawHalf | true | — | — | — | limit | limit |
| boy | RawFloat | false | 2 | 750 | 471 | limit | limit |
| new0 | RawHalf | false | 46 | 3850 | 29889 | limit | limit |
| new0 | RawFloat | false | 27 | 450 | 1205 | limit | limit |
| hold0 | RawHalf | true | — | — | — | limit | limit |
| hold0 | RawFloat | false | 13 | 6496 | 12500 | limit | limit |
| hold6 | RawHalf | false | 26 | 322 | 297 | limit | limit |
| hold6 | RawFloat | false | 26 | 322 | 297 | limit | limit |


### smol · standard

| Case | Mode | Match | First | Server ID | Rust ID | Server stop | Rust stop |
|---|---|---|---|---|---|---|---|
| smol0 | RawHalf | false | 15 | 4147 | 4957 | limit | limit |
| smol0 | RawFloat | false | 15 | 4147 | 4957 | limit | limit |
| smol4 | RawHalf | false | 14 | 657 | 7042 | limit | limit |
| smol4 | RawFloat | false | 1 | 28 | 314 | limit | limit |
| smol5 | RawHalf | true | — | — | — | limit | limit |
| smol5 | RawFloat | true | — | — | — | limit | limit |
| smol6 | RawHalf | false | 15 | 3900 | 7220 | limit | limit |
| smol6 | RawFloat | false | 1 | 314 | 25502 | limit | limit |
| smol7 | RawHalf | true | — | — | — | limit | limit |
| smol7 | RawFloat | true | — | — | — | limit | limit |
| smol8 | RawHalf | true | — | — | — | limit | limit |
| smol8 | RawFloat | true | — | — | — | limit | limit |


### smol · long

| Case | Mode | Match | First | Server ID | Rust ID | Server stop | Rust stop |
|---|---|---|---|---|---|---|---|
| long0 | RawHalf | false | 15 | 4147 | 4957 | limit | limit |
| long0 | RawFloat | false | 15 | 4147 | 4957 | limit | limit |
| long1 | RawHalf | false | 31 | 1530 | 2166 | limit | limit |
| long1 | RawFloat | false | 31 | 1530 | 2166 | limit | limit |
| long2 | RawHalf | false | 6 | 314 | 506 | limit | limit |
| long2 | RawFloat | false | 6 | 314 | 506 | limit | limit |
| long3 | RawHalf | false | 6 | 1188 | 737 | limit | limit |
| long3 | RawFloat | false | 26 | 457 | 5248 | limit | limit |


## 11. Implementation index

Use these symbols to locate a computation without expanding the entire codebundle. The index lists declarations in source order. Included shared files may compile inside several experiments.

### `history/tt02/native/tt02`

| Rust file | Lines | Types and functions |
|---|---|---|
| lab.rs | 277 | `blocks`, `gguf`, `model`, `projection`, `reference`, `Sample`, `generate`, `rate`, `median`, `main`, `split`, `Job`, `dispatch_get_global_queue`, `dispatch_apply_f` |
| model.rs | 253 | `bytes`, `norm_weights`, `scale`, `expand`, `Matrix`, `matrix`, `dot`, `norm`, `Layer`, `Decoder`, `Cache`, `new`, `step`, `vocab`, `mul` |
| projection.rs | 115 | `Head`, `Input`, `make`, `project`, `new`, `apply`, `fast_project` |
| reference.rs | 214 | `bytes`, `norm_weights`, `scale`, `expand`, `matrix`, `dot`, `mul`, `norm`, `Layer`, `Decoder`, `Cache`, `new`, `step`, `vocab` |


### `history/tt02/src`

| Rust file | Lines | Types and functions |
|---|---|---|
| blocks.rs | 86 | `half_units`, `codes`, `input`, `dot8`, `Bank`, `new`, `check` |
| gguf.rs | 172 | `bad`, `require`, `Reader`, `bytes`, `tag`, `len`, `string`, `skip`, `Tensor`, `data`, `Model`, `open`, `get` |


### `history/tt03/baseline`

| Rust file | Lines | Types and functions |
|---|---|---|
| lab.rs | 277 | `blocks`, `gguf`, `model`, `projection`, `reference`, `Sample`, `generate`, `rate`, `median`, `main`, `split`, `Job`, `dispatch_get_global_queue`, `dispatch_apply_f` |
| model.rs | 253 | `bytes`, `norm_weights`, `scale`, `expand`, `Matrix`, `matrix`, `dot`, `norm`, `Layer`, `Decoder`, `Cache`, `new`, `step`, `vocab`, `mul` |
| projection.rs | 115 | `Head`, `Input`, `make`, `project`, `new`, `apply`, `fast_project` |


### `history/tt03/src`

| Rust file | Lines | Types and functions |
|---|---|---|
| access.rs | 219 | `Basis`, `new`, `contiguous`, `line`, `expanded`, `sparse`, `measure` |
| blocks.rs | 86 | `half_units`, `codes`, `input`, `dot8`, `Bank`, `new`, `check` |
| fit.rs | 535 | `Row`, `collect`, `dot`, `center`, `pca`, `coordinates`, `Map`, `fit`, `z`, `residual`, `match8`, `match_rows`, `silu`, `mix`, `Compiled`, `build`, `apply`, `rescue`, `measure`, `select`, `run` |
| fused.rs | 109 | `append`, `Fused`, `new`, `step`, `trace`, `pair`, `fused` |
| gguf.rs | 172 | `bad`, `require`, `Reader`, `bytes`, `tag`, `len`, `string`, `skip`, `Tensor`, `data`, `Model`, `open`, `get` |
| main.rs | 190 | `access`, `blocks`, `fit`, `gguf`, `paths`, `verify`, `vision`, `model`, `head`, `best`, `refs`, `main` |
| packed.rs | 79 | `Packed`, `from_head`, `pick`, `verify` |
| panel.rs | 138 | `panel`, `verify_batch`, `rewind` |
| paths.rs | 84 | `bank`, `proof` |
| shared.rs | 61 | `split`, `Job`, `dispatch_get_global_queue`, `dispatch_apply_f` |
| verify.rs | 83 | `run` |
| vision.rs | 122 | `tri`, `wave`, `angle`, `independent`, `rgb_rim`, `Commit`, `attempt`, `verify` |


### `native/tt01`

| Rust file | Lines | Types and functions |
|---|---|---|
| lab.rs | 213 | `blocks`, `gguf`, `model`, `projection`, `Sample`, `generate`, `rate`, `median`, `main` |
| model.rs | 214 | `bytes`, `norm_weights`, `scale`, `expand`, `matrix`, `dot`, `mul`, `norm`, `Layer`, `Decoder`, `Cache`, `new`, `step`, `vocab` |
| projection.rs | 86 | `Head`, `Input`, `make`, `project`, `new`, `apply` |


### `native/tt04/baseline`

| Rust file | Lines | Types and functions |
|---|---|---|
| model.rs | 253 | `bytes`, `norm_weights`, `scale`, `expand`, `Matrix`, `matrix`, `dot`, `norm`, `Layer`, `Decoder`, `Cache`, `new`, `step`, `vocab`, `mul` |
| projection.rs | 115 | `Head`, `Input`, `make`, `project`, `new`, `apply`, `fast_project` |


### `native/tt04/src`

| Rust file | Lines | Types and functions |
|---|---|---|
| anchor.rs | 159 | `Anchor`, `eval`, `regress`, `fit`, `features`, `predict`, `estimate`, `base`, `live`, `bytes` |
| basis.rs | 72 | `dot`, `pca`, `coordinates` |
| exact.rs | 247 | `prompt`, `propose`, `decode`, `run`, `verifier` |
| expanded.rs | 118 | `unpack`, `expanded`, `capture`, `replay`, `weights`, `ff`, `group`, `one`, `project_mode` |
| field.rs | 468 | `Sample`, `dot32`, `norm`, `add`, `diff`, `accumulate`, `parts`, `order`, `influence`, `combine`, `hindsight`, `sample`, `words`, `prefix`, `train`, `Metric`, `update`, `rel`, `Layer`, `new`, `run_timing`, `run` |
| fused.rs | 106 | `append`, `Fused`, `new`, `step`, `pair`, `fused` |
| joint.rs | 142 | `winner`, `joint`, `margin`, `score`, `screen` |
| main.rs | 73 | `blocks`, `gguf`, `paths`, `vision`, `model`, `head`, `exact`, `field`, `transfer`, `best`, `refs`, `main` |
| packed.rs | 89 | `Packed`, `from_head`, `pick`, `quick`, `select`, `verify` |
| panel.rs | 138 | `panel`, `verify_batch`, `rewind` |
| paths.rs | 84 | `bank`, `proof` |
| shared.rs | 61 | `split`, `Job`, `dispatch_get_global_queue`, `dispatch_apply_f` |
| transfer.rs | 49 | `scan` |


### `native/tt05`

| Rust file | Lines | Types and functions |
|---|---|---|
| field.rs | 183 | `Sample`, `dot32`, `norm`, `add`, `diff`, `accumulate`, `parts`, `order`, `influence`, `sample`, `words`, `prefix`, `train`, `Bank`, `fit`, `step`, `prompts` |
| live.rs | 89 | `routed` |
| main.rs | 299 | `blocks`, `gguf`, `paths`, `vision`, `model`, `head`, `field`, `best`, `refs`, `Arm`, `arm`, `prefix`, `verified`, `render`, `main` |


### `native/tt06`

| Rust file | Lines | Types and functions |
|---|---|---|
| bridge.rs | 90 | `Fit`, `Bridge`, `new`, `add`, `finish`, `apply` |
| confirm.rs | 99 | `run` |
| draft.rs | 180 | `Entry`, `Bank`, `fingerprint`, `fit`, `propose` |
| kernels.rs | 308 | `step_mode`, `pack_panels`, `compare_cache`, `project_mode`, `tile`, `Code`, `Digits`, `pack_code`, `quant`, `check_digits`, `dot_panel`, `integer`, `keep_first`, `position` |
| lookup.rs | 95 | `Table`, `new`, `contains`, `input_row`, `cached` |
| main.rs | 505 | `blocks`, `gguf`, `paths`, `vision`, `model`, `head`, `bridge`, `confirm`, `draft`, `best`, `words`, `prompts`, `prefix`, `Output`, `Lab`, `predict`, `generate`, `reference`, `verify_anchor`, `audit`, `Stats`, `speed`, `render`, `main` |
| short.rs | 45 | `Short`, `new`, `pick`, `tokens`, `close` |


### `native/tt07`

| Rust file | Lines | Types and functions |
|---|---|---|
| body.rs | 159 | `First`, `new`, `selective`, `layer_project`, `run`, `smol_digits` |
| cert.rs | 124 | `Cert`, `new`, `pick`, `check`, `push_winner` |
| main.rs | 681 | `blocks`, `gguf`, `paths`, `vision`, `model`, `head`, `standard`, `run`, `team`, `bridge`, `take`, `smol`, `train`, `best`, `words`, `prompts`, `prefix`, `Case`, `suite`, `Mode`, `Lab`, `step`, `verified`, `Stat`, `rate`, `render`, `bench`, `overall`, `main` |
| smol.rs | 377 | `Block`, `decode`, `at`, `Matrix`, `isum`, `load`, `mul`, `check`, `Layer`, `Net`, `Kv`, `norm`, `rotate`, `new`, `step`, `run` |
| team.rs | 125 | `Job`, `Slot`, `Worker`, `start`, `drop`, `set`, `split` |
| train.rs | 195 | `Stage`, `features`, `fit`, `add`, `Record`, `Learned`, `waves`, `prototypes`, `train` |


### `native/tt08`

| Rust file | Lines | Types and functions |
|---|---|---|
| bound.rs | 210 | `product`, `weight`, `Band`, `Envelope`, `new`, `score`, `pick`, `audit` |
| main.rs | 505 | `blocks`, `gguf`, `vision`, `model`, `head`, `standard`, `run`, `team`, `best`, `words`, `prompts`, `prefix`, `Case`, `suite`, `calibration`, `Lab`, `Reply`, `body`, `live`, `audit`, `Stats`, `rate`, `report`, `main` |


### `native/tt09`

| Rust file | Lines | Types and functions |
|---|---|---|
| attention.rs | 178 | `Stripes`, `new`, `save`, `prefix`, `attend`, `striped` |
| compact.rs | 328 | `Sym`, `Plan`, `expand32`, `project`, `new`, `apply`, `Layout`, `hidden`, `fast`, `pre`, `test` |
| field.rs | 161 | `spiral`, `dot`, `remove`, `orthogonal`, `encode`, `screen` |
| main.rs | 452 | `blocks`, `gguf`, `vision`, `model`, `head`, `standard`, `run`, `team`, `best`, `words`, `prompts`, `prefix`, `Case`, `suite`, `calibration`, `Lab`, `smol`, `field`, `trial`, `step`, `decode`, `check`, `tiny`, `main` |
| readout.rs | 13 | `field_rows`, `query` |
| trial.rs | 156 | `Record`, `eos`, `count`, `measure`, `Ledger`, `new`, `save`, `Stats`, `Trial`, `play`, `show` |


### `native/tt09/long`

| Rust file | Lines | Types and functions |
|---|---|---|
| group.rs | 197 | `group`, `longer`, `long` |
| main.rs | 57 | `blocks`, `gguf`, `vision`, `model`, `standard`, `run`, `team`, `best`, `Case`, `field`, `trial`, `smol`, `main` |


### `native/tt10`

| Rust file | Lines | Types and functions |
|---|---|---|
| common.rs | 42 | `Job`, `jobs`, `save` |
| early_head.rs | 115 | `hinted`, `Direct`, `new`, `pick` |
| empty.rs | 122 | `run` |
| extended.rs | 120 | `suite`, `more` |
| fast.rs | 133 | `resume`, `fork` |
| gg.rs | 314 | `dlopen`, `dlsym`, `Api`, `new`, `name`, `Buffer`, `Raw`, `load`, `apply`, `half`, `Net`, `Kv`, `norm`, `fresh`, `step` |
| main.rs | 823 | `blocks`, `gguf`, `paths`, `vision`, `model`, `head`, `standard`, `run`, `team`, `bridge`, `weights`, `take`, `common`, `empty`, `extended`, `train`, `best`, `words`, `prompts`, `prefix`, `Case`, `suite`, `Mode`, `Lab`, `draft`, `project`, `decode`, `Run`, `Audit`, `audit`, `Stat`, `rate`, `score`, `main`, `stress` |
| reference.rs | 75 | `blocks`, `gguf`, `vision`, `model`, `standard`, `run`, `team`, `best`, `gg`, `common`, `main` |
| train.rs | 218 | `Stage`, `features`, `fit`, `add`, `Record`, `Learned`, `waves`, `prototypes`, `train` |


### `reference/k8dnz`

| Rust file | Lines | Types and functions |
|---|---|---|
| check.rs | 90 | `fixed`, `math`, `turn32`, `signal`, `token`, `vision`, `dynamics`, `emission`, `field`, `recipe`, `wave_b_field`, `wave_field`, `observer`, `main` |


### `reference/k8dnz/src/fixed`

| Rust file | Lines | Types and functions |
|---|---|---|
| math.rs | 9 | `turn32_dist` |
| turn32.rs | 27 | `Turn32`, `from_frac`, `wrapping_add`, `wrapping_sub` |


### `reference/k8dnz/src/signal`

| Rust file | Lines | Types and functions |
|---|---|---|
| token.rs | 101 | `PairToken`, `pack_byte`, `pack_n16`, `unpack_byte`, `to_rgb_pair`, `Rgb`, `new`, `RgbPairToken`, `to_bytes`, `palette16` |


### `reference/k8dnz/src/vision`

| Rust file | Lines | Types and functions |
|---|---|---|
| dynamics.rs | 545 | `Stage`, `MotionEvent`, `is_terminal`, `pair`, `TickRecord`, `State`, `initial`, `record`, `VisionMachine`, `lower_contact`, `new`, `recipe`, `seed`, `emissions`, `snapshot`, `step`, `tests`, `vision_lower_window_wraps_and_checks_both_points`, `vision_shift_only_a_misses_entire_free_period`, `vision_off_axis_rim_miss_is_terminal`, `vision_shift_both_starts_moves_emission_one_tick_earlier`, `vision_accepts_both_upper_diameter_orientations`, `vision_clock_overflow_preserves_state`, `vision_invalid_recipes_are_rejected`, `vision_grid16_matches_independent_modular_equations`, `vision_reset_preserves_landing_record_and_clock` |
| emission.rs | 47 | `sample_pair`, `tests`, `vision_emission_reference_first_pair`, `vision_emission_preserves_dot_identity`, `vision_emission_does_not_invent_invalid_colors` |
| field.rs | 154 | `color_at`, `tests`, `vision_field_six_sector_boundaries`, `vision_field_rejects_invalid_height`, `vision_field_height_and_brightness`, `vision_field_wraps_without_discontinuity_in_phase`, `vision_field_time_period_is_exact`, `vision_field_opposite_colors_are_complementary`, `vision_field_handles_maximum_integer_inputs` |
| recipe.rs | 134 | `Geometry`, `Section`, `centers_x`, `section`, `valid`, `VisionRecipe`, `fixed_v1`, `geometry`, `climb_steps`, `validate`, `VisionError`, `fmt` |
| wave_b_field.rs | 183 | `WaveBField`, `id`, `beta`, `uses_seed_pulse`, `color_at`, `sample_landing`, `temporal_wave`, `seed_pulse`, `triangle`, `effective_seed`, `tests`, `vision_m7g_temporal_wave_invariants`, `vision_m7g_rejects_actual_motion_misses` |
| wave_field.rs | 69 | `triangle`, `split_seed`, `effective_seed`, `color_at`, `sample_landing` |


### `src`

| Rust file | Lines | Types and functions |
|---|---|---|
| blocks.rs | 86 | `half_units`, `codes`, `input`, `dot8`, `Bank`, `new`, `check` |
| field.rs | 180 | `Arc`, `compile`, `project`, `sample`, `apply`, `combine`, `verify`, `time` |
| fit.rs | 167 | `round`, `row`, `dot`, `basis`, `library`, `Fit`, `fit`, `simple`, `Stats`, `count`, `run` |
| gguf.rs | 172 | `bad`, `require`, `Reader`, `bytes`, `tag`, `len`, `string`, `skip`, `Tensor`, `data`, `Model`, `open`, `get` |
| head.rs | 101 | `project`, `restore`, `measure`, `time` |
| main.rs | 136 | `blocks`, `field`, `fit`, `gguf`, `head`, `vision`, `vocabulary`, `investigate`, `main` |
| vision.rs | 122 | `tri`, `wave`, `angle`, `independent`, `rgb_rim`, `Commit`, `attempt`, `verify` |


## 12. File coverage and integrity

The initial codebundle audit is grouped by directory. Included means byte-identical to the submitted source export. Recovered means the file was absent there and was supplied by the working tree. Supplementary launches are listed separately in RESEARCH.sha256.

### Directory `.`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `.gitignore` | Included | 574 | `eaa16edabbae5590` |
| `AGENTS.md` | Recovered | 1311 | `a0a0d6047beb6539` |
| `Cargo.lock` | Included | 153 | `d2dd7818bc5aa1a0` |
| `Cargo.toml` | Included | 185 | `48303e306e36e9e2` |
| `README.md` | Recovered | 11623 | `0d9af56adbc506bc` |
| `SHA256SUMS` | Recovered | 3327 | `da5675a2aca683d3` |
| `TT01.sha256` | Recovered | 1868 | `bdbf436486ee17bc` |
| `baseline.sh` | Included | 1127 | `dfedcf4e4d0b1ab6` |
| `request.sh` | Included | 2243 | `b24ca160f4c1d5e0` |
| `run.sh` | Included | 1005 | `0413d58c5c51604d` |
| `tensortot TT04 installer and benchmark guide.md` | Recovered | 18135 | `28c7d1eb001e43c4` |
| `tensortot_Build_Plan.md` | Recovered | 69476 | `857fbc47b0946666` |
| `time-field.sh` | Included | 137 | `9cb91324f3f160a8` |
| `time-head.sh` | Included | 367 | `b2a69f53c6b4fb99` |


### Directory `docs`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `SETUP.md` | Recovered | 1686 | `d4f222f36e5aa21b` |
| `STARTER.md` | Recovered | 1378 | `ccf33b9155aa8a34` |
| `TT01.md` | Recovered | 8672 | `1b16308ecd303a60` |
| `TT03-plan.md` | Recovered | 68102 | `c2b7238b8cf7dd7a` |
| `TT04.md` | Recovered | 10962 | `93abc325b87efc91` |
| `TT05-files.txt` | Recovered | 4273 | `91dee7fe736ba88c` |
| `TT05.md` | Recovered | 11041 | `6cff22704b10209e` |
| `TT06.md` | Recovered | 11617 | `3f330889632b9ed6` |
| `TT07.md` | Recovered | 13980 | `bc97ffcee6d7e82d` |
| `TT08.md` | Recovered | 6212 | `caf748ba1068c6e5` |
| `TT09.md` | Recovered | 17168 | `0889dd93eba92a86` |
| `TT10.md` | Recovered | 15404 | `4c3dc7c87438ad8e` |


### Directory `evidence`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `field.txt` | Recovered | 361 | `b8d4638e2a813f80` |
| `head.txt` | Recovered | 325 | `436770221b735028` |
| `pilot.txt` | Recovered | 1429 | `9a3c8a95e5132288` |


### Directory `evidence/tt01`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `boy.ids` | Recovered | 370 | `220b02d1a3b06ff1` |
| `forest.ids` | Recovered | 365 | `9348e6cad19c2b98` |
| `ids.sha256` | Recovered | 227 | `3488dd1b6ed77b59` |
| `measurement.md` | Recovered | 1976 | `c241cd4a03939fad` |
| `output.txt` | Recovered | 923 | `4c1278118f639edf` |
| `result.txt` | Recovered | 198 | `3189e42eb858b060` |
| `samples.tsv` | Recovered | 2040 | `33b0a25721650b1e` |
| `story.ids` | Recovered | 372 | `4eccab01db4568ef` |
| `summary.tsv` | Recovered | 205 | `514c28d81d2af41f` |


### Directory `evidence/tt04`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `cases.tsv` | Recovered | 445 | `e4a84a65dd0d60d1` |
| `decode.tsv` | Recovered | 1787 | `5c5a647dacf60dbf` |
| `field.tsv` | Recovered | 31722 | `3b6a43615df982c5` |
| `head.txt` | Recovered | 260 | `0a4ef665ad311e95` |
| `operator.tsv` | Recovered | 1854 | `0f384a52fec0cf06` |
| `summary.txt` | Recovered | 1041 | `15b8c97912d89b25` |
| `verify.tsv` | Recovered | 705 | `092ccccc6a2bedd6` |


### Directory `evidence/tt05`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 1681 | `a174ce15ad41442e` |
| `build.txt` | Recovered | 2332 | `1a71abb35b461b0b` |
| `decode.tsv` | Recovered | 7894 | `b35a90567aba06e6` |
| `operator.tsv` | Recovered | 312 | `bd6af57637247d3a` |
| `summary.txt` | Recovered | 1275 | `a67be2318e9b9f1e` |


### Directory `evidence/tt05/first`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 1681 | `a174ce15ad41442e` |
| `decode.tsv` | Recovered | 7894 | `107be98d0cef2bfa` |
| `operator.tsv` | Recovered | 312 | `4fe1f15b456c0002` |
| `summary.txt` | Recovered | 986 | `bb2db0aa687fc709` |


### Directory `evidence/tt06`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 3966 | `296206578309b312` |
| `build.txt` | Recovered | 2644 | `7d88931a292c2949` |
| `confirm.tsv` | Recovered | 4051 | `53db6b0763557f99` |
| `decode.tsv` | Recovered | 27065 | `2ea1869c6960d687` |
| `summary.txt` | Recovered | 3425 | `01eafef898bb15ad` |


### Directory `evidence/tt06/repeat`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 3966 | `296206578309b312` |
| `build.txt` | Recovered | 2644 | `7d88931a292c2949` |
| `confirm.tsv` | Recovered | 4050 | `890b6df143d2ca9d` |
| `decode.tsv` | Recovered | 27065 | `ff326b889d6e9ffc` |
| `summary.txt` | Recovered | 3423 | `e05518da1ae2a2fd` |


### Directory `evidence/tt07`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 23105 | `dd52ea80593e95e0` |
| `build.txt` | Recovered | 2969 | `d168f879f7e0184e` |
| `decode.tsv` | Recovered | 49828 | `d4fbb7f33bfb9f4a` |
| `overall.tsv` | Recovered | 799 | `75bf869be25405a1` |
| `smol.tsv` | Recovered | 2752 | `1f2cbb1a1517c63b` |
| `summary.txt` | Recovered | 4299 | `da0c0cf6d4ef3f9c` |
| `weights.txt` | Recovered | 259 | `480d73c8e7fe733e` |


### Directory `evidence/tt07/repeat`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 23105 | `dd52ea80593e95e0` |
| `build.txt` | Recovered | 2969 | `d168f879f7e0184e` |
| `decode.tsv` | Recovered | 49818 | `add32b33cb887329` |
| `overall.tsv` | Recovered | 799 | `945b028ff3f25195` |
| `smol.tsv` | Recovered | 2752 | `6e40a40c9ca937fa` |
| `summary.txt` | Recovered | 4297 | `51da9bada8dc1348` |


### Directory `evidence/tt08`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `audit.tsv` | Recovered | 4083 | `84ef083df6dc7c23` |
| `build.txt` | Recovered | 2548 | `b603f367727dbbff` |
| `decode.tsv` | Recovered | 23331 | `0cf6c924ad20b598` |
| `summary.txt` | Recovered | 1425 | `14eb60d6b03601ef` |


### Directory `evidence/tt09`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `build.txt` | Recovered | 1897 | `565f67b467f20a9b` |
| `decode.tsv` | Recovered | 57058 | `f19d7f94f6a0f445` |
| `fixtures.jsonl` | Recovered | 29880 | `f902e18608b12f78` |
| `reference.txt` | Recovered | 997 | `f1122f0ad53d9c0c` |
| `smol-field.tsv` | Recovered | 1777 | `035b946a513d9fe8` |
| `summary.txt` | Recovered | 1368 | `17d409d86f0eb3a1` |
| `tiny-field.tsv` | Recovered | 1737 | `b0a19ba9b83f63a3` |


### Directory `evidence/tt09/long`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `build.txt` | Recovered | 1595 | `b113a7d43af8fa92` |
| `decode.tsv` | Recovered | 1649 | `fa035d1f004af20c` |
| `summary.txt` | Recovered | 285 | `db7b58758e42ace8` |


### Directory `evidence/tt10`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `agreement.jsonl` | Recovered | 13141 | `ddc7b2634becea9c` |
| `agreement.txt` | Recovered | 252 | `ced95ac4c06a3d62` |
| `audit.tsv` | Recovered | 1020 | `737657aebdb02904` |
| `decode.tsv` | Recovered | 35970 | `34a82d2f8493fd0b` |
| `empty.tsv` | Recovered | 1159 | `eeaf6b7fca108de6` |
| `quick.txt` | Recovered | 1871 | `39f6bf4b3b3b3943` |
| `rates.tsv` | Recovered | 4447 | `46e55c76ac1931a8` |
| `stress.tsv` | Recovered | 13129 | `605ff0c1728fb445` |
| `summary.txt` | Recovered | 1749 | `dafed62313839b53` |


### Directory `evidence/tt10/origin`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `history06.txt` | Recovered | 3424 | `e2632dd148d4d8b8` |
| `history07.txt` | Recovered | 4295 | `d3e3654b9b0b7db3` |
| `native.jsonl` | Recovered | 11738 | `c10b7f0a67b8c664` |
| `prior.jsonl` | Recovered | 29880 | `f902e18608b12f78` |
| `reference.txt` | Recovered | 634 | `ea679c734712d5e3` |
| `tt09.txt` | Recovered | 736 | `688a72f22ec61e2d` |


### Directory `history/tt02`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `README.md` | Recovered | 662 | `f4596c3e5d5d49b5` |
| `ids.sha256` | Recovered | 227 | `3488dd1b6ed77b59` |
| `run.sh` | Included | 552 | `9173746bbb5a0673` |


### Directory `history/tt02/native/tt02`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `lab.rs` | Included | 8724 | `31c8f1923695a04b` |
| `model.rs` | Included | 8622 | `826bb02702564acb` |
| `projection.rs` | Included | 4074 | `f09bbe47800c4bd0` |
| `reference.rs` | Included | 6967 | `4f0a071ee4cbdd38` |


### Directory `history/tt02/src`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `blocks.rs` | Included | 2785 | `4cba272d1eca2396` |
| `gguf.rs` | Included | 5460 | `619b2356f30ceab5` |


### Directory `history/tt03`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `README.md` | Recovered | 1822 | `0a1593f1737e0fc8` |
| `control.sh` | Included | 328 | `4296643e33eebce8` |
| `ids.sha256` | Recovered | 227 | `3488dd1b6ed77b59` |
| `review.sh` | Included | 1754 | `50bb5b83927ea588` |
| `run.sh` | Included | 796 | `7da0aea14a94e92d` |
| `stock.sh` | Included | 2280 | `4cba0413c9f0bba7` |
| `tensortot_Build_Plan_v2.md` | Recovered | 68102 | `c2b7238b8cf7dd7a` |


### Directory `history/tt03/baseline`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `boy.ids` | Recovered | 370 | `220b02d1a3b06ff1` |
| `forest.ids` | Recovered | 365 | `9348e6cad19c2b98` |
| `lab.rs` | Included | 8724 | `31c8f1923695a04b` |
| `model.rs` | Included | 8622 | `826bb02702564acb` |
| `projection.rs` | Included | 4074 | `f09bbe47800c4bd0` |
| `story.ids` | Recovered | 372 | `4eccab01db4568ef` |


### Directory `history/tt03/native-control/scripts/tt01`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `common.sh` | Included | 1715 | `ebacb336f1c405f3` |
| `engine.sh` | Included | 4749 | `7b2cd2881b2202e3` |
| `report.sh` | Included | 1659 | `438604d51c530b4b` |


### Directory `history/tt03/results`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `access-final.tsv` | Recovered | 1203 | `6b1d2cc911d714a2` |
| `access.tsv` | Recovered | 863 | `ab776f67db81bd7d` |
| `backend.json` | Recovered | 161 | `72eb793667e8b362` |
| `build-field.txt` | Recovered | 1314 | `d070c632960b1b2b` |
| `build-verify.txt` | Recovered | 1234 | `59469fac65dadfeb` |
| `build.txt` | Recovered | 1314 | `b4f62052c49e0dcf` |
| `decode.tsv` | Recovered | 1005 | `5a7e0ded92b6c82d` |
| `field.tsv` | Recovered | 2211 | `701f3040e13c9896` |
| `result.txt` | Recovered | 391 | `cf76245b35f55df4` |
| `routing.tsv` | Recovered | 1672 | `042bd1d7448aebf5` |
| `stock.jsonl` | Recovered | 3374 | `ee4f454af870a383` |
| `stock2.jsonl` | Recovered | 3371 | `fb1d3bddeb1c247c` |
| `text.sha256` | Recovered | 469 | `5e910ab7257ba6b9` |
| `verify.tsv` | Recovered | 2209 | `4ee89fe29661c02e` |
| `version.json` | Recovered | 21 | `c217411265a3fca3` |


### Directory `history/tt03/results/initial`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `build.txt` | Recovered | 919 | `bc88e2e99d7d5fcb` |
| `decode.tsv` | Recovered | 1010 | `7a3a2fa2e5c12f20` |
| `result.txt` | Recovered | 340 | `6ab43fc28741bfc0` |


### Directory `history/tt03/src`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `access.rs` | Included | 8625 | `e7a38aa4893a4216` |
| `blocks.rs` | Included | 2785 | `4cba272d1eca2396` |
| `fit.rs` | Included | 17604 | `f29cfb858e402714` |
| `fused.rs` | Included | 3815 | `b8ae9d781cfada73` |
| `gguf.rs` | Included | 5460 | `619b2356f30ceab5` |
| `main.rs` | Included | 6371 | `06e417ff49cbd4b7` |
| `packed.rs` | Included | 3125 | `6e4fea77066f7f0b` |
| `panel.rs` | Included | 5895 | `30132fd6dce17fea` |
| `paths.rs` | Included | 2879 | `eddfeba1058afa85` |
| `shared.rs` | Included | 1638 | `4a849bee79d5dfc2` |
| `verify.rs` | Included | 3477 | `a82d032a7252b564` |
| `vision.rs` | Included | 3721 | `9562fc65b3f4eca3` |


### Directory `native`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `README.md` | Recovered | 985 | `8f2a86ac8c9cbcc9` |


### Directory `native/tt01`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `lab.rs` | Included | 7044 | `34eab9c85cd297f0` |
| `model.rs` | Included | 6967 | `4f0a071ee4cbdd38` |
| `projection.rs` | Included | 2793 | `4d641a4479cd7acb` |
| `verify.cpp` | Included | 7211 | `77c53a142c0275e4` |


### Directory `native/tt04/baseline`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `boy.ids` | Recovered | 370 | `220b02d1a3b06ff1` |
| `decode-first.tsv` | Recovered | 1010 | `7a3a2fa2e5c12f20` |
| `decode.tsv` | Recovered | 1005 | `5a7e0ded92b6c82d` |
| `forest.ids` | Recovered | 365 | `9348e6cad19c2b98` |
| `model.rs` | Included | 8622 | `826bb02702564acb` |
| `projection.rs` | Included | 4074 | `f09bbe47800c4bd0` |
| `story.ids` | Recovered | 372 | `4eccab01db4568ef` |
| `verify.tsv` | Recovered | 2209 | `4ee89fe29661c02e` |


### Directory `native/tt04`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `ids.sha256` | Recovered | 227 | `3488dd1b6ed77b59` |
| `native.sh` | Included | 3396 | `abfabcddce42de76` |


### Directory `native/tt04/src`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `anchor.rs` | Included | 5308 | `51a298ee6e65e726` |
| `basis.rs` | Included | 2506 | `6f2b073a386ddd50` |
| `exact.rs` | Included | 9472 | `b64d93666e2b8855` |
| `expanded.rs` | Included | 4340 | `3ef8359fabb3c6ca` |
| `field.rs` | Included | 15935 | `2ab74414d7bb9d35` |
| `fused.rs` | Included | 3828 | `3a534e22ac7df2ae` |
| `joint.rs` | Included | 5872 | `8a74a745cf8512b5` |
| `main.rs` | Included | 1954 | `d5db5cdf9347dc93` |
| `packed.rs` | Included | 3402 | `0c102d971431c59a` |
| `panel.rs` | Included | 5895 | `30132fd6dce17fea` |
| `paths.rs` | Included | 2879 | `eddfeba1058afa85` |
| `shared.rs` | Included | 1638 | `4a849bee79d5dfc2` |
| `transfer.rs` | Included | 1876 | `4ef5c39203931762` |


### Directory `native/tt05`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `field.rs` | Included | 5698 | `8daa899931312890` |
| `live.rs` | Included | 3093 | `f72e59f2fed32839` |
| `main.rs` | Included | 9605 | `3c4c20f624ad94c4` |


### Directory `native/tt06`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `bridge.rs` | Included | 2619 | `f6c3032adf408223` |
| `confirm.rs` | Included | 3946 | `df90e15999031eb0` |
| `draft.rs` | Included | 5875 | `1d1f1c8da062345c` |
| `kernels.rs` | Included | 11890 | `df560c8ebb8aab15` |
| `lookup.rs` | Included | 3294 | `8598b085bf5ea848` |
| `main.rs` | Included | 16800 | `03fbd9e3f21d40d2` |
| `short.rs` | Included | 1251 | `e83e53a830d5f831` |


### Directory `native/tt07`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `body.rs` | Included | 5985 | `99d4f0cda6546429` |
| `cert.rs` | Included | 4733 | `242e6a6faee6e846` |
| `main.rs` | Included | 21586 | `d1a1e173317c9d31` |
| `smol.rs` | Included | 13302 | `1cede400961613da` |
| `team.rs` | Included | 3593 | `01a721977c97d6d7` |
| `train.rs` | Included | 5565 | `137e73d3fa1f1d3b` |


### Directory `native/tt08`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `bound.rs` | Included | 8082 | `0efa158d02c3ac94` |
| `main.rs` | Included | 15668 | `2f091c1f65d91f8a` |


### Directory `native/tt09`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `attention.rs` | Included | 5682 | `c9c0468dba5c8e46` |
| `compact.rs` | Included | 12004 | `a645b6b0a34034a5` |
| `field.rs` | Included | 5136 | `3958f908241621e1` |
| `main.rs` | Included | 13669 | `0f68b6370c2c9f12` |
| `readout.rs` | Included | 363 | `8a081c0c1310ebdc` |
| `reference.sha256` | Recovered | 1791 | `e38f14ba73bdfa6e` |
| `trial.rs` | Included | 5103 | `47f83853817c7d3b` |


### Directory `native/tt09/long`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `group.rs` | Included | 7060 | `7de4cd7910184c46` |
| `main.rs` | Included | 1329 | `b1c198bfca3c29a0` |


### Directory `native/tt10`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `cases.tsv` | Recovered | 691 | `f2a73089cb8e3788` |
| `common.rs` | Included | 1502 | `d65527ceb01fdea9` |
| `early_head.rs` | Included | 4444 | `8e2a57ad6151389b` |
| `empty.rs` | Included | 4652 | `4da0e6928ea89f92` |
| `extended.rs` | Included | 3461 | `381088706bc54ab7` |
| `fast.rs` | Included | 4756 | `910e871ec13ee318` |
| `gg.rs` | Included | 10915 | `89f7262f99033eda` |
| `main.rs` | Included | 27262 | `f0658f60b4e0432d` |
| `reference.rs` | Included | 2284 | `8d03cfae3d32d522` |
| `reference.sha256` | Recovered | 2348 | `da39794fb3418a7b` |
| `train.rs` | Included | 6418 | `9dfed761cd72c065` |


### Directory `reference/k8dnz`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `LICENSE` | Recovered | 397 | `0a56ac7647ce8dd7` |
| `LICENSE-APACHE` | Recovered | 11357 | `c71d239df91726fc` |
| `LICENSE-MIT` | Recovered | 1069 | `3267e2ea03f5b1b1` |
| `NOTICE` | Recovered | 1574 | `cd8742200d69c417` |
| `README.md` | Recovered | 1664 | `87876be64d642507` |
| `check.rs` | Included | 3191 | `31d8e63e00f29e41` |


### Directory `reference/k8dnz/src/fixed`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `math.rs` | Included | 240 | `f0043f09b340bc92` |
| `turn32.rs` | Included | 769 | `3a9f70b389287e29` |


### Directory `reference/k8dnz/src/signal`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `token.rs` | Included | 2822 | `6c1d45984810e45d` |


### Directory `reference/k8dnz/src/vision`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `dynamics.rs` | Included | 13866 | `04a5807fb66da4a7` |
| `emission.rs` | Included | 1192 | `7d50aaf42be0c05b` |
| `field.rs` | Included | 4357 | `e7935a3263a12519` |
| `recipe.rs` | Included | 3185 | `18ddf4115a1fb372` |
| `wave_b_field.rs` | Included | 5043 | `b3ef1dc1a91eb2e8` |
| `wave_field.rs` | Included | 1790 | `c27c975737447deb` |


### Directory `scripts`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `check.sh` | Included | 281 | `e3854a2da89e6644` |
| `codebundle.sh` | Included | 2529 | `d85fa3975a3c0ad7` |
| `tt01.sh` | Included | 2122 | `73d84e3a85363b1b` |
| `tt04.sh` | Included | 3458 | `03e34344073cea9f` |
| `tt05-release.sh` | Included | 1124 | `2e585e586aa794ef` |
| `tt05.sh` | Included | 1867 | `bdccb1702258f019` |
| `tt06.sh` | Included | 1972 | `09dcb134f5d48f0d` |
| `tt07.sh` | Included | 2930 | `4d5c466d0fb028d9` |
| `tt08.sh` | Included | 2031 | `114a8468b0615538` |
| `tt09-compare.jq` | Recovered | 1341 | `dec301d574a16610` |
| `tt09-long.sh` | Included | 1797 | `c760975c152f1918` |
| `tt09-reference.sh` | Included | 962 | `95a97155aa808610` |
| `tt09-stock.sh` | Included | 4494 | `496d9ce8fce45ffe` |
| `tt09.sh` | Included | 3873 | `5398700642673b89` |
| `tt10-agreement.sh` | Included | 674 | `647250a645136cae` |
| `tt10.jq` | Recovered | 1329 | `c940dac23c913c77` |
| `tt10.sh` | Included | 4285 | `c0841ed9dbd1cd3c` |


### Directory `scripts/tt01`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `build.sh` | Included | 1934 | `0131ce763cbd9a6f` |
| `common.sh` | Included | 1715 | `ebacb336f1c405f3` |
| `engine.sh` | Included | 4768 | `5252082126b9131d` |
| `native.sh` | Included | 1261 | `8a73660048fbe77b` |
| `ollama.sh` | Included | 2583 | `73761ae8a136e828` |
| `report.sh` | Included | 1659 | `438604d51c530b4b` |


### Directory `scripts/tt07`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `compare.rs` | Included | 1372 | `911608f89e60316a` |
| `weights.sh` | Included | 1326 | `5a484ce431b96eb8` |


### Directory `src`

| File | Origin | Bytes | SHA-256 prefix |
|---|---|---|---|
| `blocks.rs` | Included | 2785 | `4cba272d1eca2396` |
| `field.rs` | Included | 5351 | `ee0a2103c2f0cf2b` |
| `fit.rs` | Included | 5253 | `6bdbc68f639dfe91` |
| `gguf.rs` | Included | 5460 | `619b2356f30ceab5` |
| `head.rs` | Included | 3509 | `3fb975fe8b61bad3` |
| `main.rs` | Included | 4267 | `09453b724dfe7bd1` |
| `vision.rs` | Included | 3721 | `9562fc65b3f4eca3` |

## Closing record

The highest priority is to measure the remaining cost of correct execution.
Preserve the working controls and avoid broad sweeps of already rejected prediction variants.
Keep the current evidence immutable and add new results beside it.
No new inference experiment is part of this entry.

**End of Entry 001 · TensorTot through TT10**


### END NOTES - DECEMBER 19 2026 - 12:10 CST

### BEGIN NOTES - DECEMBER 29 2026 - 15:10 CST

The **95.62% elimination of logical block visits in GFA07** may be one of the more consequential findings in our TensorTot research because it represents a fundamentally different approach to acceleration.

Instead of making the processor perform the same mathematics faster, we are investigating how to make portions of that mathematics unnecessary in the first place.

That distinction has significant implications for computational complexity, memory bandwidth, energy consumption and potentially the hardware required to run large language models.

## **1. What we actually achieved**

Logical block visits eliminated

# **95.62%**

Reduction factor in block visits

# **22.83×**

Combined operator acceleration

# **2.434×**

Adaptive operator acceleration

# **3.188×**

**Logical workload comparison**

Illustrative representation of 1,000 block visitsNormalized illustration, not the original experimental block count.

Most importantly, the experimental bitwise verification passed. Under the tested favorable sparse input conditions, we obtained identical operator results without visiting the majority of the logical weight blocks.

We have not yet established equivalent savings in physical memory traffic or complete token generation.

## **2. Why this is fundamentally different**

Most conventional LLM acceleration techniques focus on executing the existing workload more efficiently.

| Technique            | Primary mechanism                          |
| -------------------- | ------------------------------------------ |
| Quantization         | Reduce weight representation size          |
| SIMD                 | Perform multiple operations simultaneously |
| GPU acceleration     | Parallelize calculations                   |
| Batching             | Share weight reads across inputs           |
| Speculative decoding | Verify multiple predicted tokens           |
| GFA07                | Avoid visiting unnecessary logical blocks  |

GFA07 is particularly interesting because its mechanism could potentially coexist with all the other techniques.

We are not necessarily replacing quantization, SIMD or GPU acceleration. We are potentially reducing the workload those technologies need to execute.

## **3. The mathematical implications**

Consider a conventional matrix-vector multiplication:

\\[ y_i=\sum\_{j=1}^{n}W\_{ij}x_j \\]

Normally, a dense implementation evaluates every weight contribution.

However, if an input component is exactly zero:

\\[ W\_{ij}\times 0=0 \\]

The corresponding multiplication is mathematically unnecessary.

If an entire activation block is zero, its corresponding weight block can potentially be bypassed, subject to the numerical semantics of the implementation.

Conceptual illustration of exact activation-based block elimination.

This introduces the possibility that the amount of computation performed becomes dependent on the mathematical structure of the current input, rather than solely on the size of the model.

For a matrix with \\(m\\) rows and \\(n\\) columns, conventional dense evaluation has complexity:

\\[ O(mn) \\]

If only \\(k\\) input coordinates need evaluation and we can access them efficiently:

\\[ O(mk) \\]

The model retains all its original weights and dimensions, but its effective computational workload becomes conditional.

The difficulty is establishing how frequently real model activations permit this reduction.

## **4. The implications for Glimmer 1.5 30B**

Our Glimmer model is approximately 15.69 GB in its quantized representation. Running it on your 8 GB MacBook Pro makes memory capacity and weight movement particularly important.

Imagine if we could translate logical block elimination into proportional physical weight reads across the entire model.

| Weight traffic eliminated | Hypothetical remaining traffic per full pass |
| ------------------------- | -------------------------------------------- |
| 0%                        | 15.69 GB                                     |
| 25%                       | 11.77 GB                                     |
| 50%                       | 7.84 GB                                      |
| 75%                       | 3.92 GB                                      |
| 90%                       | 1.57 GB                                      |
| 95.62%                    | 687 MB                                       |
| 99%                       | 157 MB                                       |

At 95.62%, the hypothetical weight traffic of a 30-billion-parameter model would fall below 700 MB per pass.

**The model would retain its 30 billion parameters, but potentially access only a small fraction of them for a particular calculation.**

That would be somewhat analogous to dynamic expert routing, except that we would be attempting to discover conditional computation within an existing dense model without retraining it.

This is a theoretical extrapolation, not a measured Glimmer result. Physical storage layout, quantization metadata, operating system paging and activation density could substantially limit these savings.

## **5. What this could mean for token output**

Our earlier stock Glimmer benchmark achieved approximately 0.019 tokens per second.

The following calculator illustrates how end-to-end performance might change depending on how much inference time is affected by block elimination.

### **Hypothetical inference acceleration**

Block elimination

**95.62%**

Inference time eligible for elimination

**80%**

Additional overhead (% of original time)

**5%**

Estimated speedup

# **3.51×**

Estimated tokens/s

# **0.067**

Original seconds/token

# **52.6**

Estimated seconds/token

# **15.00**

Amdahl's law model. Assumes eliminated visits remove proportional eligible execution time. Not an actual benchmark.

This also explains why eliminating 95.62% of logical block visits produced a measured 3.188× adaptive operator acceleration rather than a 22.83× acceleration.

The remaining work and the cost of identifying, accessing and processing the necessary blocks still matter.

## **6. How this connects to the original K8DNZ vision**

I think there is a particularly interesting relationship between this discovery and our original frustum mechanism.

In K8DNZ, the entire color field exists, but the trajectory determines which portions of the field influence the emission.

We do not need to materialize or evaluate every possible point on the frustum to determine the final color pair.

Conceptual correspondence between the original frustum and selective tensor evaluation, not an implemented GFA07 geometry.

Applied to tensors, the corresponding principle would be:

- The frustum represents the complete weight field.
- The input determines the necessary computational trajectory.
- The trajectory identifies which portions of the field contribute.
- Unnecessary portions remain unvisited.
- The final emission preserves the required mathematical result.

This is closer to the original vision than simply using the frustum as an alternative storage format for weights.

The objective becomes **selective mathematical traversal rather than exhaustive mathematical evaluation.**

## **7. Combining this with GLIMMER04**

GLIMMER04 demonstrated a different form of acceleration: sharing packed weight reads across multiple inputs.

GFA07 and GLIMMER04 address two distinct sources of redundant work.

| Method                | Redundancy addressed                                |
| --------------------- | --------------------------------------------------- |
| GLIMMER04             | Repeated weight reads across inputs                 |
| GFA07                 | Unnecessary logical block visits                    |
| Potential combination | Visit necessary blocks and reuse them across inputs |

A combined mechanism could potentially load a necessary weight block once, apply it to every relevant input and discard it before proceeding.

There is an important complication, however. Different inputs may require different blocks. As more inputs are combined, the union of necessary blocks may become larger.

**Effect of combining independent sparse inputs**

Assuming each input independently requires 4.38% of blocks.

1 input

4.4%

2 inputs

8.6%

4 inputs

16.4%

8 inputs

30.1%

16 inputs

51.2%

32 inputs

76.1%

Expected fraction of blocks required by at least one input. Real activation patterns may be correlated.

This suggests another interesting mathematical opportunity: identifying inputs that share similar active regions, allowing both selective traversal and weight reuse to remain effective.

We cannot simply multiply the GLIMMER04 and GFA07 acceleration figures and claim the resulting inference speedup.

## **8. The greatest remaining opportunity**

The most significant question is whether we can extend exact block elimination beyond naturally sparse inputs.

There are several mathematical avenues worth considering.

| Mechanism                      | Potential opportunity                                              |
| ------------------------------ | ------------------------------------------------------------------ |
| Exact zero elimination         | Bypass blocks that cannot contribute                               |
| Algebraic cancellation         | Eliminate contributions that provably cancel                       |
| Shared gradient fields         | Replace repeated calculations with shared mathematical expressions |
| Recursive state updates        | Reuse previous results when inputs change                          |
| Certified numerical bounds     | Avoid calculations that provably cannot affect a required decision |
| Hierarchical block elimination | Reject entire groups of blocks with a single inexpensive check     |

The hierarchical approach is especially interesting. Rather than individually checking thousands of blocks to determine whether they are needed, we could investigate whether a compact mathematical representation allows us to reject entire regions of a tensor at once.

This would reduce both the computation and the cost of deciding which computation to perform.

## **9. What we still need to establish**

The decisive unknown is whether actual transformer activations exhibit enough exploitable structure.

Modern dense transformer models often produce predominantly nonzero activations. Near-zero values cannot automatically be treated as zero without introducing approximation.

We therefore need to distinguish three levels of success:

- **Operator-level exactness:** Identical mathematical outputs under tested inputs. GFA07 demonstrated this.
- **Real-model applicability:** Comparable elimination using naturally occurring Glimmer activations. Not established.
- **End-to-end acceleration:** Faster token generation while preserving model behavior and autoregressive state. Not established.

The 95.62% result is conditional, but it establishes that our implementation can exploit favorable structure when that structure exists.

## **10. My assessment**

I consider GFA07 particularly important because it shifts the research question from:

> How can we calculate billions of weight contributions faster?

To:

> How many of those weight contributions actually need to be calculated, and can we determine that mathematically before accessing them?

The latter question potentially offers a much higher ceiling than conventional execution optimization alone.

If we can discover inexpensive, exact mathematical laws that identify unnecessary regions of real weight fields, we could potentially reduce computational requirements without reducing model size, changing trained weights or sacrificing output accuracy.

That would bring together several of our strongest research directions: deterministic field representations, mathematical compression, conditional tensor evaluation, shared computation and the original K8DNZ trajectory mechanism.

**The 95.62% finding is not yet a breakthrough in general LLM inference, but it is a concrete demonstration of a mechanism that could contribute to one.**

### END NOTES - DECEMBER 29 2026 - 15:10 CST

### BEGIN NOTES - DECEMBER 29 2026 - 19:15 CST

The **87.5% reduction in logical block visits** is significant because we have demonstrated that eight independent activation inputs can share a single traversal of the weight field without sacrificing mathematical correctness.

However, accessing the weights and performing the calculations are two different costs. We have substantially reduced the former, but not yet the latter.

## **1. Visualizing what we achieved**

Imagine each colored square represents a block of model weights.

### **Conventional packed operator**

Each input independently traverses the same weights.

Logical block visits

# **212,992**

Execution time

# **4,046 µs**

### **TensorTot Shared8 operator**

All eight inputs share one weight traversal.

Logical block visits

# **26,624**

Execution time

# **3,628 µs**

We eliminated **186,368 redundant logical block visits** while producing the same 8,192 bitwise-identical scores.

## **2. Why haven't we achieved an 8× speed improvement?**

Compare the reduction in work with the reduction in execution time.

**Logical block visits**

Conventional

212,992

TensorTot

**26,624**

## **87.50% reduction**

**Execution time**

Conventional

4,046 µs

TensorTot

3,628 µs

## **10.33% reduction**

The reason is that we still need to calculate eight independent mathematical results.

Consider a simplified weight vector:

\\[ W=[2,4,6,8] \\]

And two different activation vectors:

\\[ X_1=[1,3,5,7] \\]

\\[ X_2=[7,5,3,1] \\]

We can load the weights once, but we still need to calculate:

\\[ Y_1=2+12+30+56=100 \\]

\\[ Y_2=14+20+18+8=60 \\]

Sharing the weights does not automatically eliminate the multiplication and accumulation operations.

| Operation                     | Conventional | Shared8            |
| ----------------------------- | ------------ | ------------------ |
| Logical weight traversals     | 8            | 1                  |
| Independent activation inputs | 8            | 8                  |
| Required output scores        | 8            | 8                  |
| Dot-product arithmetic        | Full         | Still largely full |

Additionally, modern CPUs cache recently accessed weights. Eight logical visits do not necessarily mean eight physical memory or SSD reads. This limits how much time eliminating those visits can save.

## **3. What is our current bottleneck?**

There are two distinct bottlenecks.

Potential remaining bottlenecks

Area improved by TensorTot

**At the operator level:** arithmetic, quantization handling, SIMD execution and accumulation are likely consuming much of the remaining time.

**At the full-model level:** SSD bandwidth and insufficient physical memory are likely major constraints. Your 30B model is almost twice the size of your entire physical RAM.

We previously measured approximately 13.12 seconds just to sequentially read the model from the SSD, compared with approximately 52.7 seconds for a stock token generation measurement. These were separate experiments, so they do not establish an exact breakdown of inference time.

GFA09 should give us a much better understanding of how these costs interact.

## **4. How much acceleration is theoretically possible?**

Amdahl's law describes why eliminating one type of work does not eliminate the entire execution cost.

The following interactive calculator assumes that weight traversal becomes eight times faster while everything else remains unchanged.

### **Potential acceleration calculator**

Original time spent traversing weights

## **50%**

0%

50%

100%

Theoretical speedup

# **1.78×**

Execution time reduction

# **43.75%**

Weight traversal

Remaining computation

Illustrative mathematical model, not a measured TensorTot performance prediction.

## **5. Can we overcome the remaining bottleneck?**

Potentially, yes. I see four major avenues.

| Approach                            | Potential                                          | Status             |
| ----------------------------------- | -------------------------------------------------- | ------------------ |
| Shared weight traversal             | Reduce redundant weight access                     | Proven             |
| Shared arithmetic                   | Reduce independent calculations                    | Unsolved           |
| Direct compressed-field computation | Avoid materializing or decoding weights repeatedly | Experimental       |
| Explicit SSD streaming              | Reduce memory pressure and inefficient paging      | Partially explored |

The second approach is particularly interesting in relation to our original K8DNZ vision.

Currently, we are effectively doing this:

\\[ Y_1=WX_1,\quad Y_2=WX_2,\quad\ldots,\quad Y_8=WX_8 \\]

We have learned to share \\(W\\).

What if we could also identify a common mathematical component among the activation vectors?

\\[ X_i=C+R_i \\]

Then:

\\[ Y_i=WC+WR_i \\]

The common component \\(WC\\) would only need to be calculated once. If the residuals \\(R_i\\) could be represented inexpensively, we could potentially eliminate redundant arithmetic as well as redundant weight access.

### **Potential next mathematical breakthrough**

Hypothetical decomposition. The illustrated common-component proportions have not been demonstrated in real activations.

This differs from GFA08's failed temporal reuse mechanism. We would not require activation values to remain unchanged; we would look for mathematical structure among changing values.

The challenge is finding that structure cheaply, preserving quantization scales and maintaining numerical correctness. There is no guarantee that the residuals will be inexpensive enough.

## **6. Our progress toward the larger objective**

**Eliminate redundant weight traversals**

87.5% logical reduction verified with real activations.

**Preserve mathematical correctness**

8,192 bitwise-identical scores per operator in GFA08.

**Demonstrate native inference acceleration**

GFA09 currently being tested.

**Eliminate redundant arithmetic**

Remaining mathematical research opportunity.

**Achieve 10× end-to-end inference acceleration**

Long-term objective, not yet demonstrated.

**My assessment:** the 87.5% result is worth preserving. We have solved one part of the problem, but we haven't solved the entire computational problem.

If we can combine shared weight traversal with shared arithmetic and efficient SSD streaming, we could achieve substantially greater acceleration. Before designing another experiment, however, I want to see the actual GFA09 tokens-per-second results. That will help us determine which bottleneck deserves our attention rather than continuing to optimize in isolation.

### END NOTES - DECEMBER 29 2026 - 19:15 CST


### BEGIN NOTES - DECEMBER 29 2026 - 20:50 CST

# **TensorTot GFA12 — Results summary**

**Yes. These experiments were performed on the actual, full Glimmer 1.5 30B Q4_K model**, not a smaller model, isolated tensor simulation or synthetic benchmark.

The experiments measured consecutive token generation for a single sequence on your 2019 Intel MacBook Pro with 8 GB RAM.

## **1. Major achievements**

Peak measured token throughput

# **1.5769 tok/s**

Observed peak throughput ratio

# **76.26×**

Compared with short stock baseline

Equal-length verified acceleration

# **9.44×**

Stock logit equivalence

# **100%**

606,144 checked values per arm

Single-position acceleration

# **3.30×**

24-position proposal acceptance

# **100%**

23 of 23 proposals accepted

## **2. Actual token generation performance**

Measured tokens per second — higher is better

Stock CPU

**0.0207**

TensorTot Stream1

**0.0682**

TensorTot Window24 (3-token cap)

**0.1952**

TensorTot Window8

**0.5321**

TensorTot Window16

**1.0501**

TensorTot Window24

**1.5769**

Measured decode throughput on Glimmer 1.5 30B. Generation lengths differ between configurations.

| Configuration   | Tokens generated | Total time   | Seconds/token | Throughput ratio vs stock |
| --------------- | ---------------- | ------------ | ------------- | ------------------------- |
| Stock CPU       | 3                | 145.089 s    | 48.363        | 1.00×                     |
| Stream1         | 3                | 43.967 s     | 14.656        | 3.30×                     |
| Window24 capped | 3                | 15.368 s     | 5.123         | 9.44×                     |
| Window8         | 24               | 45.101 s     | 1.879         | 25.73×                    |
| Window16        | 16               | 15.237 s     | 0.952         | 50.78×                    |
| **Window24**    | **24**           | **15.220 s** | **0.634**     | **76.26×**                |

## **3. How significant is this improvement?**

Stock Glimmer

# **48.36 s**

Time per token

TensorTot GFA12 peak

# **0.634 s**

Average time per token

At peak utilization, TensorTot generated **24 tokens in less than one-third of the time stock Glimmer required to generate a single token**.

Furthermore, our single-position streaming architecture achieved 3.30× acceleration without relying on successful multi-token prediction. That is an important independent achievement.

## **4. Mathematical correctness**

| Verification                  | Result                                |
| ----------------------------- | ------------------------------------- |
| Stock token IDs               | 3/3 exact per checked arm             |
| Stock logit values            | 606,144/606,144 exact per checked arm |
| Window8 vs Window24 token IDs | 24/24 exact                           |
| Window8 vs Window24 logits    | 4,849,152/4,849,152 exact             |
| Window24 accepted proposals   | 23/23                                 |
| Additional model quantization | None                                  |
| Model size reduction required | None                                  |

We achieved these results without further reducing the model's existing quantization precision.

## **5. Original research targets**

Original TensorTot target

**10×**

Revised primary target

**14×**

Stretch target

**20×**

GFA12 peak observed ratio

**76.26×**

Our peak observed throughput ratio exceeds all three original targets. However, the strictly matched three-token benchmark achieved 9.44×, and general-purpose generation has not yet been qualified.

## **6. Important limitations**

For scientific credibility, we need to preserve the following distinctions:

- The prompt was a highly predictable repeating-colors sequence.
- The stock benchmark stopped after three tokens.
- There is no completed 24-token stock comparison.
- The 76.26× figure is an observed throughput ratio across unequal generation lengths.
- The 1.5769 tok/s result is actual measured generation throughput, not an estimate.
- Prompt processing time is excluded.
- Performance on ordinary conversational, mathematical and programming prompts remains unverified.

## **7. Final assessment**

**GFA12 represents our first major end-to-end inference breakthrough on Glimmer 1.5.**

We progressed from optimizing isolated mathematical operations to generating consecutive tokens using the full 30-billion-parameter model.

| Research milestone                      | Best result      |
| --------------------------------------- | ---------------- |
| GFA09 aggregate eight-stream throughput | 0.1624 tok/s     |
| GFA10 aggregate eight-stream throughput | 0.1678 tok/s     |
| **GFA12 single-stream peak throughput** | **1.5769 tok/s** |

These earlier eight-stream results are included for historical context, not as directly comparable benchmarks.

The most important next objective is preserving the 3.30× streaming improvement while developing a more capable candidate generator that can sustain high acceptance rates across ordinary prompts.

We should lock in GFA12 as a major research milestone. **We have successfully run Glimmer 1.5 30B at over 1.5 tokens per second on an Intel laptop with only 8 GB of RAM under favorable generation conditions.**

### END NOTES - DECEMBER 29 2026 - 20:50 CST
