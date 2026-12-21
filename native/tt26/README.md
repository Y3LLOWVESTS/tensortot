# TT26 · Direct correction of two frozen predictors

Can a cheap context correction or a verified pair bring TT24 and TT25 to complete agreement at 400× Dense? Four hybrids passed the reply test here. The best took 264.13 µs per emitted token against a 3.347 µs budget. The original profiles remain unchanged.

## Reproduce

Run from the TensorTot root. Bash, awk and shasum suffice for evidence checks. For generation use an Intel Mac with AVX2 and FMA, Command Line Tools and Rust (recorded with rustc 1.96.1). Place stories15M-q4_0.gguf in models/ or ~/Downloads/ or set TINY_GGUF to its absolute path. Expected SHA-256 is 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04. No model download or Ollama server is involved. The runner prepares the frozen TT21 teacher cache if missing and checks the recipe, source, prompt and teacher hashes.

```bash
bash scripts/verify-tt26.sh
bash scripts/tt26.sh micro
bash scripts/tt26.sh stress
bash scripts/tt26.sh full
cat "$(cat runs/tt26/latest-full)/summary.txt"
```

Each level runs independently. Micro selects the first three screen cases. Stress uses 15 cases with two passes through the experimental decoders, reversing the order on the second pass. Dense and TeamDense run once per case. Full uses a single rotated pass over 152 TT21 cases and eight additional TT24 cases. This includes the screen prompts, so the totals overlap. These are established evaluation prompts. Avoid treating all 160 as fresh data after development. Generation is greedy at batch one with a fresh cache per prompt, the same input IDs, token limit and stop ID 2. A stop ID counts if generated.

See [stress](../../evidence/tt26/stress/summary.txt) and [full](../../evidence/tt26/full/summary.txt). Each folder contains the build record, per-case ID vectors and nanoseconds in replies.tsv, reference-history counts in audit.tsv, a summary and SHA-256 checks. The verifier compares saved vectors and first differences against Dense, checks case counts and reconciles Proof corrections with each profile's audited mistakes. TeamDense is asserted equal at runtime, then logged using the shared reference vector. New runs write unique directories under runs/tt26. Compare IDs and matches across runs. Elapsed times vary.

## What changed

[main.rs](main.rs) links the existing model code and constructs the prompts. [direct.rs](direct.rs) reads [TT24 suffix blend wide](../../research-models/profiles/tt24-suffix-blend-wide.tsv) and [TT25 frontier gradient wide](../../research-models/profiles/tt25-frontier-gradient-wide.tsv) directly. It reuses the original score functions and reference decoder without invoking either search loop. The teacher tables use 32,705 training decisions with prompt-prefix overlap checks. Calibration, preparation and fitting are outside throughput. The K8DNZ observer and frozen profiles are unchanged.

* **Gate** advances the TT21 recurrent state on each prompt and emitted token. It adds a context correction to the log vote of candidates with raw support at least the original winner's raw support divided by 32, rounded down. This can reorder the list but cannot recover an absent candidate.
* **Mix** adds [signed votes](votes.rs) from the earlier attention-address classifier trained in mode 6. It adds the vote divided by 1,450 to the Gate score. A vote above 512 also admits weak or missing candidates. Newly admitted missing tokens start with at least one unit of support. The audit's mix_covered measures the union before low-support filtering, an upper bound on what reranking alone could fix.
* **Proof** feeds the original draft token to the TT20 bounded output projection. It scores that row early to improve the incumbent, tests competing rows against bounds and evaluates surviving competitors. The six-layer Simd path supplies the state and the verifier chooses every token. Only committed IDs advance the draft. The Simd control runs the same body with an unseeded head. Agreement here is empirical for these inputs.
* **Pair** uses Gate and the TT19 two-position kernel when the log score gap reaches 1.8, the hint is nonterminal and two slots remain. The second position uses the proposed token. If the verified first token disagrees, rewind the speculative KV entry. Otherwise use the second position with an unseeded head. Both positions must pass through the transformer. Margin only controls speculation.

## Full measurements

| Path | tokens/s | × Dense | × TeamDense | identical / 160 | correct on Dense histories / 12,352 |
|---|---:|---:|---:|---:|---:|
| Dense | 746.9 | 1.00 | 0.40 | 160 | reference |
| TeamDense | 1,844.8 | 2.47 | 1.00 | 160 | — |
| Simd | 3,762.6 | 5.04 | 2.04 | 160 | — |
| TT24 | 617,624.5 | 826.95 | 334.78 | 0 | 5,621 |
| Gate24 | 325,079.6 | 435.25 | 176.21 | 0 | 6,123 |
| Mix24 | 175,246.7 | 234.64 | 94.99 | 0 | 6,419 |
| Proof24 | 3,786.0 | 5.07 | 2.05 | 160 | — |
| Pair24 | 3,660.0 | 4.90 | 1.98 | 160 | — |
| TT25 | 461,126.7 | 617.41 | 249.95 | 0 | 5,764 |
| Gate25 | 254,632.5 | 340.93 | 138.02 | 0 | 6,167 |
| Mix25 | 151,529.6 | 202.88 | 82.14 | 0 | 6,450 |
| Proof25 | 3,780.8 | 5.06 | 2.05 | 160 | — |
| Pair25 | 3,630.6 | 4.86 | 1.97 | 160 | — |

Throughput pools emitted IDs over timed seconds. Each fast autonomous decoder runs 12 fresh generations per timing, averaging the time and saving the last vector. Checked paths include prefill, draft work, cache updates, corrections and discarded pair work. The separate Dense-history audit feeds the correct prefix after every decision to isolate local mistakes. Autonomous generation only receives prompt IDs and its own history. A whole match requires identical ordered IDs and length.

## Where the time and errors went

Gate24 fixed 1,372 decisions and spoiled 870. Gate25 fixed 1,281 and spoiled 878. Mix25 still missed 5,902 decisions. On 824 of those, the correct token was absent even from the expanded candidate union. The remaining 5,078 were lost to filtering or ranking. During independent generation Mix25 missed the first token on 70 prompts and diverged by token ten on all 160. Fixing the shortlist alone cannot close this gap.

Proof24 corrected 6,731 hints and Proof25 corrected 6,588. The measured Proof24 breakdown per output was 20.47 µs amortized prefill, 3.78 µs draft, 196.76 µs body and 42.42 µs head plus timing and loop overhead. Its advantage over Simd was only 0.62% in one full pass. The small difference could be timing variation. Pair24 kept 2,051 of 2,649 speculative second positions. Pair25 kept 2,148 of 2,776. Both lost throughput after charging rejected work.

At 400× the full time allowance is 3.347 µs. Even a free vocabulary head leaves the measured Proof24 body about 59 times over budget. As an illustrative calculation, Gate24 already takes 3.076 µs per draft ID. If that cost transferred to correct histories, the remaining 0.271 µs could pay for a 196.76 µs body on only about 0.14% of positions, even with free error detection and free state restoration. Gate24 misses about 50.4% on reference histories. This estimate applies to this simple fallback design. A different computation might change the cost.
