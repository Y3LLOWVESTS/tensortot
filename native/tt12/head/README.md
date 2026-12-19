# Can compressed output weights safely rule out losing tokens?

Band4 and Band7 evaluate the full six-layer TeamDense state. Combined uses the three-digit paired body with Band4. Blend uses the mixed-precision body with Band4.

The output has 32,000 IDs and 15,072 unique rows. The smallest token ID wins an exact tie. First evaluate the 256 seed rows at original precision and reuse the TT08 anchor bound to discard whole suffixes. For each remaining row compress the signed Q8 code into a cell of 16 or two adjacent integers. With cell index k, the midpoint is 16k − 120.5 or 2k − 127.5. Preserve the original block scale. Store two 4-bit cells per byte or one 7-bit cell per byte.

Precompute the Euclidean norm of the difference between the original row and its midpoint reconstruction. By Cauchy–Schwarz an upper score is the midpoint dot product plus that norm times the quantized query norm. The code includes a positive rounding allowance of 0.00004 times one plus query norm. Construction checks row norms below one on this checkpoint. Signed activation bytes exclude −128. For four bits, an i16 partial sum has magnitude at most 16 × 15 × 127 = 30,480. Seven-bit products are widened after each pair.

Skip a row only when its upper score is strictly below the incumbent. Rescore every remaining contender with the original Q8 weights. This preserves the winner for the supplied state subject to the numerical bounds. It cannot repair error in that state. The compact weights coexist with the original weights, so the test measures work saved. Total storage increases.

```bash
bash scripts/tt12.sh screen
d="$(cat runs/tt12/latest)"
cat "$d/warm-rates.tsv"
```

The audit compares every seed, bound, discarded suffix and final winner with full projection over 1,280 Dense states. Of 19,292,160 possible row evaluations, 11,282,496 survived the suffix cutoff including seeds. Four bits required 347,178 original Q8 scores and seven bits 328,644. Both incur the midpoint scans. Read timing from the paired live runs. The row counts alone overstate the speed benefit.
