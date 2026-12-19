# Which calculation changed the answer?

On the original 90 starts, Mixed and Blend both failed at step 64 of novel4. The initial text was “One day my friend saw a white ball”. Dense selected ID 9115. The alternative selected 1033.

## Swap the cache and the current calculation

At each disagreement, fork both caches and rewind by one position. Compute the current token with each arithmetic path on the other path's history. The final head evaluates all unique Q8 rows in this diagnostic.

| History through step 63 | Current calculation | Chosen ID |
|---|---|---:|
| Mixed | Mixed | 1033 |
| Mixed | Paired | 1033 |
| Paired | Mixed | 9115 |
| Paired | Paired | 9115 |

The winner followed the cached history. On this step the maximum difference between Mixed and Paired final coordinates was 0.000988007. Two quantized head input codes changed. The score of 9115 minus the score of 1033 went from +0.000931740 for Dense to −0.002347946 for Mixed.

## Keep the persistent state intact

Fence uses three activation digits until the last feed-forward module. After the final attention write, no part of that last feed-forward result is saved as a future key or value. Fence can skip that module on nonfinal prompt positions and use two digits there on decoding positions. The code checks the newly written keys and values bit for bit against Paired after each step.

This fixed novel4 but exposed two other near ties. At unseen2 step 11 Dense picked 716 and Fence picked 4802. At prior-new0 step 27 Dense picked 450 and Fence picked 1205.

Guard saves the residual just before the final feed-forward module. Whenever the two highest distinct row scores differ by at most 0.1 it recomputes that module with three digits and scores again. The retry uses its own checkpoint. The simultaneous Paired run serves as an independent check of the recovered vector. Neither Paired's answer nor the Dense winner enters the retry decision.

This threshold was introduced after observing the original errors. It is a heuristic. We added eight cold starts of 96 tokens after choosing it. On those starts 38 retries made no changes. The final 106 cases include the original 90 and two groups of eight. A total of 439 retries changed two decisions. Guard and Paired matched all 7,808 fixed-history decisions. Mixed matched every decision on 105 of 106 starts and Fence on 104.

## Reproduce this diagnostic

Run at repository root with the pinned checkpoint. The first 90 prompts are stored as input IDs and caps only in starts.tsv. The other sixteen are fixed strings in main.rs.

```bash
bash scripts/tt12-repair.sh
d="$(cat runs/tt12/latest-repair)"
cat "$d/changes.tsv"
```

Each path receives Dense's previous token. The exchange test runs after a disagreement, outside the selection logic. Compare rows of repair.tsv with the saved evidence. The diagnostic uses an empty embedding lookup table, the original full output projection and a common history. It provides no throughput measurement for Guard. A pass here does not certify arbitrary prompts.

The q8_changes and max_delta columns compare the failing approximation to Paired. The last two columns report the Dense winner's score minus the rival's in the Dense and failing states. The paired_on_mixed and mixed_on_paired columns always test the cache swap, including the two Fence failures.
