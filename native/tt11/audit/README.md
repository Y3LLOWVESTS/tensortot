# TT11 A · Locate Rapid's errors

Rapid estimates the result after the first attention update. For a given correct history, it can emit only one of 256 fixed token IDs. Whichever ID Dense chooses is either absent, present but ranked incorrectly, or selected. These three counts partition every decision. A correct shortlist alone cannot fix a poor estimate of the state.

Run `bash scripts/tt11.sh screen` from the repository root. Open the new launch directory printed by the runner. In warm-audit.tsv, add columns down the 18 fixed starts. The cold-prompt audit is called fresh-audit.tsv. Full mode adds confirm-audit.tsv. These are comparisons at the same history, independent of the live speed measurements. Each audit starts at the dense prefix and feeds the true next input to the draft on every step.

- covered256 counts membership. The code independently checks that the real final state selects the real winner on the restricted rows exactly when it is present.
- rapid, inside_wrong and outside sum to steps.
- rescore256 and rescoreAll use the same estimated state with normal head quantization. Comparing them holds the estimate fixed. Rapid itself composes the linear map directly into the 256 scores, so its score rounding differs.
- top8 is the count with the true winner among Rapid's eight highest scores. Equal scores favor smaller IDs.
- gap3_wrong counts wrong guesses with a leading score gap of at least three. Even one counterexample disqualifies that threshold as a certificate.
- adjacent_hits counts overlapping pairs of successful Rapid decisions on correct history. It is not live acceptance.
- larger, winners, rank and fold are the ablations described in the sibling experiment folders. coveredRank is the maximum possible with the revised 256 IDs. fold_same_rank measures pairwise agreement between the two drafts.
- bigram uses the most frequent observed follower without gating. Unseen inputs use the default ID zero for this diagnostic only. Live routing requires evidence.

The separate pair test deliberately alternates correct and incorrect proposals. It compares both final normalized states and every layer's newly written keys and values bit for bit. It also checks the position immediately after rollback. The diagnostic trial never supplies a proposal to the timed decoder.
