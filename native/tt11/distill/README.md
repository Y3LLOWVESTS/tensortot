# TT11 B · Train for the winning token

Run `bash scripts/tt11.sh screen` from the root. Compare the audit columns within a prompt and warm-rates.tsv across free-running replies. Run full for the additional confirmation set. This experiment fits at startup. No checked-in answers or trained model are required.

The legacy Rapid control uses the original 16-start TT10 transform. We then form 64 distinct calibration prompts by crossing eight nouns with eight endings. On each start a complete threaded dense teacher supplies up to 64 greedy decisions. The student's input is the normalized first-attention state reached with the same token history. It never sees the current answer at inference. Evaluation prompts cannot equal a training start. Similar language and repeated continuations are possible. This is an in-domain study.

1. Larger fits a regularized affine map on the new sample, keeping Rapid's 256 output rows. Both the calibration distribution and sample count change. The new input also uses the same three-digit first attention as the deployed draft. The effect cannot be attributed to sample count alone.
2. Winners keeps that map and chooses 256 rows by observed winning frequency, breaking count ties with the old calibration order. This intermediate control is scored in the audit only.
3. Rank starts at Winners and adjusts the correct column against its strongest rival. For feature vector x the diagonal metric uses each mean square plus 0.01, with intercept variance one. If the winning margin is below one, clip the margin deficit at three and divide by twice the squared feature length in that metric. Move the two columns in opposite directions. Average the parameters over four alternating passes. Targets outside the list are skipped.

All three predictors collapse to one affine 288 by 256 projection plus bias. This lets the new objective change which token wins without adding another inference layer. A large margin alone never authorizes emission. The full model retains control in TwinRank and Route.

The transition counts from the same calibration data provide a cheap Bigram control. They contain no evaluation histories. To test transfer to other prompts, pass a separate TSV as described in the parent README.
