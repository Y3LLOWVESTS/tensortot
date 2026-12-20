# Recall

Run bash scripts/tt13.sh full from the repository root and compare Recall to Fold and Dense in warm-rates.tsv and novel-rates.tsv. The predictor searches the four closest early states for the current token using squared distance and adds votes to Rank. It also uses the longest matching suffix of two through eight tokens. Candidates outside the 256 rows can win with at least three points of combined support. Calibration uses only the 64 separate teacher starts. Evaluation uses the input prefix and generated history. This predictor is approximate.
