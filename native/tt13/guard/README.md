# Guard

Run bash scripts/tt13.sh full from the repository root. Compare Guard and Combined across all four groups. The decoder reuses TT12 repair/fence.rs, retaining three digits through every persistent cache write. It approximates the last feed-forward calculation with two digits. If the top two distinct output rows differ by at most 0.1 it repeats the final module at three digits and rescores before emission. This threshold is empirical. The retries column counts the extra work inside the timer. The implementation is in native/tt13/bench.rs.
