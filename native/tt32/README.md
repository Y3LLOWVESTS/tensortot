# TT32 — Shared decision field and residual audit

## Research hypothesis

ARK4 HCGF (ark4/src/hcgf/field.rs) represents a byte field using an affine
base, tile steps, periodic waves, shape transforms and explicit residual
packets. The decoder reconstructs bytes exactly. The TensorTot experiment
transfers the base/residual split, not ARK4's byte codec or a guarantee of
lossless model inference. The K8DNZ fixed-v1 fixture is unchanged. Phase
features use integer modular turns and triangle waves; the pretrained neural
model comparison adapter uses floating-point arithmetic as earlier versions.

The original quantized output weights are unpacked once for calibration.
Construct a deterministic nested basis of 128 orthonormal directions by
weighted pivoted Gram-Schmidt on true winner/competitor weight differences
from teacher streams (every eighth stream, every fourth decision, three
competitors). Weight close competitors more heavily. This is a greedy basis,
not SVD and not necessarily the optimal subspace.

For effective quantized input x and its calibration mean mu, estimate
logit_i = w_i dot mu + (B^T w_i) dot (B^T (x-mu)).
A full-vocabulary oracle using exact coordinates tests 8,16,32,64,128
dimensions; it is diagnostic only, never counted as accelerated inference.
The unique head rows retain their smallest token ID for tie-breaking.

The ARK4-inspired residual audit estimates an upper bound with the actual
unrepresented input norm, unrepresented weight norm and the small projection
leakage term. It measures remaining candidate rows using an exact score for
the oracle incumbent, and checks every bound against the already-computed
reference scores. Floating-point slack is provisional; even zero observed
violations are not a general proof. The audit does not time or replace the
actual verifier.

Shared32 and Shared64 predict coordinates from a shrunk last-token anchor
plus a shared ridge residual from 81 features (bias, model-derived field
coordinates, 64 Gate channels in even/odd pair coordinates, phase waves).
Only current and past generated tokens are used online. Candidate set is
the entire context vote list plus 16 globally frequent calibration tokens.
A fixed half-log-support prior replaces the original Gate adjustment.
No candidate lookup is permitted from reference outputs at inference.

All learned components are frozen before any evaluation. Teacher prefixes
must not overlap evaluation prompts. Calibration and diagnostic passes
are not part of timed generation. Fit time is reported; the oracle is
never used by Shared32/64. SharedProof uses Shared64 as an incumbent and
the unchanged full SIMD body plus bounded head to verify every decision.
This is not a claim of universal exact equivalence or P=NP.

Run bash scripts/tt32.sh micro. Historical three cases, two timing passes,
then three separately reported fresh 32-token starts. Reference-prefix
audit isolates local errors; independent generation tests complete replies.
Oracle.tsv contains rank decisions, eligibility and expanded coverage.
Replies.tsv contains timed IDs and complete match flags. The 400x target
is measured against the original serial Dense baseline, not TeamDense.
Stress and full are optional; their full-vocabulary audits cost more.
