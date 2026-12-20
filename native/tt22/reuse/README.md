# Causal replay and local slopes

Run `bash scripts/tt22.sh probe` from the root. Repeat with `check` to test eight development prompts. See [setup and measurements](../README.md).

Replay stores the first feed-forward output at each layer and input ID within a prompt. Slope computes two full visits. For later visits it projects the current normalized input onto the line between the first two inputs. With input difference d, the coordinate is the dot product of x minus the first input with d divided by the squared length of d plus 1e-10. The coordinate is clipped to [−0.5, 1.5]. Interpolating between the paired outputs then skips the gate, up and down projections. The predictor never reads future visits.

On check, Replay skipped 912 layer calls per pass and Slope skipped 282. Both missed every complete reply. The separate same_id column compares against the most recent same-ID output on the reference path. At layer three its relative squared error reached 0.972. Repeated words can have strongly different contextual contributions.
