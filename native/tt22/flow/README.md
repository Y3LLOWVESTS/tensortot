# Evolving paired fields and worker pairing

Run `bash scripts/tt22.sh refine` from the root. Examine [the archived errors](../../../evidence/tt22/refine/error.tsv) and [the common protocol](../README.md).

Flow retains the previous 48 projected coordinates at each layer. For each position it supplies the current channels, 48 first differences and 24 products. Each product multiplies the current pair sum by a signed combination of the preceding pair. The coefficients come from opposite triangular waves. The phase in 256ths of a turn is (3 + 2(i mod 4))t + 11i for pair i at prompt position t. The provisional phase schedule uses wrapping integer turns. [The phase checks](../phase.rs) test the half-turn sign and full-period return. The transformer adapter performs the learned arithmetic separately. Scramble has the same recurrence and a permuted coordinate layout.

Using the same 621 samples, Flow increased relative squared error over Orbit in all six layers. Neither reproduced a complete reply. Both lost the reference by decision five on every development prompt. More fitted parameters with few samples may contribute to this finding.

Joint independently assigns the gate and up rows of each hidden channel to the same worker and performs the activation there. Two is its unfused control. Spin pairs query/key rotations and vectorizes attention. Duet combines Spin and Joint. Triple uses three activation digits in that combination. Anchor restores three digits only for the first three QKV projections in Duet. Spin led the matching methods on this screen at 3,942 tokens/s. Adding paired worker fusion reduced the measured rate to 3,771. The [stress check](../precision/README.md) later rejected Spin.
