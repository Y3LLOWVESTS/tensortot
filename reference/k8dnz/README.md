# K8DNZ reference snapshot

Source [Y3LLOWVESTS/K8DNZ at 97a86a1](https://github.com/Y3LLOWVESTS/K8DNZ/tree/97a86a1d14d9173dd1e49be58f2182ff2e6491b1/crates/k8dnz-core/src). Each file under this directory's `src/` was copied byte for byte from the identical relative path under `crates/k8dnz-core/src/`. The four license and notice files are verbatim copies from that repository's root. The original terms apply to the copied material.

| Files | Purpose |
| --- | --- |
| `fixed/turn32.rs`, `fixed/math.rs` | Wrapping turns and circular distance |
| `signal/token.rs` | RGB and ordered A/C tokens |
| `vision/recipe.rs`, `vision/dynamics.rs` | Stationary geometry, clock, contact, climb and rim events |
| `vision/field.rs`, `vision/emission.rs` | Reference color and ordered sampling |
| `vision/wave_field.rs`, `vision/wave_b_field.rs` | Alternate field laws for controlled comparisons |

The local `check.rs` supplies the module boundaries and compares the simulator with tensortot’s arithmetic observer. It is compiled separately, so ordinary Cargo builds do not link this snapshot. Run `bash scripts/check.sh` from the project root. The fixture uses seed zero. Wave B shifts the two phases by opposite amounts at landing. Its colors can differ from the reference even when the trajectory matches.

The stationary geometry and opposite dots follow the vision. The radii, velocities, phase origin, tick counts, field laws and 128-column weight mapping are experimental choices. The integer output pair is a matrix calculation, distinct from both the visual pair and language tokens. Keep the snapshot unchanged and implement new work in the top-level `src/`.
