use super::field::color_at;

use crate::fixed::turn32::Turn32;
use crate::signal::token::RgbPairToken;

pub(super) fn sample_pair(
    a: Turn32,
    c: Turn32,
    j: u32,
    n: u32,
    tick: u64,
    seed: u32,
) -> Option<RgbPairToken> {
    let a = color_at(a, j, n, tick, seed)?;
    let c = color_at(c, j, n, tick, seed)?;

    Some(RgbPairToken { a, c })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_emission_reference_first_pair() {
        let pair = sample_pair(Turn32::ZERO, Turn32::HALF, 128, 128, 256, 0).unwrap();

        assert_eq!(pair.to_bytes(), [0x00, 0xA0, 0xFF, 0xFF, 0x5F, 0x00]);
    }

    #[test]
    fn vision_emission_preserves_dot_identity() {
        let normal = sample_pair(Turn32::ZERO, Turn32::HALF, 128, 128, 256, 0).unwrap();

        let swapped = sample_pair(Turn32::HALF, Turn32::ZERO, 128, 128, 256, 0).unwrap();

        assert_eq!(normal.a, swapped.c);
        assert_eq!(normal.c, swapped.a);

        assert_ne!(normal.to_bytes(), swapped.to_bytes());
    }

    #[test]
    fn vision_emission_does_not_invent_invalid_colors() {
        assert_eq!(sample_pair(Turn32::ZERO, Turn32::HALF, 0, 0, 256, 0), None);
    }
}
