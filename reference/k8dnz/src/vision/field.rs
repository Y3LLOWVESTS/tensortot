use crate::fixed::turn32::Turn32;
use crate::signal::token::Rgb;

const Q: u128 = 1u128 << 32;

const TIME_PERIOD: u64 = 4096;
const TIME_SPEED: u128 = 5;

pub fn color_at(phase: Turn32, j: u32, n: u32, tick: u64, seed: u32) -> Option<Rgb> {
    if n == 0 || j > n {
        return None;
    }

    let j = u128::from(j);
    let n = u128::from(n);

    let height_shift = (Q * j) / (4 * n);

    let time_shift = u128::from(tick % TIME_PERIOD) * TIME_SPEED * (Q / u128::from(TIME_PERIOD));

    let hue = (u128::from(phase.0) + height_shift + time_shift + u128::from(seed)) % Q;

    let brightness = 128 + (127 * j) / n;

    let scaled = 6 * hue;

    let sector = scaled / Q;
    let fraction = scaled % Q;

    let up = (brightness * fraction) / Q;

    let down = brightness - up;

    let b = brightness as u8;
    let up = up as u8;
    let down = down as u8;

    let color = match sector {
        0 => Rgb::new(b, up, 0),
        1 => Rgb::new(down, b, 0),
        2 => Rgb::new(0, b, up),
        3 => Rgb::new(0, down, b),
        4 => Rgb::new(up, 0, b),
        5 => Rgb::new(b, 0, down),
        _ => unreachable!(),
    };

    Some(color)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_field_six_sector_boundaries() {
        let expected = [
            Rgb::new(128, 0, 0),
            Rgb::new(128, 128, 0),
            Rgb::new(0, 128, 0),
            Rgb::new(0, 128, 128),
            Rgb::new(0, 0, 128),
            Rgb::new(128, 0, 128),
        ];

        for (sector, expected) in expected.into_iter().enumerate() {
            let phase = ((sector as u128 * Q + 5) / 6) as u32;

            assert_eq!(color_at(Turn32(phase), 0, 128, 0, 0), Some(expected));
        }
    }

    #[test]
    fn vision_field_rejects_invalid_height() {
        assert_eq!(color_at(Turn32::ZERO, 0, 0, 0, 0), None);

        assert_eq!(color_at(Turn32::ZERO, 129, 128, 0, 0), None);
    }

    #[test]
    fn vision_field_height_and_brightness() {
        let lower = color_at(Turn32::ZERO, 0, 128, 0, 0).unwrap();

        let middle = color_at(Turn32::ZERO, 64, 128, 0, 0).unwrap();

        let upper = color_at(Turn32::ZERO, 128, 128, 0, 0).unwrap();

        assert_eq!(lower, Rgb::new(128, 0, 0));
        assert_eq!(middle, Rgb::new(191, 143, 0));
        assert_eq!(upper, Rgb::new(128, 255, 0));
    }

    #[test]
    fn vision_field_wraps_without_discontinuity_in_phase() {
        let last = color_at(Turn32(u32::MAX), 0, 128, 0, 0).unwrap();

        let first = color_at(Turn32::ZERO, 0, 128, 0, 0).unwrap();

        assert_eq!(last, Rgb::new(128, 0, 1));
        assert_eq!(first, Rgb::new(128, 0, 0));

        assert_eq!(color_at(Turn32(u32::MAX), 0, 128, 0, 1), Some(first));
    }

    #[test]
    fn vision_field_time_period_is_exact() {
        let phase = Turn32(123_456_789);

        let initial = color_at(phase, 64, 128, 0, 42);

        assert_ne!(initial, color_at(phase, 64, 128, 256, 42));

        for tick in [0, 1, 255, 256, 4095, u64::MAX - 4096] {
            assert_eq!(
                color_at(phase, 64, 128, tick, 42),
                color_at(phase, 64, 128, tick + 4096, 42)
            );
        }
    }

    #[test]
    fn vision_field_opposite_colors_are_complementary() {
        for j in [0, 1, 32, 64, 127, 128] {
            let brightness = 128 + (127 * j) / 128;

            for phase in [0, 1, 123_456_789, 1 << 30, 1 << 31, u32::MAX] {
                for tick in [0, 1, 255, 256, 4095] {
                    for seed in [0, 42, u32::MAX] {
                        let a = Turn32(phase);
                        let c = a.wrapping_add(Turn32::HALF);

                        let x = color_at(a, j, 128, tick, seed).unwrap();

                        let y = color_at(c, j, 128, tick, seed).unwrap();

                        assert_eq!(u32::from(x.r) + u32::from(y.r), brightness);

                        assert_eq!(u32::from(x.g) + u32::from(y.g), brightness);

                        assert_eq!(u32::from(x.b) + u32::from(y.b), brightness);
                    }
                }
            }
        }
    }

    #[test]
    fn vision_field_handles_maximum_integer_inputs() {
        assert_eq!(
            color_at(Turn32(u32::MAX), u32::MAX, u32::MAX, u64::MAX, u32::MAX),
            color_at(Turn32(u32::MAX), 1, 1, 4095, u32::MAX)
        );
    }
}
