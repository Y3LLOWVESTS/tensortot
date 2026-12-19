use super::field::color_at as reference_color_at;
use super::{MotionEvent, Stage, TickRecord};

use crate::fixed::turn32::Turn32;
use crate::signal::token::{Rgb, RgbPairToken};

const Q: i64 = 1i64 << 32;
const H: i64 = Q / 2;
const L: i64 = 1i64 << 16;

pub const TIME_PERIOD: u64 = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveBField {
    Triangle2,
    Triangle7,
    Modulated2,
    Modulated7,
}

impl WaveBField {
    pub const ALL: [Self; 4] = [
        Self::Triangle2,
        Self::Triangle7,
        Self::Modulated2,
        Self::Modulated7,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Triangle2 => "wave-b-v1-beta2",
            Self::Triangle7 => "wave-b-v1-beta7",
            Self::Modulated2 => "wave-b2-v1-beta2",
            Self::Modulated7 => "wave-b2-v1-beta7",
        }
    }

    pub const fn beta(self) -> i64 {
        match self {
            Self::Triangle2 | Self::Modulated2 => 2,
            Self::Triangle7 | Self::Modulated7 => 7,
        }
    }

    pub const fn uses_seed_pulse(self) -> bool {
        matches!(self, Self::Modulated2 | Self::Modulated7)
    }

    pub fn color_at(self, phase: Turn32, j: u32, n: u32, tick: u64, seed: u32) -> Option<Rgb> {
        let effective = effective_seed(self, phase, tick, seed);
        reference_color_at(phase, j, n, tick, effective)
    }

    pub fn sample_landing(self, record: &TickRecord, seed: u32) -> Option<RgbPairToken> {
        if !matches!(record.event, MotionEvent::Emit { .. }) {
            return None;
        }

        if record.stage != Stage::Climb
            || record.tick == 0
            || record.cycle == 0
            || record.total_climb_steps == 0
            || record.climb_step != Some(record.total_climb_steps)
        {
            return None;
        }

        if record.a != Turn32::ZERO && record.a != Turn32::HALF {
            return None;
        }

        if record.c != record.a.wrapping_add(Turn32::HALF) {
            return None;
        }

        let n = record.total_climb_steps;

        let a = self.color_at(record.a, n, n, record.tick, seed)?;
        let c = self.color_at(record.c, n, n, record.tick, seed)?;

        Some(RgbPairToken { a, c })
    }
}

pub fn temporal_wave(tick: u64) -> i64 {
    let r = (tick % TIME_PERIOD) as i64;
    r.min(L - r)
}

pub fn seed_pulse(tick: u64) -> i64 {
    let r = (tick % TIME_PERIOD) as i64;
    (r - L / 2).max(0).min(L - r)
}

fn triangle(phase: Turn32) -> i64 {
    let p = i64::from(phase.0);
    H - 2 * p.min(Q - p)
}

fn effective_seed(field: WaveBField, phase: Turn32, tick: u64, seed: u32) -> u32 {
    let common = i64::from(seed >> 16) * L;

    let v = i64::from(seed as u16 as i16);

    let differential = (v + field.beta() * temporal_wave(tick)) * L;

    let pulse = if field.uses_seed_pulse() {
        i64::from(seed >> 31) * seed_pulse(tick) * L
    } else {
        0
    };

    let displacement = i128::from(differential) * i128::from(triangle(phase)) / i128::from(H);

    (i128::from(common) + i128::from(pulse) + displacement).rem_euclid(i128::from(Q)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{VisionMachine, VisionRecipe};

    #[test]
    fn vision_m7g_temporal_wave_invariants() {
        assert_eq!(temporal_wave(0), 0);
        assert_eq!(temporal_wave(32768), 32768);
        assert_eq!(temporal_wave(65536), 0);

        assert_eq!(seed_pulse(0), 0);
        assert_eq!(seed_pulse(32768), 0);
        assert_eq!(seed_pulse(49152), 16384);
        assert_eq!(seed_pulse(65536), 0);

        for t in 0..TIME_PERIOD {
            let w = temporal_wave(t);
            let j = seed_pulse(t);

            assert!((0..=32768).contains(&w));
            assert!((0..=16384).contains(&j));

            assert_eq!(w, temporal_wave(t + TIME_PERIOD));
            assert_eq!(j, seed_pulse(t + TIME_PERIOD));

            assert_eq!((temporal_wave(t + 1) - w).abs(), 1);
            assert!((seed_pulse(t + 1) - j).abs() <= 1);
        }

        println!("M7G_TEMPORAL_TICKS=65536");
    }

    #[test]
    fn vision_m7g_rejects_actual_motion_misses() {
        let mut lower_miss = VisionRecipe::fixed_v1();

        lower_miss.a0 = lower_miss.a0.wrapping_add(lower_miss.v_a);

        let mut machine = VisionMachine::new(lower_miss, 0).unwrap();

        for _ in 0..512 {
            let record = machine.step().unwrap();

            for field in WaveBField::ALL {
                assert!(field.sample_landing(&record, 0).is_none());
            }
        }

        let mut upper_miss = VisionRecipe::fixed_v1();

        upper_miss.v_l = Turn32(upper_miss.v_l.0.wrapping_add(1));

        let mut machine = VisionMachine::new(upper_miss, 0).unwrap();

        for _ in 0..256 {
            let record = machine.step().unwrap();

            for field in WaveBField::ALL {
                assert!(field.sample_landing(&record, 0).is_none());
            }
        }

        println!("M7G_MISSED_LANDINGS=PASS");
    }
}
