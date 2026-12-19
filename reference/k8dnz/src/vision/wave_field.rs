use super::field::color_at as reference_color_at;
use super::{MotionEvent, Stage, TickRecord};

use crate::fixed::turn32::Turn32;
use crate::signal::token::{Rgb, RgbPairToken};

pub const FIELD_ID: &str = "wave-a-v1";

const Q: i64 = 1i64 << 32;
const H: i64 = Q / 2;
const L: i64 = 1i64 << 16;

fn triangle(phase: Turn32) -> i64 {
    let p = i64::from(phase.0);
    let distance = p.min(Q - p);

    H - 2 * distance
}

fn split_seed(seed: u32) -> (i64, i64) {
    let common = i64::from(seed >> 16) * L;
    let differential = i64::from(seed as u16 as i16) * L;

    (common, differential)
}

fn effective_seed(phase: Turn32, seed: u32) -> u32 {
    let (common, differential) = split_seed(seed);

    let displacement =
        (i128::from(differential) * i128::from(triangle(phase)) / i128::from(H)) as i64;

    (common + displacement).rem_euclid(Q) as u32
}

pub fn color_at(phase: Turn32, j: u32, n: u32, tick: u64, seed: u32) -> Option<Rgb> {
    reference_color_at(phase, j, n, tick, effective_seed(phase, seed))
}

pub fn sample_landing(record: &TickRecord, seed: u32) -> Option<RgbPairToken> {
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

    let a = color_at(record.a, n, n, record.tick, seed)?;

    let c = color_at(record.c, n, n, record.tick, seed)?;

    Some(RgbPairToken { a, c })
}
