#![allow(dead_code)]
#[path = "src/fixed"]
mod fixed {
    pub mod math;
    pub mod turn32;
}
#[path = "src/signal"]
mod signal {
    pub mod token;
}
#[path = "src/vision"]
mod vision {
    mod dynamics;
    mod emission;
    pub mod field;
    mod recipe;
    pub mod wave_b_field;
    pub mod wave_field;
    pub use dynamics::{MotionEvent, Stage, TickRecord, VisionMachine};
    pub use recipe::VisionRecipe;
}
#[path = "../../src/vision.rs"]
mod observer;

use observer::{angle, H, U};
use vision::{MotionEvent, Stage, VisionMachine, VisionRecipe};

fn main() {
    let recipe = VisionRecipe::fixed_v1();
    let geometry = recipe.geometry();
    assert_eq!(geometry.centers_x(), [-256, 0, 256]);
    assert_eq!(recipe.climb_steps(), 128);
    let mut machine = VisionMachine::new(recipe, 0).unwrap();
    let mut sums = [0i128; 2];
    for t in 1..=256u32 {
        let r = machine.step().unwrap();
        assert_eq!(r.tick, u64::from(t));
        if t < 128 {
            assert_eq!((r.stage, r.event), (Stage::Free, MotionEvent::Advance));
            assert_eq!(r.a.0, H.wrapping_add((5 * U).wrapping_mul(t)));
            assert_eq!(r.c.0, 0u32.wrapping_sub((7 * U).wrapping_mul(t)));
            continue;
        }
        let j = t - 128;
        assert_eq!((r.stage, r.climb_step), (Stage::Climb, Some(j)));
        assert_eq!((r.a.0, r.c.0), (angle(j), angle(j).wrapping_add(H)));
        let s = geometry.section(j, 128).unwrap();
        assert_eq!(s.radius_num, u64::from(128 + j) * u64::from(s.denominator));
        assert_eq!(s.height_num, u64::from(5 * j) * u64::from(s.denominator));
        if j == 0 {
            let MotionEvent::Transfer {
                incoming_a,
                incoming_c,
            } = r.event
            else {
                panic!("missed transfer");
            };
            assert_eq!((incoming_a.0, incoming_c.0), (0, H));
            continue;
        }
        for (sum, phase) in sums.iter_mut().zip([r.a.0, r.c.0]) {
            let w = |k| observer::wave(phase, k, j, U.wrapping_mul(t));
            *sum += (i128::from(j % 5) - 2) * (3 * w(2) - 2 * w(1));
        }
        if j < 128 {
            assert_eq!(r.event, MotionEvent::Advance);
        } else {
            let pair = r.event.pair().expect("missing landing");
            assert_eq!(pair.to_bytes(), [0, 160, 255, 255, 95, 0]);
            assert_eq!(vision::wave_field::sample_landing(&r, 0), Some(pair));
            for field in vision::wave_b_field::WaveBField::ALL {
                let delta = (field.beta() as u32) * 256 * (1 << 16);
                let wave = field.sample_landing(&r, 0).unwrap();
                assert_eq!(
                    Some(wave.a),
                    vision::field::color_at(r.a, 128, 128, 256, delta)
                );
                assert_eq!(
                    Some(wave.c),
                    vision::field::color_at(r.c, 128, 128, 256, delta.wrapping_neg())
                );
            }
        }
    }
    assert_eq!(machine.emissions(), 1);
    assert_eq!(sums, [-13324, -5132]);
    println!(
        "K8DNZ fixed-v1 PASS | contact 128 | emission 256 | RGB 00A0FF FF5F00 | rows -13324 -5132"
    );
}
