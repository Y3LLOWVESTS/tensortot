use super::emission::sample_pair;
use super::recipe::{VisionError, VisionRecipe};

use crate::fixed::{math::turn32_dist, turn32::Turn32};

use crate::signal::token::RgbPairToken;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Free,
    Climb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionEvent {
    Initial,
    Advance,

    Transfer {
        incoming_a: Turn32,
        incoming_c: Turn32,
    },

    Emit {
        pair: RgbPairToken,
    },

    RimMiss,
}

impl MotionEvent {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::RimMiss)
    }

    pub fn pair(self) -> Option<RgbPairToken> {
        match self {
            Self::Emit { pair } => Some(pair),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickRecord {
    pub tick: u64,
    pub cycle: u64,
    pub stage: Stage,

    pub a: Turn32,
    pub c: Turn32,

    pub climb_step: Option<u32>,
    pub total_climb_steps: u32,

    pub event: MotionEvent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Free { a: Turn32, c: Turn32 },

    Climb { shared: Turn32, j: u32 },
}

impl State {
    fn initial(recipe: VisionRecipe) -> Self {
        Self::Free {
            a: recipe.a0,
            c: recipe.c0,
        }
    }

    fn record(
        self,
        tick: u64,
        cycle: u64,
        total_climb_steps: u32,
        event: MotionEvent,
    ) -> TickRecord {
        let (stage, a, c, climb_step) = match self {
            Self::Free { a, c } => (Stage::Free, a, c, None),

            Self::Climb { shared, j } => (
                Stage::Climb,
                shared,
                shared.wrapping_add(Turn32::HALF),
                Some(j),
            ),
        };

        TickRecord {
            tick,
            cycle,
            stage,
            a,
            c,
            climb_step,
            total_climb_steps,
            event,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VisionMachine {
    recipe: VisionRecipe,
    seed: u32,

    state: State,
    last: TickRecord,

    emissions: u64,
}

fn lower_contact(a: Turn32, c: Turn32, epsilon: u32) -> bool {
    epsilon < (1 << 30)
        && turn32_dist(a, Turn32::ZERO).0 <= epsilon
        && turn32_dist(c, Turn32::HALF).0 <= epsilon
}

impl VisionMachine {
    pub fn new(recipe: VisionRecipe, seed: u32) -> Result<Self, VisionError> {
        recipe.validate()?;

        let state = State::initial(recipe);

        let last = state.record(0, 1, recipe.climb_steps, MotionEvent::Initial);

        Ok(Self {
            recipe,
            seed,
            state,
            last,
            emissions: 0,
        })
    }

    pub fn recipe(&self) -> VisionRecipe {
        self.recipe
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }

    pub fn emissions(&self) -> u64 {
        self.emissions
    }

    pub fn snapshot(&self) -> TickRecord {
        self.last
    }

    pub fn step(&mut self) -> Result<TickRecord, VisionError> {
        if self.last.event.is_terminal() {
            return Err(VisionError::Finished);
        }

        let next_tick = self
            .last
            .tick
            .checked_add(1)
            .ok_or(VisionError::ClockOverflow)?;

        // Every emission consumes at least one tick.
        // Therefore this cannot overflow before the clock.
        let cycle = self.emissions + 1;

        let (observed, event) = match self.state {
            State::Free { a, c } => {
                let a = a.wrapping_add(self.recipe.v_a);
                let c = c.wrapping_sub(self.recipe.v_c);

                if lower_contact(a, c, 0) {
                    (
                        State::Climb {
                            shared: Turn32::HALF,
                            j: 0,
                        },
                        MotionEvent::Transfer {
                            incoming_a: a,
                            incoming_c: c,
                        },
                    )
                } else {
                    (State::Free { a, c }, MotionEvent::Advance)
                }
            }

            State::Climb { shared, j } => {
                let j = j + 1;

                let shared = shared.wrapping_add(self.recipe.v_l);

                let observed = State::Climb { shared, j };

                let event = if j != self.recipe.climb_steps {
                    MotionEvent::Advance
                } else if shared == Turn32::ZERO || shared == Turn32::HALF {
                    let a = shared;

                    let c = shared.wrapping_add(Turn32::HALF);

                    let pair = sample_pair(a, c, j, self.recipe.climb_steps, next_tick, self.seed)
                        .ok_or(VisionError::ZeroClimbSteps)?;

                    MotionEvent::Emit { pair }
                } else {
                    MotionEvent::RimMiss
                };

                (observed, event)
            }
        };

        let record = observed.record(next_tick, cycle, self.recipe.climb_steps, event);

        self.last = record;

        if event.pair().is_some() {
            self.emissions += 1;

            self.state = State::initial(self.recipe);
        } else {
            self.state = observed;
        }

        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::recipe::U;

    #[test]
    fn vision_lower_window_wraps_and_checks_both_points() {
        let h = Turn32::HALF.0;

        assert!(lower_contact(Turn32(u32::MAX), Turn32(h + 1), 1));

        assert!(!lower_contact(Turn32(u32::MAX - 1), Turn32(h + 1), 1));

        assert!(!lower_contact(Turn32(u32::MAX), Turn32(h + 2), 1));

        assert!(!lower_contact(Turn32(u32::MAX), Turn32(h), 0));

        assert!(lower_contact(Turn32::ZERO, Turn32::HALF, 0));

        assert!(!lower_contact(Turn32::HALF, Turn32::ZERO, 0));

        assert!(!lower_contact(Turn32::ZERO, Turn32::HALF, 1 << 30));
    }

    #[test]
    fn vision_shift_only_a_misses_entire_free_period() {
        let mut r = VisionRecipe::fixed_v1();

        r.a0 = r.a0.wrapping_add(r.v_a);

        let mut m = VisionMachine::new(r, 0).unwrap();
        let initial = m.snapshot();

        for t in 1..=256 {
            let s = m.step().unwrap();

            assert_eq!(s.tick, t);

            assert_eq!(s.stage, Stage::Free, "unexpected transfer at {t}");

            assert_eq!(s.event, MotionEvent::Advance);
            assert_eq!(s.event.pair(), None);
            assert_eq!(m.emissions(), 0);

            assert_eq!(s.a == Turn32::ZERO, t == 127);
            assert_eq!(s.c == Turn32::HALF, t == 128);
        }

        assert_eq!((m.snapshot().a, m.snapshot().c), (initial.a, initial.c));
    }

    #[test]
    fn vision_off_axis_rim_miss_is_terminal() {
        let mut r = VisionRecipe::fixed_v1();

        r.v_l = Turn32(3 * U + 1);

        let mut m = VisionMachine::new(r, 0).unwrap();

        for _ in 1..256 {
            let s = m.step().unwrap();

            assert!(!s.event.is_terminal());
            assert_eq!(s.event.pair(), None);
        }

        let s = m.step().unwrap();

        assert_eq!(s.tick, 256);
        assert_eq!(s.climb_step, Some(128));
        assert_eq!(s.a, Turn32(128));
        assert_eq!(s.c, Turn32(Turn32::HALF.0 + 128));

        assert_eq!(s.event, MotionEvent::RimMiss);
        assert_eq!(s.event.pair(), None);
        assert_eq!(m.emissions(), 0);

        assert_eq!(m.step(), Err(VisionError::Finished));
        assert_eq!(m.snapshot(), s);

        println!(
            "rim miss: tick={} a={} c={} emissions={}",
            s.tick,
            s.a.0,
            s.c.0,
            m.emissions()
        );
    }

    #[test]
    fn vision_shift_both_starts_moves_emission_one_tick_earlier() {
        let mut r = VisionRecipe::fixed_v1();

        r.a0 = r.a0.wrapping_add(r.v_a);
        r.c0 = r.c0.wrapping_sub(r.v_c);

        let mut m = VisionMachine::new(r, 0).unwrap();

        for t in 1..=255 {
            let s = m.step().unwrap();

            assert_eq!(s.tick, t);

            assert_eq!(matches!(s.event, MotionEvent::Transfer { .. }), t == 127);

            assert_eq!(s.event.pair().is_some(), t == 255);

            assert_ne!(s.event, MotionEvent::RimMiss);
        }

        let s = m.snapshot();

        assert_eq!((s.a, s.c), (Turn32::ZERO, Turn32::HALF));

        let bytes = s.event.pair().unwrap().to_bytes();

        assert_eq!(bytes, [0x00, 0xA2, 0xFF, 0xFF, 0x5D, 0x00]);

        assert_eq!(m.emissions(), 1);

        println!("shifted emission: tick={} bytes={:02X?}", s.tick, bytes);
    }

    #[test]
    fn vision_accepts_both_upper_diameter_orientations() {
        let mut r = VisionRecipe::fixed_v1();

        r.v_l = Turn32(2 * U);

        let mut m = VisionMachine::new(r, 0).unwrap();

        for _ in 1..256 {
            let s = m.step().unwrap();

            assert!(!s.event.is_terminal());
            assert_eq!(s.event.pair(), None);
        }

        let s = m.step().unwrap();

        assert_eq!((s.a, s.c), (Turn32::HALF, Turn32::ZERO));

        assert_eq!(
            s.event.pair().unwrap().to_bytes(),
            [0xFF, 0x5F, 0x00, 0x00, 0xA0, 0xFF]
        );

        assert_eq!(m.emissions(), 1);
    }

    #[test]
    fn vision_clock_overflow_preserves_state() {
        let mut m = VisionMachine::new(VisionRecipe::fixed_v1(), 0).unwrap();

        m.last.tick = u64::MAX;

        let before = m.snapshot();
        let state = m.state;

        assert_eq!(m.step(), Err(VisionError::ClockOverflow));

        assert_eq!(m.snapshot(), before);
        assert_eq!(m.state, state);
        assert_eq!(m.emissions(), 0);
    }

    #[test]
    fn vision_invalid_recipes_are_rejected() {
        let r = VisionRecipe::fixed_v1();

        let mut bad = r;
        bad.v_a = Turn32::ZERO;

        assert_eq!(bad.validate(), Err(VisionError::InvalidVelocity));

        bad = r;
        bad.v_c = Turn32::ZERO;

        assert_eq!(bad.validate(), Err(VisionError::InvalidVelocity));

        bad = r;
        bad.v_l = Turn32::ZERO;

        assert_eq!(bad.validate(), Err(VisionError::InvalidVelocity));

        bad = r;
        bad.v_c = bad.v_a;

        assert_eq!(bad.validate(), Err(VisionError::InvalidVelocity));

        bad = r;
        bad.climb_steps = 0;

        assert_eq!(bad.validate(), Err(VisionError::ZeroClimbSteps));

        bad = r;
        bad.geometry.top_radius = bad.geometry.base_radius;

        assert_eq!(bad.validate(), Err(VisionError::InvalidGeometry));

        bad = r;
        bad.geometry.height = 0;

        assert_eq!(bad.validate(), Err(VisionError::InvalidGeometry));

        bad = r;
        bad.geometry.base_radius = 0;

        assert_eq!(bad.validate(), Err(VisionError::InvalidGeometry));
    }

    #[test]
    fn vision_grid16_matches_independent_modular_equations() {
        let scale = 1u32 << 28;

        let mut hits = 0;
        let mut misses = 0;

        for a in 0i32..16 {
            for c in 0i32..16 {
                for va in 1i32..=7 {
                    for vc in 1i32..=7 {
                        if va == vc {
                            continue;
                        }

                        let expected = (1i32..=16)
                            .find(|&t| {
                                (a + t * va).rem_euclid(16) == 0 && (c - t * vc).rem_euclid(16) == 8
                            })
                            .map(|t| t as u64);

                        let mut r = VisionRecipe::fixed_v1();

                        r.a0 = Turn32(a as u32 * scale);

                        r.c0 = Turn32(c as u32 * scale);

                        r.v_a = Turn32(va as u32 * scale);

                        r.v_c = Turn32(vc as u32 * scale);

                        let mut m = VisionMachine::new(r, 0).unwrap();

                        let mut actual = None;

                        for _ in 1..=16 {
                            let s = m.step().unwrap();

                            if matches!(s.event, MotionEvent::Transfer { .. }) {
                                actual = Some(s.tick);
                                break;
                            }
                        }

                        assert_eq!(actual, expected, "a={a} c={c} va={va} vc={vc}");

                        if actual.is_some() {
                            hits += 1;
                        } else {
                            misses += 1;
                        }
                    }
                }
            }
        }

        assert_eq!((hits, misses), (624, 10_128));

        println!(
            "grid16: {} cases; {hits} hits; {misses} misses",
            hits + misses
        );
    }

    #[test]
    fn vision_reset_preserves_landing_record_and_clock() {
        let r = VisionRecipe::fixed_v1();

        let mut m = VisionMachine::new(r, 0).unwrap();

        for _ in 0..256 {
            m.step().unwrap();
        }

        let landing = m.snapshot();

        assert_eq!(landing.tick, 256);
        assert_eq!(landing.cycle, 1);
        assert_eq!(landing.stage, Stage::Climb);
        assert_eq!(landing.climb_step, Some(128));

        assert!(landing.event.pair().is_some());
        assert!(!landing.event.is_terminal());
        assert_eq!(m.emissions(), 1);

        assert_eq!(m.state, State::initial(r));

        assert_eq!(m.snapshot(), landing);

        let next = m.step().unwrap();

        assert_eq!(next.tick, 257);
        assert_eq!(next.cycle, 2);
        assert_eq!(next.stage, Stage::Free);
        assert_eq!(next.event, MotionEvent::Advance);

        assert_eq!((next.a.0, next.c.0), (133 * U, 249 * U));

        assert_eq!(m.emissions(), 1);
        assert_eq!(m.snapshot(), next);
    }
}
