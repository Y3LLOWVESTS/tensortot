use crate::fixed::turn32::Turn32;
use std::fmt;

pub(super) const U: u32 = 1 << 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub base_radius: u32,
    pub top_radius: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section {
    pub radius_num: u64,
    pub height_num: u64,
    pub denominator: u32,
}

impl Geometry {
    pub fn centers_x(self) -> [i64; 3] {
        let r = i64::from(self.base_radius);

        [-2 * r, 0, 2 * r]
    }

    pub fn section(self, j: u32, n: u32) -> Option<Section> {
        if n == 0 || j > n || !self.valid() {
            return None;
        }

        let radius_num = u64::from(self.base_radius) * u64::from(n - j)
            + u64::from(self.top_radius) * u64::from(j);

        Some(Section {
            radius_num,
            height_num: u64::from(self.height) * u64::from(j),
            denominator: n,
        })
    }

    fn valid(self) -> bool {
        self.base_radius > 0 && self.top_radius > self.base_radius && self.height > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionRecipe {
    pub(super) geometry: Geometry,
    pub(super) a0: Turn32,
    pub(super) c0: Turn32,
    pub(super) v_a: Turn32,
    pub(super) v_c: Turn32,
    pub(super) v_l: Turn32,
    pub(super) climb_steps: u32,
}

impl VisionRecipe {
    pub const ID: &'static str = "fixed-v1";

    pub const fn fixed_v1() -> Self {
        Self {
            geometry: Geometry {
                base_radius: 128,
                top_radius: 256,
                height: 640,
            },

            a0: Turn32::HALF,
            c0: Turn32::ZERO,

            v_a: Turn32(5 * U),
            v_c: Turn32(7 * U),
            v_l: Turn32(3 * U),

            climb_steps: 128,
        }
    }

    pub fn geometry(self) -> Geometry {
        self.geometry
    }

    pub fn climb_steps(self) -> u32 {
        self.climb_steps
    }

    pub(super) fn validate(self) -> Result<(), VisionError> {
        if !self.geometry.valid() {
            return Err(VisionError::InvalidGeometry);
        }

        if self.v_a == Turn32::ZERO
            || self.v_c == Turn32::ZERO
            || self.v_l == Turn32::ZERO
            || self.v_a == self.v_c
        {
            return Err(VisionError::InvalidVelocity);
        }

        if self.climb_steps == 0 {
            return Err(VisionError::ZeroClimbSteps);
        }

        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionError {
    InvalidGeometry,
    InvalidVelocity,
    ZeroClimbSteps,
    ClockOverflow,
    Finished,
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidGeometry => "invalid fixed frustum geometry",

            Self::InvalidVelocity => "zero velocity or equal free-orbit speeds",

            Self::ZeroClimbSteps => "climb requires at least one step",

            Self::ClockOverflow => "vision tick counter overflow",

            Self::Finished => "motion attempt has already ended",
        })
    }
}

impl std::error::Error for VisionError {}
