use ultraviolet::{Vec3, Vec3x4};

use super::{ray, screen::ScreenBasis, world::World};
use crate::utils::samplers;

mod cook;
mod kajiya;
mod whitted;

pub(crate) use cook::*;
pub(crate) use kajiya::*;
pub(crate) use whitted::*;

pub(super) const RECAST_EPSILON: f32 = 1e-4;

pub(super) trait Integrator: Sync + Send {
    fn screenray(
        &self,
        basis: &ScreenBasis,
        res: (u32, u32, u32),
        x: wide::u32x4,
        y: wide::u32x4,
        n: wide::u32x4,
        spls: [&mut samplers::AnySampler; 4],
    ) -> ray::Rayx4;

    /// Returns:
    ///  - contribs: weighted color
    ///  - children: [(weight, pos, dir, prev_densityinv)]
    fn integrate(
        &self,
        world: &World,
        wghs: Vec3x4,
        rays: ray::Rayx4,
        spls: [&samplers::AnySampler; 4],
        depth: u16,
    ) -> (
        [Vec3; 4],
        [smallvec::SmallVec<[(Vec3, Vec3, Vec3, f32); 2]>; 4],
    );
}
