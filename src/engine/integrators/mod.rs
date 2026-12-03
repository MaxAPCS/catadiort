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
        basis: &crate::engine::screen::ScreenBasis,
        res: (u32, u32, u32),
        x: wide::u32x4,
        y: wide::u32x4,
        n: wide::u32x4,
        spls: [&mut crate::utils::samplers::AnySampler; 4],
    ) -> crate::engine::ray::Rayx4;

    /// Returns:
    ///  - contribs: weighted color
    ///  - children: [(weight, pos, dir, prev_density_inv)]
    fn integrate(
        &self,
        world: &super::world::World,
        wghs: ultraviolet::Vec3x4,
        rays: super::ray::Rayx4,
        spls: [&std::sync::Mutex<crate::utils::samplers::AnySampler>; 4],
        depth: u16,
    ) -> (
        [ultraviolet::Vec3; 4],
        [smallvec::SmallVec<[(ultraviolet::Vec3, ultraviolet::Vec3, ultraviolet::Vec3, f32); 2]>;
            4],
    );
}
