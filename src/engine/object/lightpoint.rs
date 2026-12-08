use ultraviolet::{Vec2, Vec3};

use super::Light;
use crate::engine::ray::LightRay;

pub struct PointLight {
    pos: Vec3,
    intensity: Vec3,
}

impl Light for PointLight {
    fn rayto(&self, pos: Vec3, _: u16, _: Vec2) -> LightRay {
        let dir = self.pos - pos;
        let dst_sq = dir.mag_sq();
        let dst = dst_sq.sqrt();
        LightRay::new_delta(pos, dir / dst, dst, self.intensity / dst_sq)
    }
}

impl PointLight {
    #[inline]
    pub const fn new(pos: Vec3, intensity: Vec3) -> Self {
        Self { pos, intensity }
    }
}
