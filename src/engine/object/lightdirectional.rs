use ultraviolet::{Vec2, Vec3};

use super::Light;
use crate::engine::ray::LightRay;

pub struct DirectionalLight {
    pub dir: Vec3,
    pub irradiance: Vec3,
}

impl Light for DirectionalLight {
    #[inline]
    fn rayto(&self, pos: Vec3, _: u16, _: Vec2) -> LightRay {
        LightRay::new_delta(pos, -self.dir, f32::INFINITY, self.irradiance)
    }
}
