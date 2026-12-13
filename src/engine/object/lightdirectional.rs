use super::*;

pub struct DirectionalLight {
    pub dir: Vec3,
    pub irradiance: Vec3,
}

impl Light for DirectionalLight {
    #[inline]
    fn rayto(&self, pos: Vec3, _: u16, _: Vec2) -> ray::LightRay {
        ray::LightRay::new_delta(pos, -self.dir, f32::INFINITY, self.irradiance)
    }

    #[inline]
    fn power(&self, scene_radius: f32) -> f32 {
        core::f32::consts::PI * scene_radius * scene_radius * srgb_lum(self.irradiance)
    }
}
