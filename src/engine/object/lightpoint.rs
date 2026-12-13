use super::*;

pub struct PointLight {
    pos: Vec3,
    intensity: Vec3,
}

impl Light for PointLight {
    fn rayto(&self, pos: Vec3, _: u16, _: Vec2) -> ray::LightRay {
        let dir = self.pos - pos;
        let dst_sq = dir.mag_sq();
        let dst = dst_sq.sqrt();
        ray::LightRay::new_delta(pos, dir / dst, dst, self.intensity / dst_sq)
    }

    #[inline]
    fn power(&self, _scene_radius: f32) -> f32 {
        4.0 * core::f32::consts::PI * srgb_lum(self.intensity)
    }
}

impl PointLight {
    #[inline]
    pub const fn new(pos: Vec3, intensity: Vec3) -> Self {
        Self { pos, intensity }
    }
}
