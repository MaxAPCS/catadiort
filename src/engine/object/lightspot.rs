use super::*;

pub struct SpotLight {
    pos: Vec3,
    dir: Vec3,
    intensity: Vec3,
    cone_cos: f32,
    penumbra_cos: f32,
    reach: f32,
}

impl Light for SpotLight {
    fn rayto(&self, pos: Vec3, _: u16, _: Vec2) -> ray::LightRay {
        let dir = pos - self.pos;
        let dst_sq = dir.mag_sq();
        let dst = dst_sq.sqrt();
        let dir = dir / dst;

        let c = dir.dot(self.dir);
        let cone = if c >= self.penumbra_cos {
            1.
        } else if c <= self.cone_cos {
            0.
        } else {
            let u = (c - self.cone_cos) / (self.penumbra_cos - self.cone_cos);
            u * u * (3. - 2. * u)
        };

        let reach = if self.reach == 0. {
            1.
        } else if dst >= self.reach {
            0.
        } else {
            let u = dst / self.reach;
            (1. - u * u) * (1. - u * u)
        };

        ray::LightRay::new(pos, -dir, dst, self.intensity * cone * reach / dst_sq, 1.)
    }

    #[inline]
    fn power(&self, _scene_radius: f32) -> f32 {
        2.0 * core::f32::consts::PI * (1.0 - self.cone_cos) * srgb_lum(self.intensity)
    }
}

impl SpotLight {
    pub fn new(
        pos: Vec3,
        dir: Vec3,
        intensity: Vec3,
        cone_angle: f32,
        penumbra_angle: f32,
        reach: f32,
    ) -> Self {
        Self {
            pos,
            dir,
            intensity,
            cone_cos: cone_angle.cos(),
            penumbra_cos: (cone_angle - penumbra_angle).cos(),
            reach,
        }
    }
}
