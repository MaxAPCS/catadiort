use ultraviolet::{Vec2, Vec3};

use super::Light;
use crate::engine::ray::LightRay;

pub struct SpotLight {
    pub pos: Vec3,
    pub dir: Vec3,
    pub intensity: Vec3,
    inner_cos: f32,
    outer_cos: f32,
    outer_dst: f32,
}

impl Light for SpotLight {
    fn rayto(&self, pos: Vec3, _: u16, _: Vec2) -> LightRay {
        let dir = pos - self.pos;
        let dst_sq = dir.mag_sq();
        let dst = dst_sq.sqrt();
        let dir = dir / dst;
        let c = dir.dot(self.dir);

        let cone = if c >= self.inner_cos {
            1.
        } else if c <= self.outer_cos {
            0.
        } else {
            let u = (c - self.outer_cos) / (self.inner_cos - self.outer_cos);
            u * u * (3. - 2. * u)
        };

        let reach = if self.outer_dst == 0. {
            1.
        } else if dst >= self.outer_dst {
            0.
        } else {
            let u = dst / self.outer_dst;
            (1. - u * u) * (1. - u * u)
        };

        LightRay::new(pos, -dir, dst, self.intensity * cone * reach / dst_sq, 1.)
    }
}

impl SpotLight {
    pub fn new(
        pos: Vec3,
        dir: Vec3,
        intensity: Vec3,
        cone_angle: f32,
        penumbra_angle: f32,
        max_distance: f32,
    ) -> Self {
        Self {
            pos,
            dir,
            intensity,
            inner_cos: cone_angle.cos(),
            outer_cos: (cone_angle - penumbra_angle).cos(),
            outer_dst: max_distance,
        }
    }
}
